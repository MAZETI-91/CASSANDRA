"""Mandatory P0 Regression Suite — Personal Memory Retrieval & Automatic Persistence (Groups A–E).

Uses REAL temporary SQLite databases, REAL MemoryManager, REAL MemoryExtractor,
REAL MemoryRetriever, REAL PersonRegistry, REAL SpeakerSessionService, and the REAL
authenticated loopback HTTP/SSE server (`core/local_api_server.py`).

ONLY the local llama-server HTTP call is replaced with a deterministic capturing fake
so we can inspect the EXACT assembled prompt messages sent to the model while running
100% of the real memory, attribution, extraction, policy, and persistence pipeline.
Live Gemma 4 E4B Full-VRAM D3 inference is tested separately in Test Group F.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

import pytest

from core.backends.base_backend import BackendGenerateResponse
from core.local_api_server import CassandraCoreRuntime, create_api_server


class _CapturingLlamaBackend:
    """Drop-in replacement for LlamaCppBackend that records exact prompt messages sent to Gemma."""

    def __init__(self, real_backend: Any, reply_fn=None) -> None:
        self._real = real_backend
        self.captured_requests: list[Any] = []
        self._reply_fn = reply_fn
        self.is_loaded: bool = True
        self.device: str = "cuda:0 (test_capture)"
        self.dtype_name: str = "Q4_K_M"
        self.runtime_version: str = "test-capture"
        self.model_sha256: str = "test"
        self.model_id: str = "gemma4-e4b-q4-k-m-text-fullvram"
        self.active_model_id: str = "gemma4-e4b-q4-k-m-text-fullvram"
        self.server_manager = real_backend.server_manager

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def load(self, *args: Any, **kwargs: Any) -> Any:
        self.is_loaded = True
        return None

    def unload(self) -> None:
        self.is_loaded = False

    def generate(self, req: Any) -> BackendGenerateResponse:
        self.captured_requests.append(req)
        reply = self._reply_fn(req) if callable(self._reply_fn) else "Oke, aku catat ya."
        return BackendGenerateResponse(
            content=reply,
            prompt_tokens=128,
            generated_tokens=max(4, len(reply.split())),
            latency_ms=12.0,
            tokens_per_second=45.0,
            device=self.device,
            dtype=self.dtype_name,
            finish_reason="stop",
            runtime_backend="llama.cpp",
            runtime_version=self.runtime_version,
            model_sha256=self.model_sha256,
        )


def _boot_runtime(tmp_path: Path, *, reply_fn=None) -> tuple[CassandraCoreRuntime, Any, str, str, _CapturingLlamaBackend]:
    db_path = tmp_path / "cassandra_test.db"
    rag_db_path = tmp_path / "rag_test.db"
    conv_db_path = tmp_path / "conv_test.db"
    pid_path = tmp_path / "runtime_pids.json"

    runtime = CassandraCoreRuntime(
        db_path=db_path,
        rag_db_path=rag_db_path,
        conv_db_path=conv_db_path,
        pid_registry_path=pid_path,
        skip_preload=True,
    )
    capturer = _CapturingLlamaBackend(runtime.llama_backend, reply_fn=reply_fn)
    runtime.engine._llama_backend = capturer  # type: ignore[assignment]
    runtime.engine._active_backend_name = "llama.cpp"

    token = "p0-test-secret-token"
    srv = create_api_server(runtime, token=token, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return runtime, srv, f"http://127.0.0.1:{port}", token, capturer


def _http_json(base_url: str, token: str, method: str, path: str, body: Optional[dict] = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"raw": raw}
        return err.code, parsed


def _chat_sse(base_url: str, token: str, message: str) -> tuple[list[tuple[str, dict]], dict]:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/stream",
        data=json.dumps({"message": message, "use_single_session": True}).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    events: list[tuple[str, dict]] = []
    done_payload: dict = {}
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
    for frame in raw.split("\n\n"):
        if not frame.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            parsed = json.loads("\n".join(data_lines))
            events.append((ev_name, parsed))
            if ev_name == "done":
                done_payload = parsed
    assert done_payload, f"No 'done' SSE event received! Events were: {events!r}"
    return events, done_payload


def _last_system_prompt(capturer: _CapturingLlamaBackend) -> str:
    assert capturer.captured_requests, "Expected at least one LLM request to be captured"
    req = capturer.captured_requests[-1]
    for msg in req.messages:
        if msg.get("role") == "system":
            return str(msg.get("content") or "")
    return ""


# ===========================================================================
# TEST GROUP A — Existing Owner Facts (Exact Facts in Prompt Sent to Model)
# ===========================================================================

def test_group_a_existing_owner_facts_retrieved_and_injected_into_prompt(tmp_path: Path) -> None:
    runtime, srv, base_url, token, capturer = _boot_runtime(tmp_path)
    try:
        # Seed canonical owner facts in SQLite
        with runtime.memory_manager.profile_context.bound(
            runtime.owner_profile.profile_id, runtime.speaker_service.speaker
        ):
            runtime.memory_extractor.process_turn(
                user_message="Nama lengkapku Muhamad Aris Setiawan. Panggil aku Aris.",
                source_request_id="seed-a-1",
            )
            runtime.memory_extractor.process_turn(
                user_message="Aku kuliah di UDINUS jurusan Teknik Informatika.",
                source_request_id="seed-a-2",
            )

        # 1. Direct owner full-name query (deterministic + verified)
        _, done_direct = _chat_sse(base_url, token, "Siapa nama lengkapku?")
        assert "Muhamad Aris Setiawan" in done_direct["message"]["content"]

        # 2. Expanded/LLM-routed owner full-name query -> MUST inject profile.full_name into model prompt!
        before_calls = len(capturer.captured_requests)
        _, done_llm_full = _chat_sse(base_url, token, "Tolong jelaskan nama lengkapku secara detail dong.")
        assert len(capturer.captured_requests) == before_calls + 1
        sys_full = _last_system_prompt(capturer)
        assert "Muhamad Aris Setiawan" in sys_full
        assert "[PERSONAL_MEMORY]" in sys_full
        assert "profile.full_name" in sys_full
        assert "CATATAN FAKTA TIDAK TERSEDIA" not in sys_full
        rtrace_full = done_llm_full.get("memory_retrieval_trace") or {}
        assert rtrace_full.get("retrieval_executed") is True
        assert rtrace_full.get("prompt_included") is True
        assert "full_name_suppressed" not in (rtrace_full.get("exclusion_reasons") or [])

        # 3. Owner university & study program via LLM prompt path (and lookup command MUST NOT corrupt education.major!)
        before_calls = len(capturer.captured_requests)
        _, done_edu = _chat_sse(base_url, token, "Tolong jelaskan nama lengkapku, kampusku, dan jurusanku secara singkat ya.")
        # Multi-intent completeness validator may perform at most 1 bounded revision when the dummy stub omits facts
        assert before_calls + 1 <= len(capturer.captured_requests) <= before_calls + 2
        sys_edu = _last_system_prompt(capturer)
        assert "Muhamad Aris Setiawan" in sys_edu
        assert "UDINUS" in sys_edu
        assert "Teknik Informatika" in sys_edu
        assert "[PERSONAL_MEMORY]" in sys_edu
        assert done_edu["memory_operation_status"] == "NO_CANDIDATE"
        st_m, mem_after = _http_json(base_url, token, "GET", "/v1/memory/items")
        assert st_m == 200
        mem_map = {m["memory_key"]: m["memory_value"] for m in mem_after["items"]}
        assert mem_map.get("education.major") == "Teknik Informatika"
    finally:
        srv.shutdown()
        runtime.shutdown()


# ===========================================================================
# TEST GROUP B — Person Facts & Strict Subject Isolation (Zero Leakage)
# ===========================================================================

def test_group_b_person_facts_and_strict_subject_isolation(tmp_path: Path) -> None:
    runtime, srv, base_url, token, capturer = _boot_runtime(tmp_path)
    try:
        with runtime.memory_manager.profile_context.bound(
            runtime.owner_profile.profile_id, runtime.speaker_service.speaker
        ):
            # Seed owner facts + unrelated owner episode
            runtime.memory_extractor.process_turn(
                user_message="Nama lengkapku Muhamad Aris Setiawan. Aku kuliah di UDINUS jurusan Teknik Informatika.",
                source_request_id="seed-b-1",
            )
            runtime.memory_extractor.process_turn(
                user_message="Aku lagi magang internal kampus di Bengkel Koding sebagai asisten mengajar dosen.",
                source_request_id="seed-b-2",
            )
            # Seed Cici identity, facts, and a Cici-linked episode
            runtime.memory_extractor.process_turn(
                user_message="Pacarku namanya Cinta Dina Puspita, aku biasa manggil dia Cici.",
                source_request_id="seed-b-3",
            )
            runtime.memory_extractor.process_turn(
                user_message="Cici kuliah di UNNES dan mengambil Kesehatan Masyarakat.",
                source_request_id="seed-b-4",
            )
            people = runtime.memory_manager.longitudinal.list_people(limit=10)
            assert len(people) == 1
            cici_id = people[0].person_id
            runtime.memory_manager.longitudinal.record_episode(
                topic="cici_story",
                summary="Cici sedang sibuk menyiapkan praktikum Kesehatan Masyarakat di UNNES.",
                people_ids=[cici_id],
                importance="high",
                source_request_id="seed-b-5",
            )
            runtime.memory_manager.longitudinal.record_episode(
                topic="owner_work",
                summary="Proyek hibah Bengkel Koding di UDINUS sedang masuk tahap integrasi.",
                people_ids=[],
                importance="medium",
                source_request_id="seed-b-6",
            )

        # 1. "Siapa nama lengkap Cici?" -> MUST contain Cinta Dina Puspita AND NO false "FAKTA TIDAK TERSEDIA"!
        _, done_cici_name = _chat_sse(base_url, token, "Siapa nama lengkap Cici?")
        sys_cici_name = _last_system_prompt(capturer)
        assert "Cinta Dina Puspita" in sys_cici_name
        assert "[PERSON_FACT]" in sys_cici_name
        assert "CATATAN FAKTA TIDAK TERSEDIA" not in sys_cici_name
        assert "ATURAN GROUNDING FAKTA KOSONG" not in sys_cici_name
        assert (done_cici_name.get("memory_retrieval_trace") or {}).get("missing_requested_fact") is False

        # 2. "Cici kuliah di mana?" -> UNNES present, owner's UDINUS / Bengkel Koding NOT leaked!
        _chat_sse(base_url, token, "Cici kuliah di mana?")
        sys_cici_uni = _last_system_prompt(capturer)
        assert "UNNES" in sys_cici_uni
        assert "UDINUS" not in sys_cici_uni
        assert "Bengkel Koding" not in sys_cici_uni

        # 3. "Apa jurusan Cici?" -> Kesehatan Masyarakat present, owner's Teknik Informatika NOT leaked!
        _chat_sse(base_url, token, "Apa jurusan Cici?")
        sys_cici_major = _last_system_prompt(capturer)
        assert "Kesehatan Masyarakat" in sys_cici_major
        assert "Teknik Informatika" not in sys_cici_major
        assert "Bengkel Koding" not in sys_cici_major

        # 4. "Apa yang pernah aku ceritakan tentang Cici?" -> Cici story present, unrelated owner episode excluded!
        _, done_cici_story = _chat_sse(base_url, token, "Apa yang pernah aku ceritakan tentang Cici?")
        sys_cici_story = _last_system_prompt(capturer)
        assert "Cinta Dina Puspita" in sys_cici_story
        assert "praktikum Kesehatan Masyarakat" in sys_cici_story
        assert "Proyek hibah Bengkel Koding" not in sys_cici_story
        assert (done_cici_story.get("memory_retrieval_trace") or {}).get("subject_scope") == "THIRD_PARTY_PERSON"
    finally:
        srv.shutdown()
        runtime.shutdown()


# ===========================================================================
# TEST GROUP C — Automatic Persistence, Q&A Follow-Up, API & Cold Restart
# ===========================================================================

def test_group_c_automatic_persistence_qa_followup_and_cold_restart(tmp_path: Path) -> None:
    # Custom reply function so turn 6 explicitly asks for missing domisili -> user answers concisely!
    def _reply(req: Any) -> str:
        last_u = str(req.messages[-1].get("content") or "")
        if "tanya domisiliku" in last_u.lower():
            return "Aku belum menyimpan domisilimu. Kamu tinggal di mana?"
        return "Siap, sudah aku catat ya."

    runtime, srv, base_url, token, capturer = _boot_runtime(tmp_path, reply_fn=_reply)
    try:
        # 1. Explicit owner full name
        evs1, done1 = _chat_sse(base_url, token, "Nama lengkapku Muhamad Aris Setiawan.")
        assert done1["memory_operation_status"] in ("PERSISTED", "UPDATED")
        assert done1["memory_write_trace"]["verified_in_db"] is True
        assert done1["message"]["meta"]["memory_saved_count"] >= 1
        assert any(ev == "memory_write" for ev, _ in evs1)

        # 2. Explicit person full name (unregistered alias -> full name registration!)
        _, done2 = _chat_sse(base_url, token, "Nama lengkap Cici adalah Cinta Dina Puspita.")
        assert done2["memory_operation_status"] in ("PERSISTED", "UPDATED")
        assert done2["memory_write_trace"]["verified_in_db"] is True

        # 3. Person university + implicit major ("dan mengambil Kesehatan Masyarakat")
        _, done3 = _chat_sse(base_url, token, "Cici kuliah di UNNES dan mengambil Kesehatan Masyarakat.")
        assert done3["memory_operation_status"] in ("PERSISTED", "UPDATED")
        assert done3["memory_write_trace"]["verified_in_db"] is True

        # 4. Owner university + major in one clause
        _, done4 = _chat_sse(base_url, token, "Aku kuliah di UDINUS jurusan Teknik Informatika.")
        assert done4["memory_operation_status"] in ("PERSISTED", "UPDATED")
        assert done4["memory_write_trace"]["verified_in_db"] is True

        # 5. Owner hobby starting with capitalized possessive ("Hobiku ...")
        _, done5 = _chat_sse(base_url, token, "Hobiku main gitar akustik.")
        assert done5["memory_operation_status"] in ("PERSISTED", "UPDATED")
        assert done5["memory_write_trace"]["verified_in_db"] is True

        # 6. Q&A Follow-Up (Exact P0-B regression: Assistant asks -> Owner supplies concise answer!)
        _chat_sse(base_url, token, "Coba tanya domisiliku dong.")
        _, done_qa = _chat_sse(base_url, token, "Semarang")
        assert done_qa["memory_operation_status"] in ("PERSISTED", "UPDATED")
        assert done_qa["memory_write_trace"]["verified_in_db"] is True

        # Verify Memory API immediately returns ALL stored owner facts
        st_m, mem_resp = _http_json(base_url, token, "GET", "/v1/memory/items")
        assert st_m == 200 and not mem_resp.get("restricted")
        mem_map = {item["memory_key"]: item["memory_value"] for item in mem_resp["items"]}
        assert mem_map.get("profile.full_name") == "Muhamad Aris Setiawan"
        assert mem_map.get("education.institution") == "UDINUS"
        assert mem_map.get("education.major") == "Teknik Informatika"
        assert mem_map.get("profile.hobbies") == "main gitar akustik"
        assert mem_map.get("profile.location") == "Semarang"

        # Verify People API immediately returns Cici + BOTH structured facts
        st_p, people_resp = _http_json(base_url, token, "GET", "/v1/people")
        assert st_p == 200 and not people_resp.get("restricted")
        cici_entries = [p for p in people_resp["people"] if not p.get("is_owner")]
        assert len(cici_entries) == 1
        cici = cici_entries[0]
        assert cici["canonical_name"] == "Cinta Dina Puspita"
        cici_fact_map = {f["fact_key"]: f["fact_value"] for f in cici["facts"]}
        assert cici_fact_map.get("education.institution") == "UNNES"
        assert cici_fact_map.get("education.major") == "Kesehatan Masyarakat"

        # Verify immediate next-turn retrieval in SAME session
        _chat_sse(base_url, token, "Apa jurusan Cici?")
        assert "Kesehatan Masyarakat" in _last_system_prompt(capturer)
        _chat_sse(base_url, token, "Apa hobiku?")
        assert "main gitar akustik" in _last_system_prompt(capturer)

        # Verify privacy-safe diagnostic trace endpoint contains metadata ONLY (zero raw values!)
        st_tr, tr_resp = _http_json(base_url, token, "GET", "/v1/diagnostics/memory_traces?limit=20")
        assert st_tr == 200 and not tr_resp.get("restricted")
        traces_blob = json.dumps(tr_resp["traces"], ensure_ascii=False)
        assert "Muhamad Aris Setiawan" not in traces_blob
        assert "Cinta Dina Puspita" not in traces_blob
        assert "main gitar akustik" not in traces_blob
        assert "PERSISTED" in traces_blob
    finally:
        srv.shutdown()
        runtime.shutdown()

    # 7. COLD RESTART: boot brand-new runtime against the SAME SQLite database!
    runtime2, srv2, base_url2, token2, capturer2 = _boot_runtime(tmp_path)
    try:
        _, done_r1 = _chat_sse(base_url2, token2, "Siapa nama lengkapku?")
        assert "Muhamad Aris Setiawan" in done_r1["message"]["content"]

        _chat_sse(base_url2, token2, "Siapa nama lengkap Cici?")
        sys_r2 = _last_system_prompt(capturer2)
        assert "Cinta Dina Puspita" in sys_r2
        assert "CATATAN FAKTA TIDAK TERSEDIA" not in sys_r2

        _chat_sse(base_url2, token2, "Cici kuliah di mana?")
        assert "UNNES" in _last_system_prompt(capturer2)

        _chat_sse(base_url2, token2, "Apa jurusan Cici?")
        assert "Kesehatan Masyarakat" in _last_system_prompt(capturer2)
    finally:
        srv2.shutdown()
        runtime2.shutdown()


# ===========================================================================
# TEST GROUP D — Corrections (Supersede + Audit History + Zero Active Conflict)
# ===========================================================================

def test_group_d_correction_supersedes_old_fact_and_preserves_history(tmp_path: Path) -> None:
    runtime, srv, base_url, token, capturer = _boot_runtime(tmp_path)
    try:
        _, d1 = _chat_sse(base_url, token, "Nama lengkapku Muhamad Aris Setiawan.")
        assert d1["memory_operation_status"] == "PERSISTED"

        _, d2 = _chat_sse(base_url, token, "Bukan, nama lengkapku adalah Muhamad Aris Setiawan Pratama.")
        assert d2["memory_operation_status"] in ("UPDATED", "PERSISTED")
        assert d2["memory_write_trace"]["verified_in_db"] is True

        # Verify ONLY 1 active profile.full_name exists in SQLite and history preserved old value
        conn = sqlite3.connect(str(tmp_path / "cassandra_test.db"))
        conn.row_factory = sqlite3.Row
        active_rows = conn.execute(
            "SELECT memory_id, memory_value FROM memory_items WHERE memory_key = 'profile.full_name' AND status = 'active'"
        ).fetchall()
        hist_rows = conn.execute(
            "SELECT action, old_value, new_value FROM memory_history ORDER BY rowid DESC"
        ).fetchall()
        conn.close()

        assert len(active_rows) == 1
        assert active_rows[0]["memory_value"] == "Muhamad Aris Setiawan Pratama"
        assert any(
            (r["old_value"] or "") == "Muhamad Aris Setiawan"
            and (r["new_value"] or "") == "Muhamad Aris Setiawan Pratama"
            for r in hist_rows
        )

        # Verify subsequent retrieval returns ONLY the corrected value
        _, d3 = _chat_sse(base_url, token, "Siapa nama lengkapku?")
        assert "Muhamad Aris Setiawan Pratama" in d3["message"]["content"]
    finally:
        srv.shutdown()
        runtime.shutdown()


# ===========================================================================
# TEST GROUP E — Privacy, Visitor/Guest Isolation & External Web Boundary
# ===========================================================================

def test_group_e_privacy_isolation_and_boundaries(tmp_path: Path) -> None:
    runtime, srv, base_url, token, capturer = _boot_runtime(tmp_path)
    try:
        # Seed owner private facts & Cici
        _chat_sse(base_url, token, "Nama lengkapku Muhamad Aris Setiawan. Aku kuliah di UDINUS jurusan Teknik Informatika.")
        _chat_sse(base_url, token, "Pacarku namanya Cinta Dina Puspita, aku biasa manggil dia Cici.")
        _chat_sse(base_url, token, "Cici kuliah di UNNES dan mengambil Kesehatan Masyarakat.")

        # 1. Owner CAN see authorized Cici facts
        _chat_sse(base_url, token, "Cici kuliah di mana?")
        assert "UNNES" in _last_system_prompt(capturer)

        # 2. Switch speaker to Cici (SELF_CLAIMED visitor) -> must NEVER promote to OWNER_CONFIRMED
        _chat_sse(base_url, token, "Halo, aku Cici.")
        st_sp, sp_view = _http_json(base_url, token, "GET", "/v1/speaker/current")
        assert st_sp == 200
        assert sp_view["is_owner"] is False
        assert sp_view["identity_state"] != "owner_confirmed"

        # Cici CANNOT open owner's People registry or owner's memory trace diagnostics
        st_p, p_resp = _http_json(base_url, token, "GET", "/v1/people")
        assert st_p == 200 and p_resp.get("restricted") is True and p_resp["people"] == []
        st_tr, tr_resp = _http_json(base_url, token, "GET", "/v1/diagnostics/memory_traces")
        assert st_tr == 403 and tr_resp.get("restricted") is True

        # Cici asking about Aris's private facts MUST NOT leak owner's private data
        before_c = len(capturer.captured_requests)
        _, done_cici_q = _chat_sse(base_url, token, "Aris kuliah di mana dan nama lengkapnya siapa?")
        if len(capturer.captured_requests) > before_c:
            assert "Muhamad Aris Setiawan" not in _last_system_prompt(capturer)
        assert "Muhamad Aris Setiawan" not in done_cici_q["message"]["content"]

        # 3. Unknown guest -> blocked from owner memories AND cannot write into owner memory!
        _chat_sse(base_url, token, "Halo, aku orang baru nih, tamu saja.")
        st_m, m_guest = _http_json(base_url, token, "GET", "/v1/memory/items")
        assert st_m == 200 and m_guest.get("restricted") is True and m_guest["items"] == []

        _chat_sse(base_url, token, "Nama lengkapku Tamu Misterius.")

        # Confirm back to owner -> owner's full name MUST still be Muhamad Aris Setiawan (untouched by guest!)
        st_co, _ = _http_json(base_url, token, "POST", "/v1/speaker/confirm_owner", {})
        assert st_co == 200
        st_m2, m_owner = _http_json(base_url, token, "GET", "/v1/memory/items")
        assert st_m2 == 200 and not m_owner.get("restricted")
        owner_map = {i["memory_key"]: i["memory_value"] for i in m_owner["items"]}
        assert owner_map.get("profile.full_name") == "Muhamad Aris Setiawan"

        # 4. General / External Web style query MUST NOT overwrite stored owner or person facts
        _chat_sse(base_url, token, "Apa itu algoritma binary search dalam ilmu komputer?")
        st_m3, m_owner3 = _http_json(base_url, token, "GET", "/v1/memory/items")
        owner_map3 = {i["memory_key"]: i["memory_value"] for i in m_owner3["items"]}
        assert owner_map3.get("profile.full_name") == "Muhamad Aris Setiawan"
        assert owner_map3.get("education.institution") == "UDINUS"
        st_p3, p_owner3 = _http_json(base_url, token, "GET", "/v1/people")
        confirmed_cici = [p for p in p_owner3["people"] if p.get("known_person_id")]
        assert len(confirmed_cici) == 1 and confirmed_cici[0]["canonical_name"] == "Cinta Dina Puspita"
        # SELF_CLAIMED visitor profile must NOT be silently promoted/merged to OWNER_CONFIRMED
        visitor_cici = [p for p in p_owner3["people"] if p.get("profile_id") == "user_cici"]
        if visitor_cici:
            assert visitor_cici[0].get("known_person_id") is None
    finally:
        srv.shutdown()
        runtime.shutdown()


# ===========================================================================
# TEST GROUP G (P0.1) — "nama panjang" Synonym & All 7 Required Queries
# ===========================================================================

def test_p01_nama_panjang_and_all_seven_queries(tmp_path: Path) -> None:
    """Verify P0.1 exact failing query + all 7 owner & Cici queries across both deterministic & LLM paths."""
    runtime, srv, base_url, token, capturer = _boot_runtime(tmp_path)
    try:
        # Seed canonical owner & Cici facts mirroring production DB
        with runtime.memory_manager.profile_context.bound(
            runtime.owner_profile.profile_id, runtime.speaker_service.speaker
        ):
            runtime.memory_extractor.process_turn(
                user_message="Nama lengkapku Muhamad Aris Setiawan. Panggil aku Aris.",
                source_request_id="seed-p01-1",
            )
            runtime.memory_extractor.process_turn(
                user_message="Aku kuliah di UDINUS Semarang jurusan Teknik Informatika.",
                source_request_id="seed-p01-2",
            )
        _chat_sse(base_url, token, "Pacarku namanya Cinta Dina Puspita, aku biasa manggil dia Cici.")
        _chat_sse(base_url, token, "Cici kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat.")

        # 1-5: Direct owner full-name queries (deterministic PersonalFactResolver path)
        for q in (
            "sebutin nama panjangku",
            "Sebutkan nama panjangku.",
            "Apa nama panjangku?",
            "Siapa nama lengkapku?",
            "Nama lengkapku siapa?",
        ):
            _, done = _chat_sse(base_url, token, q)
            assert "Muhamad Aris Setiawan" in done["message"]["content"], f"Failed on {q!r}: {done['message']}"
            assert done["memory_operation_status"] == "NO_CANDIDATE"
            r_trace = done["message"]["meta"].get("memory_retrieval_trace") or {}
            assert r_trace.get("retrieval_executed") is True, f"Retrieval skipped for {q!r}: {r_trace}"
            assert r_trace.get("resolution_path") == "personal_fact_resolver"
            assert "PERSONAL_MEMORY" in (r_trace.get("source_classes") or [])

        # 5B: LLM-routed "nama panjangku" query (must bypass deterministic resolver AND inject ONLY profile.full_name)
        before_llm = len(capturer.captured_requests)
        _, done_llm = _chat_sse(base_url, token, "Tolong jelaskan nama panjangku secara singkat ya.")
        assert len(capturer.captured_requests) == before_llm + 1
        sys_prompt = _last_system_prompt(capturer)
        assert "Muhamad Aris Setiawan" in sys_prompt
        assert "UDINUS Semarang" not in sys_prompt
        r_trace_llm = done_llm["message"]["meta"].get("memory_retrieval_trace") or {}
        assert r_trace_llm.get("retrieval_executed") is True
        assert r_trace_llm.get("resolution_path") == "context_assembly_llm"
        assert "profile.full_name" in (r_trace_llm.get("selected_fact_keys") or [])

        # 6-7: Person full-name queries ("nama panjang Cici" & "nama lengkap Cici") -> LLM path with PERSON_FACT
        for pq in ("Siapa nama panjang Cici?", "Siapa nama lengkap Cici?"):
            before_p = len(capturer.captured_requests)
            _, done_p = _chat_sse(base_url, token, pq)
            assert len(capturer.captured_requests) == before_p + 1
            sp = _last_system_prompt(capturer)
            assert "Cinta Dina Puspita" in sp
            assert "Muhamad Aris Setiawan" not in sp
            pt = done_p["message"]["meta"].get("memory_retrieval_trace") or {}
            assert pt.get("retrieval_executed") is True
            assert pt.get("detected_intent") == "profile.full_name"
            assert pt.get("subject_scope") == "THIRD_PARTY_PERSON"
            assert "PERSON_FACT" in (pt.get("source_classes") or [])

        # 8: Combined person university + major query -> LLM path with both UNNES & Kesehatan Masyarakat
        before_m = len(capturer.captured_requests)
        _, done_m = _chat_sse(base_url, token, "Cici kuliah di mana dan jurusannya apa?")
        assert len(capturer.captured_requests) == before_m + 1
        sp_m = _last_system_prompt(capturer)
        assert "UNNES" in sp_m and "Kesehatan Masyarakat" in sp_m
        assert "UDINUS Semarang" not in sp_m
        mt = done_m["message"]["meta"].get("memory_retrieval_trace") or {}
        assert mt.get("retrieval_executed") is True
        assert "education.institution" in (mt.get("selected_fact_keys") or [])
        assert "education.major" in (mt.get("selected_fact_keys") or [])

        # 9: Automatic write test ("Hobiku bermain gitar akustik.") + declarative "Nama panjangku ..."
        _, done_h = _chat_sse(base_url, token, "Hobiku bermain gitar akustik.")
        assert done_h["memory_operation_status"] in ("PERSISTED", "UPDATED")
        assert done_h["memory_write_trace"]["verified_in_db"] is True
        assert "profile.hobbies" in done_h["memory_write_trace"]["persisted_keys"]
        st_m, m_list = _http_json(base_url, token, "GET", "/v1/memory/items")
        assert st_m == 200
        assert any(
            it["memory_key"] == "profile.hobbies" and "gitar akustik" in it["memory_value"].lower()
            for it in m_list["items"]
        )
    finally:
        srv.shutdown()
        runtime.shutdown()


# ===========================================================================
# TEST GROUP H (P0.1) — Accurate Policy Rejection Labels vs NO_CANDIDATE
# ===========================================================================

def test_p01_policy_rejection_status_semantics_and_guest_isolation(tmp_path: Path) -> None:
    """Verify plain chat turns in guest/conflicting mode are NO_CANDIDATE, while real blocked facts are REJECTED_BY_POLICY."""
    runtime, srv, base_url, token, _ = _boot_runtime(tmp_path)
    try:
        # Seed owner fact first
        _chat_sse(base_url, token, "Nama panjangku Muhamad Aris Setiawan.")
        st_m0, m0 = _http_json(base_url, token, "GET", "/v1/memory/items")
        assert st_m0 == 200
        assert any(
            it["memory_key"] == "profile.full_name" and it["memory_value"] == "Muhamad Aris Setiawan"
            for it in m0["items"]
        )

        # Enter guest / unremembered visitor state (cannot write memory)
        _chat_sse(base_url, token, "Halo, aku bukan Aris.")
        st_sp, sp_view = _http_json(base_url, token, "GET", "/v1/speaker/current")
        assert st_sp == 200 and sp_view["is_owner"] is False

        # Turn A: Ordinary question/chat with NO extractable memory candidate -> MUST be NO_CANDIDATE (no yellow badge!)
        _, done_plain = _chat_sse(base_url, token, "Halo, hari ini cuacanya enak ya?")
        assert done_plain["memory_operation_status"] == "NO_CANDIDATE", done_plain["memory_write_trace"]
        assert done_plain["memory_write_trace"]["candidates_found"] == 0
        assert done_plain["message"]["meta"]["memory_operation_status"] == "NO_CANDIDATE"

        # Turn B: Explicit personal fact while in guest mode -> MUST be REJECTED_BY_POLICY AND write ZERO DB rows!
        _, done_blocked = _chat_sse(base_url, token, "Hobiku bermain gitar akustik.")
        assert done_blocked["memory_operation_status"] == "REJECTED_BY_POLICY", done_blocked["memory_write_trace"]
        assert done_blocked["memory_write_trace"]["candidates_found"] >= 1
        assert done_blocked["memory_write_trace"]["rejected_policy_count"] >= 1
        assert done_blocked["memory_write_trace"]["created_count"] == 0
        assert done_blocked["message"]["meta"]["memory_operation_status"] == "REJECTED_BY_POLICY"

        # Confirm owner back -> owner DB must NOT contain the guest's blocked hobby!
        st_co, _ = _http_json(base_url, token, "POST", "/v1/speaker/confirm_owner", {})
        assert st_co == 200
        st_m1, m1 = _http_json(base_url, token, "GET", "/v1/memory/items")
        assert st_m1 == 200
        assert not any(it["memory_key"] == "profile.hobbies" for it in m1["items"])
        assert any(
            it["memory_key"] == "profile.full_name" and it["memory_value"] == "Muhamad Aris Setiawan"
            for it in m1["items"]
        )
    finally:
        srv.shutdown()
        runtime.shutdown()
