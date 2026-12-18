"""M-P0.2 Mandatory Regression Suite (Tests A through I) — Conversational Fact Learning & Explicit Memory Save.

Covers:
- Test A: Direct date-of-birth extraction (ISO YYYY-MM-DD), yearless birthday (--MM-DD), no static age, invalid dates rejected.
- Test B: Explicit retrospective save resolution (auto-memory paused + active + Aris's exact 3-turn DOB sequence + deferred sensitive address + vague 'ingat ya' guard + never extracting from assistant replies).
- Test C: Immediate retrieval ("Berapa tanggal lahirku?" -> "1 September 2005.").
- Test D: Dynamic age calculation from birth date + runtime date (2026-12-15 -> 21; 2026-08-31 -> 20; 2027-09-01 -> 22).
- Test E: Person birth date & strict subject attribution (Aris about Cici -> OWNER_STATEMENT on Cici; Cici about herself -> SELF_CLAIMED, never OWNER_CONFIRMED).
- Test F: Ambiguous generic retrospective save -> clarification question instead of wrong write; targeted follow-up succeeds.
- Test G: Strict separation of structured facts (facts_created/facts_updated) vs episodes/threads (episodes_saved/threads_updated).
- Test H: Cold restart persistence across brand-new CassandraCoreRuntime instances on the same SQLite DB.
- Test I: Privacy & guest isolation — explicit save never lets guests persist into owner DB or view owner's birth date.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from continual_learning.memory.memory_extractor import (
    MemoryExtractor,
    detect_explicit_memory_save_intent,
)
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_policy import MemoryCategory
from continual_learning.memory.personal_fact_resolver import PersonalFactResolver
from core.backends.base_backend import BackendGenerateResponse
from core.birth_dates import calculate_age_years, parse_birth_date
from core.local_api_server import CassandraCoreRuntime, create_api_server


class _PromptCapturingLlamaStub:
    """Drop-in capturing backend recording every exact prompt sent to Gemma."""

    def __init__(self, real_backend: Any, reply_text: str = "Siap, aku catat ya.") -> None:
        self._real = real_backend
        self.reply_text = reply_text
        self.captured_requests: list[Any] = []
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

    def stop(self) -> None:
        pass

    def generate(self, req: Any) -> BackendGenerateResponse:
        self.captured_requests.append(req)
        return BackendGenerateResponse(
            content=self.reply_text,
            prompt_tokens=120,
            generated_tokens=max(4, len(self.reply_text.split())),
            latency_ms=12.0,
            tokens_per_second=45.0,
            device=self.device,
            dtype=self.dtype_name,
            finish_reason="stop",
            runtime_backend="llama.cpp",
            runtime_version=self.runtime_version,
            model_sha256=self.model_sha256,
        )


def _boot_runtime(tmp_path: Path, db_name: str = "cassandra_mp02.db"):
    runtime = CassandraCoreRuntime(
        db_path=tmp_path / db_name,
        rag_db_path=tmp_path / "rag_mp02.db",
        conv_db_path=tmp_path / "conv_mp02.db",
        pid_registry_path=tmp_path / "pids_mp02.json",
        skip_preload=True,
    )
    stub = _PromptCapturingLlamaStub(runtime.llama_backend)
    runtime.engine._llama_backend = stub  # type: ignore[assignment]
    runtime.engine._active_backend_name = "llama.cpp"

    token = "mp02-test-token"
    srv = create_api_server(runtime, host="127.0.0.1", port=0, token=token)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return runtime, srv, f"http://127.0.0.1:{port}", token, stub


def _http_json(base_url: str, token: str, method: str, path: str, body: Optional[dict] = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _chat_sse(base_url: str, token: str, message: str) -> tuple[list[tuple[str, dict]], dict]:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/stream",
        data=json.dumps({"message": message, "use_single_session": True}).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8")
    events: list[tuple[str, dict]] = []
    done_payload: dict = {}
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
    return events, done_payload


def _last_system_prompt(stub: _PromptCapturingLlamaStub) -> str:
    req = stub.captured_requests[-1]
    msgs = getattr(req, "messages", None) or (req.get("messages") if isinstance(req, dict) else []) or []
    return "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "system")


# ===========================================================================
# TEST A — Direct Date-of-Birth Statement, Yearless Birthday, Age & Invalid Dates
# ===========================================================================

def test_a_direct_date_of_birth_extraction_and_validation(tmp_path: Path) -> None:
    mgr = MemoryManager(db_path=tmp_path / "test_a.db")
    ext = MemoryExtractor(mgr)
    ref_now = datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc)

    # 1. All required natural Indonesian DOB statements -> canonical ISO YYYY-MM-DD
    for stmt in (
        "Aku lahir tanggal 1 September 2005.",
        "Aku lahir di tanggal 1 September 2005.",
        "Tanggal lahirku 1 September 2005.",
        "Aku lahir pada 1 September 2005.",
        "coba kamu itung sendiri, kukasih info kalo aku lahir di tanggal 1 September 2005",
    ):
        cands = ext.extract_candidates(stmt, now_utc=ref_now)
        dob_cands = [c for c in cands if c.memory_key == "profile.birth_date"]
        assert len(dob_cands) == 1, f"Expected profile.birth_date for {stmt!r}, got {cands}"
        assert dob_cands[0].memory_value == "2005-09-01"
        assert dob_cands[0].category == MemoryCategory.PROFILE.value

    # 2. Birthday without year -> profile.birthday (--09-01), NEVER guesses a year!
    bday_cands = ext.extract_candidates("Ulang tahunku tanggal 1 September.", now_utc=ref_now)
    assert len(bday_cands) == 1
    assert bday_cands[0].memory_key == "profile.birthday"
    assert bday_cands[0].memory_value == "--09-01"

    # 3. Age statement -> NEVER persisted as static profile.age
    age_cands = ext.extract_candidates("Umurku sekarang 21 tahun.", now_utc=ref_now)
    assert not any(c.memory_key == "profile.age" for c in age_cands)

    # 4. Invalid / future dates -> safely rejected
    for bad in (
        "Aku lahir tanggal 31 Februari 2005.",
        "Aku lahir tanggal 30 Februari 2005.",
        "Aku lahir tanggal 10 Oktober 2099.",
        "Aku lahir di Semarang.",
    ):
        bad_cands = ext.extract_candidates(bad, now_utc=ref_now)
        assert not any(c.memory_key in ("profile.birth_date", "profile.birthday") for c in bad_cands), bad

    # 5. Direct persistence through MemoryPolicy succeeds cleanly for owner
    res = ext.process_turn(
        user_message="Aku lahir tanggal 1 September 2005.",
        source_request_id="req-a-1",
        now_utc=ref_now,
    )
    assert res.status == "completed"
    assert len(res.saved_items) == 1
    assert res.saved_items[0].memory is not None
    assert res.saved_items[0].memory.memory_key == "profile.birth_date"
    assert res.saved_items[0].memory.memory_value == "2005-09-01"
    assert len(res.verified_fact_ids) == 1
    assert res.episodes_saved == 0


# ===========================================================================
# TEST B — Explicit Retrospective Save Resolution & Exact 3-Turn Sequence
# ===========================================================================

def test_b_retrospective_explicit_save_paused_and_active(tmp_path: Path) -> None:
    # B0. Natural save phrasing vs vague 'ingat ya'
    for phrase in (
        "Simpan informasi tadi.",
        "Simpan itu ke memori.",
        "Simpan informasi tanggal lahir tadi ke memori.",
        "Tolong ingat tanggal lahirku.",
        "Jangan lupa informasi tadi di sesi berikutnya.",
        "Catat fakta tersebut secara permanen.",
        "betul, simpan di memori ya, jangan sampai kamu lupa di sesi selanjutnya",
    ):
        assert detect_explicit_memory_save_intent(phrase) is True, phrase
    assert detect_explicit_memory_save_intent("Oke, ingat ya!") is False
    assert detect_explicit_memory_save_intent("Ingat ya.") is False

    # B1. Auto-memory PAUSED: Turn 1 does not auto-save; Turn 2 retrospectively resolves, authorizes & commits!
    runtime, srv, base_url, token, stub = _boot_runtime(tmp_path, db_name="test_b1.db")
    try:
        runtime.memory_manager.pause_auto_memory()
        _, d1 = _chat_sse(base_url, token, "Aku lahir tanggal 1 September 2005.")
        assert d1["memory_write_trace"]["facts_created"] == 0
        _, m_before = _http_json(base_url, token, "GET", "/v1/memory/items")
        assert not any(i["memory_key"] == "profile.birth_date" for i in m_before["items"])

        events2, d2 = _chat_sse(base_url, token, "Simpan informasi tanggal lahir tadi ke memori.")
        wt2 = d2["memory_write_trace"]
        assert d2["memory_operation_status"] == "PERSISTED"
        assert wt2["facts_created"] == 1
        assert wt2["episodes_saved"] == 0
        assert wt2["threads_updated"] == 0
        assert wt2["verified_in_db"] is True
        assert wt2["explicit_consent_recorded"] is True
        assert len(wt2["verified_fact_ids"]) == 1
        assert "profile.birth_date" in wt2["persisted_keys"]
        assert any(ev == "memory_write" and p.get("facts_created") == 1 for ev, p in events2)

        # SQLite read-back & Memory UI API expose the exact ISO birth date
        _, m_after = _http_json(base_url, token, "GET", "/v1/memory/items")
        dob_items = [i for i in m_after["items"] if i["memory_key"] == "profile.birth_date"]
        assert len(dob_items) == 1
        assert dob_items[0]["memory_value"] == "2005-09-01"
        assert dob_items[0]["extraction_method"] == "explicit_user_save"
    finally:
        srv.shutdown()
        runtime.shutdown()
        stub.stop()

    # B2. Exact Aris 3-turn sequence with pre-existing unrelated university/internship episode!
    runtime2, srv2, base_url2, token2, stub2 = _boot_runtime(tmp_path, db_name="test_b2.db")
    try:
        # Seed pre-existing university/internship memories AND an old personal_story episode
        with runtime2.memory_manager.profile_context.bound(
            runtime2.owner_profile.profile_id, runtime2.speaker_service.speaker
        ):
            runtime2.memory_extractor.process_turn(
                user_message="Aku kuliah di UDINUS semester 5 dan magang di Bengkel Koding mengerjakan proyek hibah.",
                source_request_id="seed-old-edu",
            )
            runtime2.memory_manager.longitudinal.record_episode(
                topic="personal_story",
                summary="Pengguna kuliah di UDINUS semester 5 dan ikut magang Bengkel Koding mengerjakan proyek hibah.",
                importance="high",
                extraction_provenance="explicit_user_save",
                source_request_id="seed-old-ep",
            )

        # Turn 1: Aris states DOB
        _, t1 = _chat_sse(
            base_url2,
            token2,
            "coba kamu itung sendiri, kukasih info kalo aku lahir di tanggal 1 September 2005",
        )
        assert t1["memory_write_trace"]["facts_created"] == 1
        assert "profile.birth_date" in t1["memory_write_trace"]["persisted_keys"]

        # Turn 2: Year correction
        stub2.reply_text = "Oh iya benar, berarti di tahun 2026 umurmu 21 tahun."
        _, t2 = _chat_sse(base_url2, token2, "eh sekarang tuh tahun 2026")
        assert t2["memory_write_trace"]["facts_created"] == 0

        # Turn 3: Explicit save command -> MUST resolve Turn 1 DOB, record explicit consent,
        # NOT create bogus episode/thread, and NOT inject old university/internship episode into prompt!
        _, t3 = _chat_sse(
            base_url2,
            token2,
            "betul, simpan di memori ya, jangan sampai kamu lupa di sesi selanjutnya",
        )
        wt3 = t3["memory_write_trace"]
        assert wt3["episodes_saved"] == 0
        assert wt3["threads_updated"] == 0
        assert wt3["verified_in_db"] is True
        assert wt3["explicit_consent_recorded"] is True
        assert len(wt3["verified_fact_ids"]) >= 1
        assert "profile.birth_date" in wt3["persisted_keys"]

        sys_p3 = _last_system_prompt(stub2)
        assert "profile.birth_date = 2005-09-01" in sys_p3
        assert "Bengkel Koding" not in sys_p3
        assert "UDINUS" not in sys_p3

        # Never extract DOB from assistant's text alone
        ext_check = MemoryExtractor(runtime2.memory_manager)
        no_asst_res = ext_check.process_turn(
            user_message="Simpan info tadi ya ke memori",
            assistant_response="Tanggal lahirmu 12 Desember 1998 dan umurmu 28 tahun.",
            recent_user_messages=["Halo, apa kabar?"],
            source_request_id="req-no-asst",
        )
        assert not any(
            o.memory and o.memory.memory_value == "1998-12-12"
            for o in (*no_asst_res.saved_items, *no_asst_res.updated_items)
        )

        # B3. Consent-gated sensitive home address: Turn 1 deferred -> Turn 2 retrospective explicit save authorizes it
        _, d_addr1 = _chat_sse(base_url2, token2, "Alamat rumahku di Jl. Pemuda No. 10 Semarang.")
        assert d_addr1["memory_write_trace"]["sensitive_saved"] == 0
        assert d_addr1["memory_write_trace"]["policy_classification"] == "sensitive_awaiting_consent"

        _, d_addr2 = _chat_sse(base_url2, token2, "Simpan alamat rumah tadi ke memori.")
        assert d_addr2["memory_write_trace"]["sensitive_saved"] == 1
        assert d_addr2["memory_write_trace"]["explicit_consent_recorded"] is True
        assert d_addr2["memory_write_trace"]["policy_classification"] == "sensitive_explicitly_authorized"
        with runtime2.memory_manager.profile_context.bound(
            runtime2.owner_profile.profile_id, runtime2.speaker_service.speaker
        ):
            sens_pair = runtime2.memory_manager.longitudinal.get_active_sensitive_value("home_address")
        assert sens_pair is not None and "Jl. Pemuda No. 10 Semarang" in sens_pair[1]
    finally:
        srv2.shutdown()
        runtime2.shutdown()
        stub2.stop()


# ===========================================================================
# TEST C & D — Immediate Retrieval & Dynamic Age Calculation
# ===========================================================================

def test_c_and_d_birth_date_retrieval_and_dynamic_age_calculation(tmp_path: Path) -> None:
    mgr = MemoryManager(db_path=tmp_path / "test_cd.db")
    ext = MemoryExtractor(mgr)
    resolver = PersonalFactResolver(mgr)

    ext.process_turn(
        user_message="Aku lahir tanggal 1 September 2005.",
        source_request_id="req-cd-1",
        now_utc=datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc),
    )

    # Test C: Immediate retrieval
    res_dob = resolver.resolve(
        "Berapa tanggal lahirku?",
        now_utc=datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc),
    )
    assert res_dob.matched is True and res_dob.status == "resolved"
    assert "1 September 2005" in res_dob.response_text
    assert res_dob.resolved_values == ("2005-09-01",)

    # Test D: Dynamic age calculation across runtime dates (never stale static age!)
    res_age_dec2026 = resolver.resolve(
        "Berapa umurku sekarang?",
        now_utc=datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc),
    )
    assert res_age_dec2026.matched is True and res_age_dec2026.status == "resolved"
    assert "21 tahun" in res_age_dec2026.response_text

    res_age_before_bday = resolver.resolve(
        "Umurku berapa sekarang?",
        now_utc=datetime(2026, 8, 31, 9, 0, tzinfo=timezone.utc),
    )
    assert res_age_before_bday.matched is True and "20 tahun" in res_age_before_bday.response_text

    res_age_next_year = resolver.resolve(
        "Sekarang aku umur berapa?",
        now_utc=datetime(2027, 9, 1, 9, 0, tzinfo=timezone.utc),
    )
    assert res_age_next_year.matched is True and "22 tahun" in res_age_next_year.response_text

    # Pure helper check
    assert calculate_age_years("2005-09-01", on_date=datetime(2026, 12, 15).date()) == 21
    assert calculate_age_years("--09-01", on_date=datetime(2026, 12, 15).date()) is None
    assert parse_birth_date("31 Februari 2005") is None


# ===========================================================================
# TEST E — Person Birth Date & Subject Attribution (Owner vs Self-Claimed)
# ===========================================================================

def test_e_person_birth_date_and_subject_attribution(tmp_path: Path) -> None:
    runtime, srv, base_url, token, stub = _boot_runtime(tmp_path, db_name="test_e.db")
    try:
        # 1. Owner introduces self & Cici, then states Cici's birth date
        _chat_sse(base_url, token, "Namaku Aris.")
        _chat_sse(base_url, token, "Pacarku namanya Cinta Dina Puspita, aku biasa manggil dia Cici.")
        _, d_cici_dob = _chat_sse(base_url, token, "Cici lahir tanggal 5 Maret 2005.")
        assert d_cici_dob["memory_write_trace"]["facts_created"] >= 1

        # Verify Cici's birth date is in Cici's structured Person Facts (OWNER_STATEMENT) and NOT in Aris's memory_items!
        _, m_owner = _http_json(base_url, token, "GET", "/v1/memory/items")
        assert not any(i["memory_key"] == "profile.birth_date" for i in m_owner["items"])

        people = runtime.memory_manager.longitudinal.list_people(status="active")
        cici = next(p for p in people if p.effective_reference == "Cici")
        cici_dob_facts = [f for f in cici.facts if f.fact_key == "profile.birth_date"]
        assert len(cici_dob_facts) == 1
        assert cici_dob_facts[0].fact_value == "2005-03-05"
        assert cici_dob_facts[0].source.value == "OWNER_STATEMENT"

        # 2. Retrieve Cici's birth date -> prompt gets Cici's DOB with THIRD_PARTY_PERSON scope
        before_calls = len(stub.captured_requests)
        _, d_q = _chat_sse(base_url, token, "Tanggal lahir Cici berapa?")
        assert len(stub.captured_requests) == before_calls + 1
        sp = _last_system_prompt(stub)
        assert "2005-03-05" in sp and "5 Maret 2005" in sp
        rt = d_q["memory_retrieval_trace"]
        assert rt["subject_scope"] == "THIRD_PARTY_PERSON"

        # 3. Cici speaking as herself -> SELF_CLAIMED, NEVER promoted to OWNER_CONFIRMED, never writes to Aris!
        _chat_sse(base_url, token, "Halo, aku Cici.")
        _, sp_view = _http_json(base_url, token, "GET", "/v1/speaker/current")
        assert sp_view["is_owner"] is False
        assert sp_view["identity_state"] != "owner_confirmed"
        _chat_sse(base_url, token, "Aku lahir tanggal 9 April 2005.")
        _http_json(base_url, token, "POST", "/v1/speaker/confirm_owner", {})
        _, m_owner2 = _http_json(base_url, token, "GET", "/v1/memory/items")
        assert not any(i["memory_key"] == "profile.birth_date" for i in m_owner2["items"])
    finally:
        srv.shutdown()
        runtime.shutdown()
        stub.stop()


# ===========================================================================
# TEST F — Ambiguous Save Request Asks Clarification Instead of Wrong Write
# ===========================================================================

def test_f_ambiguous_retrospective_save_asks_clarification(tmp_path: Path) -> None:
    runtime, srv, base_url, token, stub = _boot_runtime(tmp_path, db_name="test_f.db")
    try:
        runtime.memory_manager.pause_auto_memory()
        _chat_sse(base_url, token, "Aku lahir tanggal 1 September 2005.")
        _chat_sse(base_url, token, "Hobiku bermain gitar akustik.")

        # Generic ambiguous save after 2 unrelated turns -> MUST ask clarification & save NOTHING
        _, d_amb = _chat_sse(base_url, token, "Simpan itu ke memori.")
        wt_amb = d_amb["memory_write_trace"]
        assert wt_amb["clarification_needed"] is True
        assert wt_amb["facts_created"] == 0
        assert wt_amb["episodes_saved"] == 0
        reply_low = d_amb["message"]["content"].lower()
        assert "tanggal lahir" in reply_low and "hobi" in reply_low

        _, m_mid = _http_json(base_url, token, "GET", "/v1/memory/items")
        assert len(m_mid["items"]) == 0

        # Targeted follow-up -> saves ONLY tanggal lahir!
        _, d_target = _chat_sse(base_url, token, "Simpan tanggal lahir itu ke memori ya.")
        wt_t = d_target["memory_write_trace"]
        assert wt_t["facts_created"] == 1
        assert wt_t["verified_in_db"] is True
        assert wt_t["persisted_keys"] == ["profile.birth_date"]
        _, m_end = _http_json(base_url, token, "GET", "/v1/memory/items")
        keys_end = {i["memory_key"] for i in m_end["items"]}
        assert keys_end == {"profile.birth_date"}
    finally:
        srv.shutdown()
        runtime.shutdown()
        stub.stop()


# ===========================================================================
# TEST G — Strict Separation: Structured Facts vs Episodes & Threads
# ===========================================================================

def test_g_episode_versus_structured_fact_reporting(tmp_path: Path) -> None:
    runtime, srv, base_url, token, stub = _boot_runtime(tmp_path, db_name="test_g.db")
    try:
        # 1. Saving a structured fact increments facts_created ONLY (episodes_saved == 0, threads_updated == 0)
        _, d_fact = _chat_sse(base_url, token, "Aku lahir tanggal 1 September 2005.")
        wt_f = d_fact["memory_write_trace"]
        assert wt_f["facts_created"] == 1
        assert wt_f["facts_updated"] == 0
        assert wt_f["episodes_saved"] == 0
        assert wt_f["threads_updated"] == 0
        assert wt_f["verified_in_db"] is True
        assert len(wt_f["verified_fact_ids"]) == 1

        # 2. Updating a structured fact increments facts_updated ONLY
        _, d_upd = _chat_sse(base_url, token, "Tanggal lahirku 2 September 2005.")
        wt_u = d_upd["memory_write_trace"]
        assert wt_u["facts_created"] == 0
        assert wt_u["facts_updated"] == 1
        assert wt_u["episodes_saved"] == 0
        assert wt_u["verified_in_db"] is True

        # 3. Saving a pure inline personal story increments episodes_saved & threads_updated ONLY (facts_created == 0!),
        # even when multiple unrelated prior fact turns sit immediately before it in recent conversation history.
        _chat_sse(base_url, token, "Hobiku berenang.")
        _chat_sse(base_url, token, "Aku tinggal di Semarang.")
        _, d_ep = _chat_sse(
            base_url,
            token,
            "Simpan cerita penting ini: kemarin aku sempat ragu banget sama kemampuanku saat presentasi besar.",
        )
        wt_e = d_ep["memory_write_trace"]
        assert wt_e["clarification_needed"] is False
        assert wt_e["facts_created"] == 0
        assert wt_e["facts_updated"] == 0
        assert wt_e["episodes_saved"] == 1
        assert wt_e["threads_updated"] == 1
        assert set(wt_e["persisted_categories"]) == {"episode", "thread"}
    finally:
        srv.shutdown()
        runtime.shutdown()
        stub.stop()


# ===========================================================================
# TEST H — Cold Restart Persistence
# ===========================================================================

def test_h_birth_date_survives_full_backend_restart(tmp_path: Path) -> None:
    db_file = "test_h_restart.db"

    # Session 1
    runtime1, srv1, base_url1, token1, stub1 = _boot_runtime(tmp_path, db_name=db_file)
    try:
        runtime1.memory_manager.pause_auto_memory()
        _chat_sse(base_url1, token1, "coba kamu itung sendiri, kukasih info kalo aku lahir di tanggal 1 September 2005")
        _, d_save = _chat_sse(
            base_url1,
            token1,
            "betul, simpan di memori ya, jangan sampai kamu lupa di sesi selanjutnya",
        )
        assert d_save["memory_write_trace"]["facts_created"] == 1
        assert d_save["memory_write_trace"]["verified_in_db"] is True
    finally:
        srv1.shutdown()
        runtime1.shutdown()
        stub1.stop()

    # Session 2 (brand-new runtime & server pointing to the same SQLite DB)
    runtime2, srv2, base_url2, token2, stub2 = _boot_runtime(tmp_path, db_name=db_file)
    try:
        _, m_res = _http_json(base_url2, token2, "GET", "/v1/memory/items")
        assert any(
            i["memory_key"] == "profile.birth_date" and i["memory_value"] == "2005-09-01"
            for i in m_res["items"]
        )
        _, d_recall = _chat_sse(base_url2, token2, "Berapa tanggal lahirku?")
        assert "1 September 2005" in d_recall["message"]["content"]

        _, d_age = _chat_sse(base_url2, token2, "Berapa umurku sekarang?")
        expected_age = calculate_age_years("2005-09-01")
        assert expected_age is not None
        assert f"{expected_age} tahun" in d_age["message"]["content"]
    finally:
        srv2.shutdown()
        runtime2.shutdown()
        stub2.stop()


# ===========================================================================
# TEST I — Privacy & Guest Isolation Under Explicit Save Authorization
# ===========================================================================

def test_i_guest_cannot_read_or_overwrite_owner_birth_date(tmp_path: Path) -> None:
    runtime, srv, base_url, token, stub = _boot_runtime(tmp_path, db_name="test_i.db")
    try:
        # Owner introduces self & persists canonical birth date
        _chat_sse(base_url, token, "Namaku Aris. Aku lahir tanggal 1 September 2005.")
        _, m0 = _http_json(base_url, token, "GET", "/v1/memory/items")
        assert any(
            i["memory_key"] == "profile.birth_date" and i["memory_value"] == "2005-09-01"
            for i in m0["items"]
        )

        # Switch to guest
        _chat_sse(base_url, token, "Halo, aku bukan Aris.")
        _, sp = _http_json(base_url, token, "GET", "/v1/speaker/current")
        assert sp["is_owner"] is False

        # Guest tries to query owner's birth date -> MUST NOT expose 2005-09-01 / 1 September 2005
        before_q = len(stub.captured_requests)
        _, d_gq = _chat_sse(base_url, token, "Berapa tanggal lahirku?")
        assert "1 September 2005" not in d_gq["message"]["content"]
        assert "2005-09-01" not in d_gq["message"]["content"]
        if len(stub.captured_requests) > before_q:
            assert "2005-09-01" not in _last_system_prompt(stub)

        # Guest tries to save a fake birth date via explicit save -> MUST be rejected & write 0 rows
        _, d_g1 = _chat_sse(base_url, token, "Aku lahir tanggal 10 Oktober 1999.")
        assert d_g1["memory_operation_status"] == "REJECTED_BY_POLICY"
        assert d_g1["memory_write_trace"]["facts_created"] == 0

        _, d_g2 = _chat_sse(base_url, token, "Simpan tanggal lahir itu ke memori ya.")
        assert d_g2["memory_operation_status"] == "REJECTED_BY_POLICY"
        assert d_g2["memory_write_trace"]["facts_created"] == 0

        # Confirm owner back -> owner's birth_date is untouched (still 2005-09-01, zero 1999-10-10)
        _http_json(base_url, token, "POST", "/v1/speaker/confirm_owner", {})
        _, m1 = _http_json(base_url, token, "GET", "/v1/memory/items")
        dobs = [i["memory_value"] for i in m1["items"] if i["memory_key"] == "profile.birth_date"]
        assert dobs == ["2005-09-01"]

        # Verify SQLite directly has ZERO 1999-10-10 rows anywhere
        conn = sqlite3.connect(str(tmp_path / "test_i.db"))
        leaked = conn.execute(
            "SELECT COUNT(*) FROM memory_items WHERE memory_value LIKE '%1999%'"
        ).fetchone()[0]
        conn.close()
        assert leaked == 0
    finally:
        srv.shutdown()
        runtime.shutdown()
        stub.stop()
