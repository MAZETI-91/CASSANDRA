"""Mandatory Regression & Acceptance Suite (Tests A–H) — Deliberate Response & Multi-Intent Optimization.

Covers:
- Deterministic date utilities (age, next birthday, age at next birthday, before/on/after birthday,
  leap day, unavailable clock).
- Test A: Single factual query ("Siapa nama lengkapku?") -> QUICK, direct correct answer.
- Test B: Multi-fact owner query ("Siapa nama lengkapku, aku kuliah di mana, dan sekarang semester berapa?")
  -> DELIBERATE, all 3 slots answered in one coherent reply, 0 memory writes.
- Test C: Multi-question DOB query ("Aku lahir tanggal berapa, berapa umurku sekarang, dan kapan ulang tahunku berikutnya?")
  -> DELIBERATE, deterministic DOB/age/next-birthday calculation, 0 static age stored.
- Test D: Inline DOB scenario ("Aku lahir tanggal 1 September 2005. Berapa umurku dan kapan ulang tahunku berikutnya?")
  -> DELIBERATE, deterministic calculation using actual runtime date + read-only question guard.
- Test E: Coding multi-intent ("Temukan bug ini, jelaskan penyebabnya, perbaiki, dan berikan contoh test.")
  -> DEEP, all 4 deliverables validated.
- Test F: Hybrid RAG + Exa ("Gunakan apa yang kamu ingat tentang proyekku untuk mencari perkembangan terbaru topik tersebut dan jelaskan hubungannya.")
  -> DEEP, personal topic retrieval + controlled Exa search + source-class separation + synthesis.
- Test G: No overthinking ("Terima kasih, Cassandra.") -> QUICK, enable_thinking=False, 0 revisions.
- Test H: Incomplete-answer regression -> validator detects missing slot & triggers exactly 1 controlled revision.
- Hidden thought non-leakage & streaming chunk-boundary stripping + reasoning-budget headroom + guest isolation.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional

from core.backends.base_backend import BackendGenerateResponse
from core.backends.llama_cpp_backend import LlamaCppBackend, strip_reasoning_from_content
from core.birth_dates import calculate_birth_date_schedule, get_local_current_date
from core.deliberate_response import (
    ResponseDepthTier,
    decompose_user_intent,
    validate_answer_completeness,
)
from core.llama_server_manager import LlamaServerConfig, LlamaServerManager
from core.local_api_server import CassandraCoreRuntime, create_api_server
from core.model_profiles import ModelProfileCatalog


class _ScriptedLlamaStub:
    """Deterministic capturing LLM stub supporting scripted multi-call replies (e.g. draft -> revision)."""

    def __init__(
        self,
        real_backend: Any,
        replies: Optional[list[str]] = None,
        reply_fn: Optional[Callable[[Any, int], str]] = None,
    ) -> None:
        self._real = real_backend
        self.replies = list(replies or ["Siap, aku bantu ya."])
        self.reply_fn = reply_fn
        self.captured_requests: list[Any] = []
        self.is_loaded: bool = True
        self.device: str = "cuda:0 (test_scripted)"
        self.dtype_name: str = "Q4_K_M"
        self.runtime_version: str = "test-scripted"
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
        call_idx = len(self.captured_requests)
        self.captured_requests.append(req)
        if self.reply_fn is not None:
            raw_text = self.reply_fn(req, call_idx)
        else:
            raw_text = self.replies[min(call_idx, len(self.replies) - 1)]
        clean_text, thought = strip_reasoning_from_content(raw_text)
        return BackendGenerateResponse(
            content=clean_text,
            reasoning_content=thought,
            prompt_tokens=180,
            generated_tokens=max(8, len(clean_text.split()) + 4),
            latency_ms=15.0,
            tokens_per_second=44.0,
            device=self.device,
            dtype=self.dtype_name,
            finish_reason="stop",
            runtime_backend="llama.cpp",
            runtime_version=self.runtime_version,
            model_sha256=self.model_sha256,
            thinking_disabled=not bool(getattr(req, "enable_thinking", False)),
        )


def _boot_test_app(
    tmp_path: Path,
    *,
    db_name: str = "deliberate_test.db",
    replies: Optional[list[str]] = None,
    reply_fn: Optional[Callable[[Any, int], str]] = None,
    seed_owner: bool = True,
):
    runtime = CassandraCoreRuntime(
        db_path=tmp_path / db_name,
        rag_db_path=tmp_path / "rag_deliberate.db",
        conv_db_path=tmp_path / "conv_deliberate.db",
        pid_registry_path=tmp_path / "pids_deliberate.json",
        skip_preload=True,
    )
    stub = _ScriptedLlamaStub(runtime.llama_backend, replies=replies, reply_fn=reply_fn)
    runtime.engine._llama_backend = stub  # type: ignore[assignment]
    runtime.engine._active_backend_name = "llama.cpp"

    if seed_owner:
        with runtime.memory_manager.profile_context.bound(
            runtime.owner_profile.profile_id, runtime.speaker_service.speaker
        ):
            runtime.memory_extractor.process_turn(
                user_message=(
                    "Nama lengkapku Muhamad Aris Setiawan, panggil aku Aris. "
                    "Aku kuliah di UDINUS Semarang jurusan Teknik Informatika. "
                    "Aku sekarang semester 5 dan magang di Bengkel Koding mengerjakan proyek hibah sistem RAG lokal."
                ),
                source_request_id="seed-owner-profile",
            )
            runtime.memory_extractor.process_turn(
                user_message="Aku lahir tanggal 1 September 2005.",
                source_request_id="seed-owner-dob",
            )

    token = "deliberate-test-token"
    srv = create_api_server(runtime, host="127.0.0.1", port=0, token=token)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return runtime, srv, f"http://127.0.0.1:{port}", token, stub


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


def _last_system_prompt(stub: _ScriptedLlamaStub) -> str:
    req = stub.captured_requests[-1]
    msgs = getattr(req, "messages", []) or []
    return "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "system")


# ===========================================================================
# DETERMINISTIC DATE UTILITIES (Section 5)
# ===========================================================================

def test_deterministic_date_schedule_exact_section5_and_edge_cases() -> None:
    # Exact Section 5 example: runtime date 2026-12-18, DOB 2005-09-01
    sched = calculate_birth_date_schedule("2005-09-01", on_date=date(2026, 12, 18))
    assert sched is not None
    assert sched.birth_date_display_id == "1 September 2005"
    assert sched.age_years == 21
    assert sched.birthday_has_passed_this_year is True
    assert sched.is_birthday_today is False
    assert sched.next_birthday_iso == "2027-09-01"
    assert sched.next_birthday_display_id == "1 September 2027"
    assert sched.age_at_next_birthday == 22
    assert sched.days_until_next_birthday == (date(2027, 9, 1) - date(2026, 12, 18)).days

    # Before birthday in 2026
    before = calculate_birth_date_schedule("2005-09-01", on_date=date(2026, 8, 31))
    assert before is not None
    assert before.age_years == 20
    assert before.birthday_has_passed_this_year is False
    assert before.next_birthday_iso == "2026-09-01"
    assert before.age_at_next_birthday == 21

    # On birthday itself
    today_bd = calculate_birth_date_schedule("2005-09-01", on_date=date(2026, 9, 1))
    assert today_bd is not None
    assert today_bd.age_years == 21
    assert today_bd.is_birthday_today is True
    assert today_bd.next_birthday_iso == "2027-09-01"
    assert today_bd.age_at_next_birthday == 22

    # Leap-day birthday handled safely in non-leap year
    leap = calculate_birth_date_schedule("2004-02-29", on_date=date(2026, 12, 18))
    assert leap is not None
    assert leap.age_years == 22
    assert leap.next_birthday_iso == "2027-02-28"

    # Unavailable current date -> communicates uncertainty, never invents
    unavail = calculate_birth_date_schedule("2005-09-01", on_date=None, allow_system_clock=False)
    assert unavail is not None
    assert unavail.age_years is None
    assert unavail.next_birthday_iso is None
    assert unavail.date_unavailable_reason is not None


# ===========================================================================
# TEST A — Single Factual Query (QUICK)
# ===========================================================================

def test_a_single_factual_query_quick_and_direct(tmp_path: Path) -> None:
    runtime, srv, base_url, token, stub = _boot_test_app(tmp_path, db_name="test_a.db")
    try:
        events, done = _chat_sse(base_url, token, "Siapa nama lengkapku?")
        reply = done["message"]["content"]
        assert "Muhamad Aris Setiawan" in reply
        assert len(stub.captured_requests) == 0  # Resolved directly via PersonalFactResolver
        tel = done["deliberate_telemetry"]
        assert tel["response_depth"] == "QUICK"
        assert tel["detected_intent_count"] == 1
        assert tel["revision_count"] == 0
        assert done["memory_write_trace"]["facts_created"] == 0
        assert any(ev == "status" and d.get("message") == "Menjawab" for ev, d in events)
    finally:
        srv.shutdown()
        runtime.shutdown()


# ===========================================================================
# TEST B — Multi-Fact Owner Query (DELIBERATE)
# ===========================================================================

def test_b_multi_fact_owner_query_all_three_slots(tmp_path: Path) -> None:
    runtime, srv, base_url, token, stub = _boot_test_app(
        tmp_path,
        db_name="test_b.db",
        replies=[
            "Nama lengkapmu adalah Muhamad Aris Setiawan, kamu kuliah di UDINUS Semarang, dan sekarang berada di Semester 5."
        ],
    )
    try:
        events, done = _chat_sse(
            base_url,
            token,
            "Siapa nama lengkapku, aku kuliah di mana, dan sekarang semester berapa?",
        )
        reply = done["message"]["content"]
        assert "Muhamad Aris Setiawan" in reply
        assert "UDINUS Semarang" in reply
        assert "Semester 5" in reply

        # Must NOT have been hijacked by single-slot PersonalFactResolver
        assert len(stub.captured_requests) == 1
        sys_p = _last_system_prompt(stub)
        assert "Muhamad Aris Setiawan" in sys_p
        assert "UDINUS Semarang" in sys_p
        assert "Semester 5" in sys_p

        tel = done["deliberate_telemetry"]
        assert tel["response_depth"] == "DELIBERATE"
        assert tel["detected_intent_count"] == 3
        assert set(tel["required_answer_slots"]) == {
            "owner_full_name",
            "owner_university",
            "owner_semester",
        }
        assert tel["validation_passed"] is True
        assert tel["revision_count"] == 0

        # Real generation phases emitted (no fake thinking phases)
        statuses = [d.get("message") for ev, d in events if ev == "status"]
        for expected_phase in ("Memahami permintaan", "Mengumpulkan konteks", "Menyusun jawaban", "Memeriksa kelengkapan", "Menjawab"):
            assert expected_phase in statuses

        # Read-only lookup -> ZERO memory writes
        assert done["memory_write_trace"]["facts_created"] == 0
        assert done["memory_write_trace"]["episodes_saved"] == 0
    finally:
        srv.shutdown()
        runtime.shutdown()


# ===========================================================================
# TEST C — Multi-Question DOB Query (DELIBERATE + Deterministic Date Calc)
# ===========================================================================

def test_c_multi_question_dob_age_and_next_birthday(tmp_path: Path) -> None:
    today = get_local_current_date() or date(2026, 12, 18)
    expected = calculate_birth_date_schedule("2005-09-01", on_date=today)
    assert expected is not None

    runtime, srv, base_url, token, stub = _boot_test_app(
        tmp_path,
        db_name="test_c.db",
        replies=[
            f"Kamu lahir pada {expected.birth_date_display_id}, umurmu saat ini {expected.age_years} tahun, "
            f"dan ulang tahunmu berikutnya jatuh pada {expected.next_birthday_display_id} "
            f"(saat itu kamu berusia {expected.age_at_next_birthday} tahun)."
        ],
    )
    try:
        _, done = _chat_sse(
            base_url,
            token,
            "Aku lahir tanggal berapa, berapa umurku sekarang, dan kapan ulang tahunku berikutnya?",
        )
        reply = done["message"]["content"]
        assert expected.birth_date_display_id in reply
        assert f"{expected.age_years} tahun" in reply
        assert expected.next_birthday_display_id in reply

        # Grounded prompt received exact deterministic calculations
        sys_p = _last_system_prompt(stub)
        assert expected.next_birthday_display_id in sys_p
        assert f"{expected.age_years} tahun" in sys_p

        tel = done["deliberate_telemetry"]
        assert tel["response_depth"] == "DELIBERATE"
        assert tel["date_calculation_used"] is True
        assert set(tel["required_answer_slots"]) == {"birth_date", "current_age", "next_birthday"}
        assert tel["validation_passed"] is True

        # Never stores static profile.age in SQLite!
        conn = sqlite3.connect(str(tmp_path / "test_c.db"))
        age_rows = conn.execute("SELECT COUNT(*) FROM memory_items WHERE memory_key = 'profile.age'").fetchone()[0]
        conn.close()
        assert age_rows == 0
    finally:
        srv.shutdown()
        runtime.shutdown()


# ===========================================================================
# TEST D — Current Scenario (Inline DOB + Dynamic Age + Next Birthday)
# ===========================================================================

def test_d_inline_dob_deterministic_calculation_without_prior_db_record(tmp_path: Path) -> None:
    today = get_local_current_date() or date(2026, 12, 18)
    expected = calculate_birth_date_schedule("2005-09-01", on_date=today)
    assert expected is not None

    # Boot with NO pre-seeded DOB in SQLite!
    runtime, srv, base_url, token, stub = _boot_test_app(
        tmp_path,
        db_name="test_d.db",
        seed_owner=False,
        replies=[
            f"Berdasarkan tanggal lahir 1 September 2005 per hari ini ({expected.current_date_display_id}), "
            f"umurmu sekarang {expected.age_years} tahun dan ulang tahunmu berikutnya pada {expected.next_birthday_display_id}."
        ],
    )
    try:
        _, done = _chat_sse(
            base_url,
            token,
            "Aku lahir tanggal 1 September 2005. Berapa umurku dan kapan ulang tahunku berikutnya?",
        )
        reply = done["message"]["content"]
        assert f"{expected.age_years} tahun" in reply
        assert expected.next_birthday_display_id in reply
        tel = done["deliberate_telemetry"]
        assert tel["response_depth"] == "DELIBERATE"
        assert tel["date_calculation_used"] is True
        assert set(tel["required_answer_slots"]) == {"current_age", "next_birthday"}
        assert tel["validation_passed"] is True
    finally:
        srv.shutdown()
        runtime.shutdown()


# ===========================================================================
# TEST E — Coding Multi-Intent (DEEP, 4 Deliverables)
# ===========================================================================

def test_e_coding_multi_intent_four_deliverables(tmp_path: Path) -> None:
    good_code_reply = (
        "1. **Bug:** Pembagi menggunakan `len(nums)`, bukan jumlah elemen positif, dan akan crash `ZeroDivisionError` bila list kosong.\n"
        "2. **Penyebab:** Karena angka nol/negatif ikut terhitung di `len(nums)`, rata-rata meleset.\n"
        "3. **Perbaikan:**\n"
        "```python\n"
        "def average_positive(nums):\n"
        "    positives = [n for n in nums if n > 0]\n"
        "    if not positives:\n"
        "        return 0.0\n"
        "    return sum(positives) / len(positives)\n"
        "```\n"
        "4. **Contoh Test:**\n"
        "```python\n"
        "assert average_positive([10, -2, 5, 0, 3]) == 6.0\n"
        "assert average_positive([]) == 0.0\n"
        "```"
    )
    runtime, srv, base_url, token, stub = _boot_test_app(
        tmp_path, db_name="test_e.db", replies=[good_code_reply]
    )
    try:
        prompt = (
            "Temukan bug ini, jelaskan penyebabnya, perbaiki, dan berikan contoh test:\n"
            "```python\n"
            "def average_positive(nums):\n"
            "    total = 0\n"
            "    for n in nums:\n"
            "        if n > 0:\n"
            "            total += n\n"
            "    return total / len(nums)\n"
            "```"
        )
        _, done = _chat_sse(base_url, token, prompt)
        tel = done["deliberate_telemetry"]
        assert tel["response_depth"] == "DEEP"
        assert set(tel["required_answer_slots"]) == {
            "bug_identification",
            "root_cause",
            "fixed_code",
            "test_example",
        }
        assert tel["validation_passed"] is True
        assert tel["revision_count"] == 0
        # Ensure generous token budget (not choked to 256)
        assert stub.captured_requests[0].max_new_tokens >= 1024
    finally:
        srv.shutdown()
        runtime.shutdown()


# ===========================================================================
# TEST F — Hybrid RAG and Exa (DEEP + Source Separation + Synthesis)
# ===========================================================================

def test_f_hybrid_rag_and_exa_separation_and_synthesis(tmp_path: Path) -> None:
    hybrid_reply = (
        "Dari memori lokalmu, kamu sedang mengerjakan proyek hibah sistem RAG lokal di Bengkel Koding. "
        "Dari sumber eksternal (Exa), perkembangan terbaru hybrid RAG berfokus pada Reciprocal Rank Fusion "
        "dan semantic reranking ringan di perangkat lokal. Hubungannya langsung relevan dengan proyekmu "
        "karena menggabungkan SQLite FTS5 dengan embedding lokal meningkatkan akurasi pencarian sinonim."
    )
    runtime, srv, base_url, token, stub = _boot_test_app(
        tmp_path, db_name="test_f.db", replies=[hybrid_reply]
    )
    try:
        # Mock Exa provider transport cleanly (zero live network required in unit test)
        runtime.exa_provider.config.enabled = True
        runtime.exa_provider.config.ask_every_time = False
        runtime.exa_provider._api_key_getter = lambda: "test-exa-key-isolated"  # type: ignore[assignment]
        runtime.exa_provider._http_post = lambda url, headers, payload, timeout: (  # type: ignore[assignment]
            200,
            {
                "results": [
                    {
                        "title": "Hybrid RAG & Local Reranking Advances 2026",
                        "url": "https://example.org/hybrid-rag-2026",
                        "publishedDate": "2026-12-10",
                        "highlights": [
                            "Combining BM25/FTS5 lexical search with dense embeddings via RRF improves recall."
                        ],
                    }
                ]
            },
        )

        _, done = _chat_sse(
            base_url,
            token,
            "Gunakan apa yang kamu ingat tentang proyekku untuk mencari perkembangan terbaru topik tersebut dan jelaskan hubungannya.",
        )
        tel = done["deliberate_telemetry"]
        assert tel["response_depth"] == "DEEP"
        assert set(tel["required_answer_slots"]) == {
            "personal_topic_context",
            "external_research",
            "synthesis_relationship",
        }
        assert tel["validation_passed"] is True
        assert done["message"]["meta"]["rag_used_external_web"] is True
        src_classes = done["memory_retrieval_trace"]["source_classes"]
        assert "PERSONAL_MEMORY" in src_classes
        assert "EXTERNAL_WEB" in src_classes
        assert "https://example.org/hybrid-rag-2026" in done["message"]["content"]
    finally:
        srv.shutdown()
        runtime.shutdown()


# ===========================================================================
# TEST G — No Overthinking ("Terima kasih, Cassandra.")
# ===========================================================================

def test_g_no_overthinking_on_simple_thanks(tmp_path: Path) -> None:
    runtime, srv, base_url, token, stub = _boot_test_app(
        tmp_path,
        db_name="test_g.db",
        replies=["Sama-sama, Aris!"],
    )
    try:
        events, done = _chat_sse(base_url, token, "Terima kasih, Cassandra.")
        assert len(stub.captured_requests) == 1
        assert stub.captured_requests[0].enable_thinking is False
        assert stub.captured_requests[0].max_new_tokens <= 128

        tel = done["deliberate_telemetry"]
        assert tel["response_depth"] == "QUICK"
        assert tel["thinking_enabled_for_turn"] is False
        assert tel["revision_count"] == 0
        assert tel["required_answer_slots"] == []
        # Must NOT run completeness checker on a trivial thank-you!
        statuses = [d.get("message") for ev, d in events if ev == "status"]
        assert "Memeriksa kelengkapan" not in statuses
    finally:
        srv.shutdown()
        runtime.shutdown()


# ===========================================================================
# TEST H — Incomplete-Answer Regression (Triggers Exactly 1 Controlled Revision)
# ===========================================================================

def test_h_incomplete_draft_triggers_one_controlled_revision(tmp_path: Path) -> None:
    # Call 0 (initial draft) intentionally OMITS university & semester!
    # Call 1 (controlled revision) completes all 3 slots!
    runtime, srv, base_url, token, stub = _boot_test_app(
        tmp_path,
        db_name="test_h.db",
        replies=[
            "Nama lengkapmu adalah Muhamad Aris Setiawan.",
            "Nama lengkapmu adalah Muhamad Aris Setiawan, kamu kuliah di UDINUS Semarang, dan sekarang berada di Semester 5.",
        ],
    )
    try:
        events, done = _chat_sse(
            base_url,
            token,
            "Siapa nama lengkapku, aku kuliah di mana, dan sekarang semester berapa?",
        )
        # Exactly 2 LLM calls: 1 initial incomplete draft + 1 controlled revision (NEVER unbounded!)
        assert len(stub.captured_requests) == 2
        rev_msgs = stub.captured_requests[1].messages
        assert "REVISI TERKONTROL (1x)" in rev_msgs[-1]["content"]
        assert "UDINUS Semarang" in rev_msgs[-1]["content"]
        assert "Semester 5" in rev_msgs[-1]["content"]

        reply = done["message"]["content"]
        assert "Muhamad Aris Setiawan" in reply
        assert "UDINUS Semarang" in reply
        assert "Semester 5" in reply

        tel = done["deliberate_telemetry"]
        assert tel["response_depth"] == "DELIBERATE"
        assert tel["revision_count"] == 1
        assert tel["validation_passed"] is True
        assert tel["validation_missing_slots"] == []

        statuses = [d.get("message") for ev, d in events if ev == "status"]
        assert "Memeriksa kelengkapan" in statuses
    finally:
        srv.shutdown()
        runtime.shutdown()


# ===========================================================================
# HIDDEN THOUGHT NON-LEAKAGE, PROFILE CONFIG & GUEST PRIVACY GUARDS
# ===========================================================================

def test_hidden_thought_stripping_and_budget_profile_isolation(tmp_path: Path) -> None:
    # 1. Gemma 4 <|channel>thought...<channel|> and <think>...</think> NEVER leak
    raw = "<|channel>thought\nLet me check Aris's birthday...\n<channel|>Tanggal lahirmu 1 September 2005."
    clean, thought = strip_reasoning_from_content(raw)
    assert clean == "Tanggal lahirmu 1 September 2005."
    assert thought is not None and "Aris's birthday" in thought
    assert "<|channel>" not in clean and "<channel|>" not in clean

    # 2. Isolated experimental thinking profile exists without mutating primary D3 reasoning off
    cat = ModelProfileCatalog.from_app_config()
    primary = cat.get_profile("gemma4-e4b-q4-k-m-text-fullvram")
    assert primary is not None and primary.reasoning_mode == "off"

    exp_cat = ModelProfileCatalog.from_app_config(
        experimental_config_path=cat.project_root / "configs" / "experimental_gemma4_thinking_profile.json"
    )
    thinking = exp_cat.get_profile("gemma4-e4b-q4-k-m-text-fullvram-thinking")
    assert thinking is not None
    assert thinking.reasoning_mode == "auto"
    assert thinking.reasoning_format == "deepseek"
    assert thinking.reasoning_budget == 512
    assert thinking.override_tensor == primary.override_tensor
    assert thinking.load_mode == primary.load_mode == "dio"
    assert thinking.lazy_mode == primary.lazy_mode == "off"

    # 3. LlamaServerManager renders --reasoning-budget flag cleanly
    srv_cfg = thinking.to_server_config(LlamaServerConfig())
    mgr = LlamaServerManager(config=srv_cfg)
    args = mgr.build_launch_args()
    assert "--reasoning" in args and args[args.index("--reasoning") + 1] == "auto"
    assert "--reasoning-format" in args and args[args.index("--reasoning-format") + 1] == "deepseek"
    assert "--reasoning-budget" in args and args[args.index("--reasoning-budget") + 1] == "512"

    # 4. Guest privacy guard on multi-intent owner query (ZERO owner facts leaked!)
    runtime, srv, base_url, token, stub = _boot_test_app(
        tmp_path,
        db_name="test_guest_multi.db",
        replies=["Maaf, aku belum punya informasi nama lengkap, kampus, atau semester untukmu."],
    )
    try:
        _chat_sse(base_url, token, "Halo, aku bukan Aris.")
        before_n = len(stub.captured_requests)
        _, d_g = _chat_sse(
            base_url,
            token,
            "Siapa nama lengkapku, aku kuliah di mana, dan sekarang semester berapa?",
        )
        assert "Muhamad Aris Setiawan" not in d_g["message"]["content"]
        assert "UDINUS" not in d_g["message"]["content"]
        if len(stub.captured_requests) > before_n:
            sys_g = _last_system_prompt(stub)
            assert "Muhamad Aris Setiawan" not in sys_g
            assert "UDINUS" not in sys_g
    finally:
        srv.shutdown()
        runtime.shutdown()
