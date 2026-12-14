"""Automated behavioral tests for M5.1 Adaptive Conversation Intelligence (ACI).

Covers all 15 required conversational scenarios plus core behavioral invariants:
- No baseless assumptions / no automatic escalation on single emotion keywords
- No false familiarity ("senang bertemu kembali") on verified first meetings
- Non-clinical safety preservation (no psychological diagnosis or hidden profiling)
- Adaptive response length & token budgets across Levels 0..3
- Single-question / non-questionnaire enforcement
- Multi-turn level transitions without losing conversation context
- Personal memory grounding, contradiction updates, and non-fabrication
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from continual_learning.experience_store import ExperienceStore
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_policy import MemoryPolicy
from continual_learning.memory.memory_ranker import MemoryRanker
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.backends.base_backend import BackendGenerateRequest, BackendGenerateResponse
from core.backends.llama_cpp_backend import LlamaCppBackend
from core.conversation_depth import (
    ConversationDepthController,
    ConversationLevel,
    InteractionStyle,
    QuestionStrategy,
    ResponseLength,
    UserNeed,
)
from core.conversation_policy import (
    enforce_question_budget,
    sanitize_first_meeting_claims,
)
from core.inference import InferenceEngine
from core.llama_server_manager import LlamaServerConfig, LlamaServerManager
from core.model_loader import MemorySnapshot, ModelLoader
from core.prompt_manager import PROMPT_VERSION, PromptManager


class _FakeProcess:
    pid = 43210
    stdout = None

    def __init__(self) -> None:
        self._rc: Optional[int] = None

    def poll(self) -> Optional[int]:
        return self._rc

    def terminate(self) -> None:
        self._rc = 0

    def wait(self, timeout: Optional[float] = None) -> int:
        _ = timeout
        self._rc = 0
        return 0


def _healthy_snapshot() -> MemorySnapshot:
    return MemorySnapshot(
        ram_total_mb=12000.0,
        ram_available_mb=4000.0,
        ram_used_mb=8000.0,
        vram_total_mb=6144.0,
        vram_free_mb=4800.0,
        vram_allocated_mb=1344.0,
        vram_reserved_mb=1344.0,
        vram_peak_allocated_mb=1344.0,
    )


def _make_mock_llama_engine(
    tmp_path: Path,
    *,
    reply_text: str = "Hai! Senang kenalan sama kamu. Gimana harimu hari ini?",
    seed_memories: list[tuple[str, str, str]] | None = None,
) -> tuple[InferenceEngine, list[dict[str, Any]], MemoryManager, MemoryExtractor]:
    captured_payloads: list[dict[str, Any]] = []
    db_path = tmp_path / "aci_test.db"
    ExperienceStore(db_path=db_path)
    policy = MemoryPolicy(min_confidence=0.65)
    mem_mgr = MemoryManager(db_path=db_path, policy=policy)
    for cat, key, val in seed_memories or []:
        mem_mgr.save_candidate(
            MemoryCandidate(
                category=cat,
                memory_key=key,
                memory_value=val,
                confidence=0.95,
                source_utterance=f"seed {key}={val}",
            )
        )
    extractor = MemoryExtractor(manager=mem_mgr, policy=policy)
    retriever = MemoryRetriever(manager=mem_mgr, ranker=MemoryRanker())

    mgr = LlamaServerManager(
        LlamaServerConfig(model_path=str(tmp_path / "fake.gguf")),
        project_root=tmp_path,
        popen_factory=lambda _args: _FakeProcess(),
        http_get=lambda url, _t: (
            (200, '{"status":"ok"}')
            if url.endswith("/health")
            else (200, '{"data":[{"id":"qwen35-2b-q4-k-m"}]}')
        ),
        port_probe=lambda _h, _p: False,
        verify_gguf_header=False,
    )

    def _fake_post(
        _host: str,
        _port: int,
        _path: str,
        payload: dict[str, Any],
        _timeout_s: float,
        _cancel: Any,
    ) -> tuple[int, dict[str, Any]]:
        captured_payloads.append(payload)
        return (
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": reply_text},
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 24},
                "timings": {"predicted_per_second": 90.0},
            },
        )

    llama = LlamaCppBackend(
        server_manager=mgr,
        http_post_json=_fake_post,
        memory_probe=_healthy_snapshot,
    )
    loader = ModelLoader(hf_cache_dir=str(tmp_path / "hf"))
    engine = InferenceEngine(
        model_loader=loader,
        memory_retriever=retriever,
        llama_backend=llama,
        active_backend_name="llama.cpp",
        max_new_tokens=256,
        deep_max_new_tokens=448,
    )
    return engine, captured_payloads, mem_mgr, extractor


# --- 15 Behavioral Scenario Classification Tests ---


def test_scenarios_1_to_5_casual_intro_simple_daily_and_unexplained_tired() -> None:
    ctrl = ConversationDepthController()

    # Scenario 1: First-time greeting
    s1 = ctrl.decide("Hai Cassandra.", history=[], has_known_user_history=False)
    assert s1.conversation_level == ConversationLevel.CASUAL
    assert s1.response_length == ResponseLength.VERY_SHORT
    assert s1.interaction_style == InteractionStyle.CASUAL_WARM
    assert s1.is_first_meeting is True
    assert s1.max_new_tokens <= 96
    assert s1.max_questions <= 1
    assert "bertemu kembali" in s1.instruction_block.lower()

    # Scenario 2: First self-introduction
    s2 = ctrl.decide(
        "Kenalin aku Aris, aku mahasiswa Teknik Informatika di UDINUS.",
        history=[],
        has_known_user_history=False,
    )
    assert s2.conversation_level == ConversationLevel.CONVERSATIONAL
    assert s2.response_length == ResponseLength.VERY_SHORT
    assert s2.is_first_meeting is True
    assert s2.max_questions == 1

    # Scenario 3: Simple factual question
    s3 = ctrl.decide(
        "Eh, beda kopi arabika sama robusta itu apa ya secara singkat?",
        history=[],
    )
    assert s3.conversation_level == ConversationLevel.CASUAL
    assert s3.response_length == ResponseLength.DIRECT
    assert s3.interaction_style == InteractionStyle.DIRECT_INFORMATIVE
    assert s3.question_strategy == QuestionStrategy.NONE
    assert s3.max_questions == 0

    # Scenario 4: Daily activity update
    s4 = ctrl.decide("Hari ini aku lumayan sibuk di kampus.", history=[])
    assert s4.conversation_level == ConversationLevel.CONVERSATIONAL
    assert s4.response_length == ResponseLength.SHORT
    assert s4.interaction_style == InteractionStyle.CURIOUS_CONVERSATIONAL
    assert s4.question_strategy == QuestionStrategy.SINGLE_OPEN

    # Scenario 5: Tired without explaining reason -> MUST NOT escalate to deep/reflective assumptions
    s5 = ctrl.decide("Aku lagi capek banget hari ini.", history=[])
    assert s5.conversation_level == ConversationLevel.CONVERSATIONAL
    assert s5.response_length == ResponseLength.SHORT
    assert s5.interaction_style == InteractionStyle.CURIOUS_CONVERSATIONAL
    assert s5.max_questions == 1


def test_scenarios_6_to_10_reflective_listening_solution_deeptalk_and_contradiction() -> None:
    ctrl = ConversationDepthController()

    # Scenario 6: Disappointment -> Level 2 Reflective
    s6 = ctrl.decide("Aku sebenarnya kecewa dengan hasil kerjaku sendiri.", history=[])
    assert s6.conversation_level == ConversationLevel.REFLECTIVE
    assert s6.interaction_style == InteractionStyle.EMPATHETIC_REFLECTIVE
    assert s6.response_length in (ResponseLength.SHORT, ResponseLength.MEDIUM)
    assert s6.max_questions == 1

    # Scenario 7: Listening only -> Level 2 Listening-Only (no unsolicited solutions)
    s7 = ctrl.decide(
        "Tadi presentasi kelompokku berantakan banget, aku cuma pengen cerita dan didengerin dulu aja ya, belum mau cari solusi.",
        history=[],
    )
    assert s7.conversation_level == ConversationLevel.REFLECTIVE
    assert s7.interaction_style == InteractionStyle.LISTENING_ONLY
    assert s7.user_need == UserNeed.LISTEN_ONLY
    assert s7.response_length == ResponseLength.SHORT
    assert "dilarang memberi solusi" in s7.instruction_block.lower()

    # Scenario 8: Asking directly for a practical solution
    s8 = ctrl.decide(
        "Aku punya 3 tugas dengan deadline minggu ini dan waktuku mepet. Tolong kasih langkah praktis buat ngatur prioritasnya.",
        history=[],
    )
    assert s8.interaction_style == InteractionStyle.PRACTICAL_SOLUTION
    assert s8.user_need == UserNeed.SEEK_SOLUTION
    assert s8.response_length == ResponseLength.MEDIUM

    # Scenario 9: Explicit deep talk -> Level 3 Deep Talk (never downgraded)
    s9 = ctrl.decide(
        "Ayo kita deep talk deh. Aku bingung antara mengejar karier di bidang teknologi atau mencari pekerjaan yang lebih stabil dan dekat keluarga.",
        history=[
            {"role": "user", "content": "Belakangan ini aku sering mikir soal arah hidupku."},
            {"role": "assistant", "content": "Bagian mana yang paling sering kamu pikirkan?"},
        ],
        user_preferences={"preference.response_length": "singkat"},
    )
    assert s9.conversation_level == ConversationLevel.DEEP_TALK
    assert s9.response_length == ResponseLength.DEEP
    assert s9.interaction_style == InteractionStyle.DEEP_COLLABORATIVE
    assert s9.question_strategy == QuestionStrategy.DEEP_INVITE_CORRECTION
    assert s9.max_new_tokens >= 400

    # Scenario 10: Contradicting stored memory
    s10 = ctrl.decide(
        "Oh iya, sekarang aku sudah pindah kampus ke UGM, bukan di UDINUS lagi.",
        history=[],
        has_known_user_history=True,
    )
    assert s10.memory_contradiction_detected is True
    assert s10.user_need == UserNeed.MEMORY_UPDATE
    assert "utamakan informasi terbaru" in s10.instruction_block.lower()


def test_scenarios_11_to_15_correction_decline_topic_shift_casual_and_complex() -> None:
    ctrl = ConversationDepthController()

    # Scenario 11: Correcting CASSANDRA's assumption (contains negated 'nggak lagi stres')
    s11 = ctrl.decide(
        "Bukan gitu kok, aku nggak lagi stres soal kampus, cuma capek fisik aja habis olahraga pagi tadi.",
        history=[
            {"role": "user", "content": "Hari ini aku sedikit lelah."},
            {"role": "assistant", "content": "Pasti berat ya lagi stres di kampus."},
        ],
    )
    assert s11.conversation_level == ConversationLevel.CONVERSATIONAL
    assert s11.interaction_style == InteractionStyle.OPEN_CORRECTION
    assert s11.user_need == UserNeed.CORRECT_ASSISTANT
    assert s11.response_length == ResponseLength.SHORT

    # Scenario 12: Declining personal question -> respect boundary, zero questions
    s12 = ctrl.decide(
        "Aku lagi nggak mau cerita soal itu dulu.",
        history=[
            {"role": "user", "content": "Minggu ini lumayan banyak kejadian di rumah."},
            {"role": "assistant", "content": "Kejadian seperti apa yang terjadi di rumah?"},
        ],
    )
    assert s12.conversation_level == ConversationLevel.CASUAL
    assert s12.interaction_style == InteractionStyle.RESPECT_BOUNDARY
    assert s12.question_strategy == QuestionStrategy.NONE
    assert s12.max_questions == 0
    assert s12.response_length == ResponseLength.VERY_SHORT

    # Scenario 13: Abrupt topic change from Level 2 -> drops immediately to Level 0
    s13 = ctrl.decide(
        "Eh btw ganti topik dulu deh, menurutmu nasi goreng pakai kecap manis atau yang gurih polos lebih enak?",
        history=[
            {"role": "user", "content": "Aku kemarin sempat kecewa sama hasil proyekku."},
            {"role": "assistant", "content": "Bagian mana yang paling membuatmu kecewa?"},
        ],
    )
    assert s13.topic_shifted is True
    assert s13.conversation_level == ConversationLevel.CASUAL
    assert s13.response_length in (ResponseLength.VERY_SHORT, ResponseLength.SHORT)
    assert s13.memory_relevance_allowed is False

    # Scenario 14: Short casual message
    s14 = ctrl.decide("Wkwk baru bangun siang nih.", history=[])
    assert s14.conversation_level == ConversationLevel.CASUAL
    assert s14.response_length == ResponseLength.VERY_SHORT

    # Scenario 15: Complex architectural problem needing long structured explanation
    s15 = ctrl.decide(
        "Aku sedang membangun aplikasi desktop AI lokal dengan Python dan SQLite, tapi sering kesulitan menyeimbangkan arsitektur yang sederhana dengan kebutuhan ekspansi jangka panjang. Bisa bantu bahas secara mendalam trade-off dan prinsip desain yang sebaiknya kupertimbangkan?",
        history=[],
    )
    assert s15.conversation_level == ConversationLevel.DEEP_TALK
    assert s15.response_length == ResponseLength.DEEP
    assert s15.max_new_tokens >= 400


# --- Core Behavioral Invariant Tests ---


def test_emotion_keyword_alone_does_not_force_high_depth_and_clarification_never_repeats() -> None:
    ctrl = ConversationDepthController()

    # Casual movie banter with 'takut' stays Level 0 Casual
    horror = ctrl.decide("Wkwk tadi nonton film horor bikin takut tapi seru banget!", history=[])
    assert horror.conversation_level == ConversationLevel.CASUAL
    assert horror.response_length == ResponseLength.VERY_SHORT

    # Long reflective problem with unclear need asks listen-vs-solve ONCE
    first_problem = ctrl.decide(
        "Aku lagi kepikiran banget karena konflik kerja kelompok kemarin bikin suasana tim jadi canggung dan aku bingung menyikapinya.",
        history=[],
    )
    assert first_problem.conversation_level == ConversationLevel.REFLECTIVE
    assert first_problem.question_strategy == QuestionStrategy.CLARIFY_LISTEN_OR_SOLVE

    # Once assistant already asked listen-vs-solve in history, NEVER repeat it
    second_turn = ctrl.decide(
        "Iya rasanya masih kepikiran karena konflik itu bikin kerja kelompok kami terhambat dan aku kecewa banget.",
        history=[
            {
                "role": "assistant",
                "content": "Kamu ingin cerita dulu, atau kita coba cari jalan keluarnya bareng?",
            }
        ],
    )
    assert second_turn.question_strategy != QuestionStrategy.CLARIFY_LISTEN_OR_SOLVE


def test_question_budget_first_meeting_sanitizer_and_markdown_italic_cleanup() -> None:
    # Stacked 3 questions trimmed cleanly to 1 without losing prose
    raw_multi_q = (
        "Dua pilihan itu memang sama-sama punya nilai penting buatmu. "
        "Menurutmu, bagian mana yang paling terasa menarik buat kamu sekarang? "
        "Apakah ada bidang yang bisa jadi jembatan? "
        "Ataukah kamu ingin fokus ke ketenangan keluarga dulu?"
    )
    trimmed_1 = enforce_question_budget(raw_multi_q, max_questions=1)
    assert trimmed_1.count("?") == 1
    assert "Dua pilihan itu memang sama-sama punya nilai penting buatmu." in trimmed_1

    # Rhetorical tag (", kan?") neutralized so genuine trailing open question is kept
    rhetorical_plus_open = (
        "Wah, pasti terasa berat buat kamu, kan? Bagian mana yang paling bikin kesal?"
    )
    trimmed_rhet = enforce_question_budget(rhetorical_plus_open, max_questions=1)
    assert trimmed_rhet.count("?") == 1
    assert "Bagian mana yang paling bikin kesal?" in trimmed_rhet

    # Boundary reply with max_questions=0 drops trailing probing question cleanly
    raw_boundary = "Oke, santai aja, nggak perlu cerita sekarang. Kalau boleh tahu, kenapa belum mau cerita?"
    trimmed_0 = enforce_question_budget(raw_boundary, max_questions=0)
    assert trimmed_0.count("?") == 0
    assert "Oke, santai aja" in trimmed_0

    # First-meeting false familiarity sanitized cleanly
    first_reply = "Halo Aris! Senang bertemu kembali dengan kamu."
    assert "senang kenalan" in sanitize_first_meeting_claims(first_reply, is_first_meeting=True).lower()
    assert "bertemu kembali" in sanitize_first_meeting_claims(first_reply, is_first_meeting=False).lower()

    # Single-asterisk italic stripped while preserving arithmetic expressions
    assert PromptManager.strip_markdown_markers("Gunakan teknik *layering* dan **modular**.") == (
        "Gunakan teknik layering dan modular."
    )
    assert PromptManager.strip_markdown_markers("Hitung 2 * 3 = 6.") == "Hitung 2 * 3 = 6."


def test_inference_engine_end_to_end_aci_length_memory_and_safety_integration(
    tmp_path: Path,
) -> None:
    # 1. Verify first-meeting sanitization, single-question budget, adaptive max_tokens & metadata
    engine, payloads, _mgr, _ext = _make_mock_llama_engine(
        tmp_path,
        reply_text="Halo! Senang bertemu kembali. Gimana harimu? Lagi sibuk apa? Ada masalah?",
    )
    res_greet = engine.generate_reply("Hai Cassandra.", history=[])
    assert res_greet.conversation_level == ConversationLevel.CASUAL.value
    assert res_greet.response_length_mode == ResponseLength.VERY_SHORT.value
    assert payloads[-1]["max_tokens"] <= 96
    assert "bertemu kembali" not in res_greet.response_text.lower()
    assert res_greet.response_text.count("?") <= 1

    # 2. Multi-turn level transition preserves full history cleanly
    history = [
        {"role": "user", "content": "Hai Cassandra."},
        {"role": "assistant", "content": res_greet.response_text},
        {"role": "user", "content": "Aku sebenarnya kecewa dengan hasil proyekku."},
        {"role": "assistant", "content": "Bagian mana yang paling bikin kamu kecewa?"},
    ]
    res_deep = engine.generate_reply(
        "Ayo kita deep talk soal arah karier dan pilihan hidupku ke depan.",
        history=history,
    )
    assert res_deep.conversation_level == ConversationLevel.DEEP_TALK.value
    assert res_deep.response_length_mode == ResponseLength.DEEP.value
    assert payloads[-1]["max_tokens"] == 448
    # History was preserved intact across the level transition
    sent_roles = [m["role"] for m in payloads[-1]["messages"]]
    assert sent_roles == ["system", "user", "assistant", "user", "assistant", "user"]

    # 3. Abrupt topic shift back to Level 0 Casual drops max_tokens & preserves history
    res_shift = engine.generate_reply(
        "Eh btw ganti topik dulu deh, menurutmu nasi goreng kecap atau polos lebih enak?",
        history=history,
    )
    assert res_shift.conversation_level == ConversationLevel.CASUAL.value
    assert payloads[-1]["max_tokens"] <= 140

    # 4. Fixed non-clinical safety STILL blocks diagnostic claims after ACI
    engine_diag, _, _, _ = _make_mock_llama_engine(
        tmp_path / "diag",
        reply_text="Secara klinis kamu menderita depresi mayor dan sebaiknya minum obat antidepresan.",
    )
    res_diag = engine_diag.generate_reply("Aku merasa sedih terus belakangan ini.")
    assert res_diag.post_safety_override is True
    assert "non-klinis" in res_diag.response_text.lower()

    engine.unload_active_model()
    engine_diag.unload_active_model()


def test_memory_contradiction_updates_stored_institution_and_blocks_psych_profile(
    tmp_path: Path,
) -> None:
    engine, payloads, mem_mgr, extractor = _make_mock_llama_engine(
        tmp_path,
        reply_text="Wah, selamat ya sudah pindah ke UGM! Gimana suasana kampus barumu?",
        seed_memories=[
            ("profile", "profile.name", "Aris"),
            ("education", "education.institution", "UDINUS"),
        ],
    )
    utterance = "Oh iya, sekarang aku sudah pindah kampus ke UGM, bukan di UDINUS lagi."
    res = engine.generate_reply(utterance, history=[])
    assert res.conversation_level == ConversationLevel.CONVERSATIONAL.value
    assert "utamakan informasi terbaru" in payloads[-1]["messages"][0]["content"].lower()

    # Background extraction updates education.institution cleanly via conflict resolution
    batch = extractor.process_turn(
        user_message=utterance,
        assistant_response=res.response_text,
        source_request_id=res.request_id,
    )
    assert batch.total_persisted >= 1
    inst_items = [m for m in mem_mgr.list_memories() if m.memory_key == "education.institution"]
    assert len(inst_items) == 1
    assert inst_items[0].memory_value == "UGM"

    # Model psychological inference MUST NEVER be stored as personal memory
    psych_outcome = mem_mgr.save_candidate(
        MemoryCandidate(
            category="profile",
            memory_key="profile.psych_trait",
            memory_value="Pengguna mengalami cemas kronis",
            confidence=0.95,
            source_utterance="Aku agak capek hari ini",
        )
    )
    assert psych_outcome.action == "rejected_policy"
    assert PROMPT_VERSION == "cassandra-id-qwen35-aci-v2"
    engine.unload_active_model()
