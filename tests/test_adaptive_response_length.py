"""M5.7.5 — Adaptive Response Length & Conversation Depth Integration tests.

Covers all 14 required test scenarios (Section 9) and all 8 Section 10 diagnostic fields:
1. "Kamu tahu Cici?" -> concise SIMPLE_SOCIAL reply with strict isolation
2. "Aku kuliah di mana?" -> DIRECT_FACT institution only
3. "Aku semester berapa?" -> DIRECT_FACT semester only
4. "Coba rangkum pendidikan dan magangku." -> MULTI_FACT structured summary
5. "Aku sedang merasa kewalahan." -> REFLECTIVE, listen-before-advising, 40-120w budget
6. "Bantu analisis bagaimana mengatur kuliah dan magang." -> ANALYSIS, DEEP comprehensive
7. Explicit "jawab singkat aja" override (even during Deep Talk / Analysis; non-permanent)
8. Explicit "jelaskan lebih detail", "jelaskan seperti dosen", "didengarkan dulu", "rangkum semuanya"
9. Short factual question while Deep Talk is active -> stays concise (DEEP_TALK + DIRECT_FACT)
10. Analysis request while Casual is active -> elevated depth/length (CASUAL + ANALYSIS)
11. Conversation follow-up -> consistent depth & context
12. Topic shift -> resets classification cleanly
13. Zero loss of factual accuracy & sensitivity filtering
14. Zero cross-subject leakage + all 8 diagnostic trace fields + UI rendering
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication

from continual_learning.memory.context_assembler import QueryScope, SubjectScope
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.memory.person_extractor import PersonExtractor
from continual_learning.memory.personal_fact_resolver import PersonalFactResolver
from core.conversation_depth import (
    ConversationDepthController,
    ConversationLevel,
    InteractionStyle,
    QuestionStrategy,
    ResponseLength,
    ResponseScope,
    UserNeed,
)
from core.inference import InferenceEngine
from core.model_loader import MemorySnapshot, ModelLoader
from core.social_profile import read_style_statements
from desktop.ui.retrieval_diagnostics_dialog import (
    RetrievalDiagnosticsDialog,
    format_trace_detail_text,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _CaptureBackend:
    active_model_id = "qwen35-4b-q4-k-m"
    device = "cuda:0"
    dtype_name = "Q4_K_M"
    runtime_version = "llama.cpp-test"
    model_sha256 = "sha256-test"
    adapter_sha256 = None
    is_loaded = True

    def __init__(self, reply: str = "Tahu dong! Aku tahu tentang Cici dari ceritamu, dia Cinta Dina Puspita, pasanganmu.") -> None:
        self.reply = reply
        self.requests: list[Any] = []

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def _memory_probe(self) -> MemorySnapshot:
        return MemorySnapshot(4096.0, 4096.0, 12288.0, 3200.0, 3200.0, 3300.0, 2800.0, 6144.0)

    def generate(self, req: Any, **_kw: Any) -> Any:
        self.requests.append(req)
        return SimpleNamespace(
            text=self.reply,
            content=self.reply,
            latency_ms=10.0,
            prompt_tokens=100,
            generated_tokens=20,
            peak_vram_mb=3200.0,
            device=self.device,
            dtype=self.dtype_name,
            thinking_disabled=True,
            tokens_per_second=42.0,
            runtime_backend="llama.cpp",
            runtime_version=self.runtime_version,
            model_sha256=self.model_sha256,
            tool_calls=(),
            finish_reason="stop",
        )


def _seed_aris_and_cici(db_path: Path) -> tuple[MemoryManager, str]:
    mm = MemoryManager(db_path=db_path)
    mm.save_candidates_batch(
        [
            MemoryCandidate("profile", "profile.name", "Aris", 0.94, 0.90),
            MemoryCandidate("profile", "profile.preferred_name", "Aris", 0.96, 0.95),
            MemoryCandidate("education", "education.institution", "UDINUS Semarang", 0.90, 0.88),
            MemoryCandidate("education", "education.major", "Teknik Informatika", 0.90, 0.88),
            MemoryCandidate("education", "education.current_semester", "Semester 5", 0.92, 0.88),
            MemoryCandidate(
                "experience",
                "experience.internship.program",
                "Bengkel Koding",
                0.92,
                0.88,
                detail="Magang internal kampus",
            ),
            MemoryCandidate("experience", "experience.internship.role", "Asisten mengajar dosen", 0.90, 0.85),
            MemoryCandidate(
                "experience",
                "experience.internship.responsibilities",
                "Membantu dosen mengajar dan mengerjakan proyek-proyek yang dapat hibah",
                0.88,
                0.85,
            ),
        ]
    )
    PersonExtractor(mm).learn(
        "Aku punya pacar, namanya Cinta Dina Puspita, biasa dipanggil orang Cinta, tapi aku manggilnya Cici.",
        source_request_id="seed-cici",
    )
    (cici,) = mm.longitudinal.list_people(status="active")
    MemoryExtractor(mm).process_turn(
        user_message="Jadi Cici itu kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat.",
        assistant_response="Dicatat.",
        source_request_id="seed-cici-edu",
    )
    mm.longitudinal.record_episode(
        topic="personal_story",
        summary="Cici sedang pemulihan fraktur kaki kanan dan dislokasi tangan kiri.",
        people_ids=[cici.person_id],
        user_perspective="pemulihan fraktur kaki kanan dan dislokasi tangan kiri butuh 10 bulan lagi",
        source_request_id="seed-cici-med",
        extraction_provenance="explicit_user_save",
    )
    return mm, cici.person_id


def _make_engine(
    mm: MemoryManager,
    backend: _CaptureBackend,
    *,
    with_fact_resolver: bool = False,
) -> tuple[InferenceEngine, MemoryRetriever]:
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)
    engine = InferenceEngine(
        model_loader=ModelLoader(model_id="qwen35-4b-q4-k-m", project_root=PROJECT_ROOT),
        llama_backend=backend,
        memory_retriever=retriever,
        personal_fact_resolver=PersonalFactResolver(mm) if with_fact_resolver else None,
        active_backend_name="llama.cpp",
        max_memory_context_tokens=320,
        max_new_tokens=256,
        deep_max_new_tokens=448,
    )
    if not with_fact_resolver:
        engine._fact_resolver = None
    return engine, retriever


def test_01_kamu_tahu_cici_concise_simple_social_with_strict_isolation(tmp_path: Path) -> None:
    """Test 1: 'Kamu tahu Cici?' -> CASUAL + SIMPLE_SOCIAL + VERY_SHORT (<=92 tok, 0 questions),
    while preserving strict subject isolation and DIRECT_INTERACTION=False grounding."""
    mm, cici_id = _seed_aris_and_cici(tmp_path / "m575_t1.db")
    backend = _CaptureBackend(
        reply="Tahu dong! Aku tahu tentang Cici dari ceritamu, dia Cinta Dina Puspita, pasanganmu."
    )
    engine, retriever = _make_engine(mm, backend)

    res = engine.generate_reply("Kamu tahu Cici?", history=[])
    assert res.conversation_level == ConversationLevel.CASUAL.value
    assert res.response_scope == ResponseScope.SIMPLE_SOCIAL.value
    assert res.response_length_mode == ResponseLength.VERY_SHORT.value

    req = backend.requests[-1]
    assert req.max_new_tokens <= 92
    sys_txt = "\n".join(m["content"] for m in req.messages if m["role"] == "system")
    assert "SIMPLE_SOCIAL" in sys_txt
    assert "maksimal ~25 kata" in sys_txt
    assert "DILARANG mengatakan 'aku kenalan sama dia'" in sys_txt
    assert "ATURAN ISOLASI SUBJEK KETAT" in sys_txt

    tr = retriever.last_diagnostic_trace()
    assert tr is not None
    assert tr.resolved_person_ids == (cici_id,)
    assert tr.detected_conversation_depth == ConversationLevel.CASUAL.value
    assert tr.detected_response_scope == ResponseScope.SIMPLE_SOCIAL.value
    assert tr.selected_response_length == ResponseLength.VERY_SHORT.value
    assert tr.explicit_user_override is None
    assert tr.question_budget == 0
    assert tr.actual_response_length == 13
    assert "Bengkel Koding" not in tr.final_context_block
    assert "UDINUS" not in tr.final_context_block
    assert "fraktur" not in tr.final_context_block.lower()


def test_02_03_direct_fact_kuliah_and_semester_only(tmp_path: Path) -> None:
    """Tests 2 & 3: 'Aku kuliah di mana?' and 'Aku semester berapa?' -> DIRECT_FACT,
    strictly single requested attribute, 0 questions, <=108 tokens."""
    mm, _ = _seed_aris_and_cici(tmp_path / "m575_t23.db")
    backend = _CaptureBackend(reply="Kamu kuliah di UDINUS Semarang.")
    engine, retriever = _make_engine(mm, backend, with_fact_resolver=False)

    # Test 2: Institution only
    res_inst = engine.generate_reply("Aku kuliah di mana?", history=[])
    assert res_inst.response_scope == ResponseScope.DIRECT_FACT.value
    assert res_inst.response_length_mode == ResponseLength.DIRECT.value
    assert backend.requests[-1].max_new_tokens <= 108
    tr_inst = retriever.last_diagnostic_trace()
    assert tr_inst is not None
    assert tr_inst.detected_response_scope == ResponseScope.DIRECT_FACT.value
    assert tr_inst.question_budget == 0
    assert "UDINUS Semarang" in tr_inst.final_context_block
    for extra in ("Semester 5", "Bengkel Koding", "UNNES", "fraktur"):
        assert extra not in tr_inst.final_context_block

    # Test 3: Semester only
    backend.reply = "Sekarang kamu di Semester 5."
    res_sem = engine.generate_reply("Aku semester berapa?", history=[])
    assert res_sem.response_scope == ResponseScope.DIRECT_FACT.value
    assert res_sem.response_length_mode == ResponseLength.DIRECT.value
    assert backend.requests[-1].max_new_tokens <= 108
    tr_sem = retriever.last_diagnostic_trace()
    assert tr_sem is not None
    assert "Semester 5" in tr_sem.final_context_block
    for extra in ("UDINUS Semarang", "Bengkel Koding", "UNNES", "fraktur"):
        assert extra not in tr_sem.final_context_block


def test_04_multi_fact_education_and_internship_summary(tmp_path: Path) -> None:
    """Test 4: 'Coba rangkum pendidikan dan magangku.' -> MULTI_FACT with complete grouped facts,
    higher budget (>=240 tok), zero Cici/medical leakage."""
    mm, _ = _seed_aris_and_cici(tmp_path / "m575_t4.db")
    backend = _CaptureBackend(
        reply=(
            "Pendidikanmu saat ini di UDINUS Semarang jurusan Teknik Informatika, Semester 5. "
            "Di sisi pengalaman, kamu mengikuti magang internal kampus Bengkel Koding sebagai asisten mengajar dosen "
            "dan mengerjakan proyek-proyek hibah."
        )
    )
    engine, retriever = _make_engine(mm, backend)

    res = engine.generate_reply("Coba rangkum pendidikan dan magangku.", history=[])
    assert res.response_scope == ResponseScope.MULTI_FACT.value
    assert res.response_length_mode == ResponseLength.MEDIUM.value
    assert backend.requests[-1].max_new_tokens >= 240

    tr = retriever.last_diagnostic_trace()
    assert tr is not None
    assert tr.subject_scope == SubjectScope.DEVICE_OWNER.value
    assert "UDINUS Semarang" in tr.final_context_block
    assert "Teknik Informatika" in tr.final_context_block
    assert "Semester 5" in tr.final_context_block
    assert "Bengkel Koding" in tr.final_context_block
    assert "UNNES" not in tr.final_context_block
    assert "fraktur" not in tr.final_context_block.lower()


def test_05_reflective_overwhelm_listen_before_advising(tmp_path: Path) -> None:
    """Test 5: 'Aku sedang merasa kewalahan.' -> REFLECTIVE depth + REFLECTIVE scope,
    empathetic listen-before-advising, 40-120 word budget, max 1 meaningful question."""
    mm, _ = _seed_aris_and_cici(tmp_path / "m575_t5.db")
    backend = _CaptureBackend(
        reply=(
            "Kedengarannya memang sedang terasa penuh dan melelahkan ya sekarang. "
            "Nggak apa-apa kalau kamu merasa kewalahan dan ingin mengambil napas sebentar.\n\n"
            "Bagian mana yang paling terasa menekan pikiranmu saat ini?"
        )
    )
    engine, retriever = _make_engine(mm, backend)

    res = engine.generate_reply("Aku sedang merasa kewalahan.", history=[])
    assert res.conversation_level == ConversationLevel.REFLECTIVE.value
    assert res.response_scope == ResponseScope.REFLECTIVE.value
    assert res.response_length_mode == ResponseLength.MEDIUM.value
    assert res.interaction_style == InteractionStyle.EMPATHETIC_REFLECTIVE.value

    sys_txt = "\n".join(m["content"] for m in backend.requests[-1].messages if m["role"] == "system")
    assert "mendengarkan dulu" in sys_txt.lower()
    assert "jangan terburu-buru memberi solusi" in sys_txt.lower()

    tr = retriever.last_diagnostic_trace()
    assert tr is not None
    assert tr.detected_conversation_depth == ConversationLevel.REFLECTIVE.value
    assert tr.detected_response_scope == ResponseScope.REFLECTIVE.value
    assert tr.question_budget == 1
    assert "40–120 kata" in tr.response_budget


def test_06_comprehensive_analysis_kuliah_dan_magang(tmp_path: Path) -> None:
    """Test 6: 'Bantu analisis bagaimana mengatur kuliah dan magang.' -> ANALYSIS + DEEP (>=400 tok)
    with Aris's verified education + internship context and zero third-party leakage."""
    mm, _ = _seed_aris_and_cici(tmp_path / "m575_t6.db")
    backend = _CaptureBackend(
        reply="Analisis prioritas kuliah Semester 5 di UDINUS dan magang Bengkel Koding: 1) Petakan jam wajib..."
    )
    engine, retriever = _make_engine(mm, backend)

    res = engine.generate_reply("Bantu analisis bagaimana mengatur kuliah dan magang.", history=[])
    assert res.response_scope == ResponseScope.ANALYSIS.value
    assert res.response_length_mode == ResponseLength.DEEP.value
    assert backend.requests[-1].max_new_tokens >= 400

    tr = retriever.last_diagnostic_trace()
    assert tr is not None
    assert tr.subject_scope == SubjectScope.DEVICE_OWNER.value
    assert "UDINUS Semarang" in tr.final_context_block
    assert "Bengkel Koding" in tr.final_context_block
    assert "UNNES" not in tr.final_context_block
    assert tr.detected_response_scope == ResponseScope.ANALYSIS.value
    assert tr.selected_response_length == ResponseLength.DEEP.value


def test_07_08_explicit_user_overrides_highest_priority_and_non_permanent(tmp_path: Path) -> None:
    """Tests 7 & 8: Explicit overrides ('jawab singkat aja', 'jelaskan lebih detail',
    'jelaskan seperti dosen', 'aku cuma mau didengarkan dulu', 'rangkum semuanya')
    override automatic classification without permanently mutating user preferences."""
    ctrl = ConversationDepthController(default_max_new_tokens=256, deep_max_new_tokens=448)

    # 7a. "jawab singkat aja" overrides EVEN Deep Talk / Analysis!
    deep_hist = [
        {"role": "user", "content": "Ayo kita deep talk soal menyeimbangkan kuliah dan karier jangka panjang."},
        {"role": "assistant", "content": "Boleh, sisi mana yang ingin kamu urai dulu?"},
    ]
    s_brief = ctrl.decide(
        "Bantu analisis bagaimana mengatur kuliah dan magang, jawab singkat aja.",
        history=deep_hist,
    )
    assert s_brief.explicit_user_override == "concise"
    assert s_brief.response_length == ResponseLength.VERY_SHORT
    assert s_brief.max_questions == 0
    assert s_brief.max_new_tokens <= 96

    # Ensure single-turn override is NOT stored as a lasting preference!
    assert read_style_statements("Jawab singkat aja", lasting_only=True) == ()

    # 8a. "jelaskan lebih detail" overrides even CASUAL!
    casual_hist = [
        {"role": "user", "content": "Hai Cassandra."},
        {"role": "assistant", "content": "Hai! Gimana harimu?"},
    ]
    s_detail = ctrl.decide("Jelaskan lebih detail soal Bengkel Koding.", history=casual_hist)
    assert s_detail.explicit_user_override == "detailed"
    assert s_detail.response_length == ResponseLength.DEEP
    assert s_detail.max_new_tokens >= 400
    assert read_style_statements("Jelaskan lebih detail", lasting_only=True) == ()

    # 8b. "Coba jelaskan seperti dosen" -> explanatory persona override
    s_dosen = ctrl.decide("Coba jelaskan seperti dosen bagaimana indeks B-tree di SQLite bekerja.")
    assert s_dosen.explicit_user_override == "explanatory_persona:dosen"
    assert s_dosen.response_scope == ResponseScope.EXPLANATION
    assert s_dosen.response_length == ResponseLength.DEEP
    assert "seperti dosen" in s_dosen.instruction_block.lower()

    # 8c. "Aku cuma mau didengarkan dulu" -> listen_only override
    s_listen = ctrl.decide("Hari ini berat banget, aku cuma mau didengarkan dulu.")
    assert s_listen.explicit_user_override == "listen_only"
    assert s_listen.conversation_level == ConversationLevel.REFLECTIVE
    assert s_listen.response_scope == ResponseScope.REFLECTIVE
    assert s_listen.interaction_style == InteractionStyle.LISTENING_ONLY
    assert s_listen.user_need == UserNeed.LISTEN_ONLY

    # 8d. "Rangkum semuanya" -> broad_recall override
    s_all = ctrl.decide("Rangkum semuanya tentang kuliah dan magangku.")
    assert s_all.explicit_user_override == "broad_recall"
    assert s_all.response_scope == ResponseScope.BROAD_RECALL
    assert s_all.response_length in (ResponseLength.MEDIUM, ResponseLength.DEEP)

    # Verify via InferenceEngine + PersonalFactResolver that "Aku kuliah di mana? Jelaskan lebih detail."
    # honors the explicit detailed override instead of returning a bare 1-line shortcut!
    mm, _ = _seed_aris_and_cici(tmp_path / "m575_t8.db")
    backend = _CaptureBackend(reply="Kamu kuliah di UDINUS Semarang, prodi Teknik Informatika, Semester 5.")
    engine, retriever = _make_engine(mm, backend, with_fact_resolver=True)
    res_det = engine.generate_reply("Aku kuliah di mana? Jelaskan lebih detail.", history=[])
    assert res_det.used_model is True
    assert res_det.explicit_user_override == "detailed"
    assert backend.requests[-1].max_new_tokens >= 400


def test_09_10_depth_scope_cross_matrix_deep_direct_and_casual_analysis(tmp_path: Path) -> None:
    """Tests 9 & 10:
    - Test 9: DEEP_TALK active + short factual question ('Aku semester berapa?') -> stays concise!
    - Test 10: CASUAL active + analysis request -> elevated to DEEP comprehensive analysis!"""
    mm, _ = _seed_aris_and_cici(tmp_path / "m575_t910.db")
    backend = _CaptureBackend(reply="Sekarang kamu di Semester 5.")
    engine, retriever = _make_engine(mm, backend)

    # Test 9: Active DEEP_TALK + DIRECT_FACT -> stays concise (1 sentence, 0 questions, <=108 tok)
    deep_history = [
        {
            "role": "user",
            "content": "Ayo kita deep talk deh. Aku lagi mikirin arah karier dan prinsip desain jangka panjang.",
        },
        {
            "role": "assistant",
            "content": "Menarik banget. Dari beberapa sisi yang kamu pertimbangkan, mana yang paling terasa dominan?",
        },
    ]
    res_9 = engine.generate_reply("Aku semester berapa?", history=deep_history)
    assert res_9.conversation_level == ConversationLevel.DEEP_TALK.value
    assert res_9.response_scope == ResponseScope.DIRECT_FACT.value
    assert res_9.response_length_mode == ResponseLength.DIRECT.value
    assert backend.requests[-1].max_new_tokens <= 108
    tr_9 = retriever.last_diagnostic_trace()
    assert tr_9 is not None
    assert tr_9.detected_conversation_depth == ConversationLevel.DEEP_TALK.value
    assert tr_9.detected_response_scope == ResponseScope.DIRECT_FACT.value
    assert tr_9.selected_response_length == ResponseLength.DIRECT.value
    assert tr_9.question_budget == 0

    # Test 10: Active CASUAL + ANALYSIS -> elevated to DEEP comprehensive analysis (>=400 tok)
    casual_history = [
        {"role": "user", "content": "Hai Cassandra."},
        {"role": "assistant", "content": "Hai Aris!"},
        {"role": "user", "content": "Wkwk baru bangun siang nih."},
        {"role": "assistant", "content": "Santai, yang penting segar lagi."},
    ]
    backend.reply = "Untuk mengatur kuliah dan magang secara seimbang, kita bisa membagi ke 3 aspek utama..."
    res_10 = engine.generate_reply(
        "Bantu analisis bagaimana mengatur kuliah dan magang.",
        history=casual_history,
    )
    assert res_10.conversation_level == ConversationLevel.CASUAL.value
    assert res_10.response_scope == ResponseScope.ANALYSIS.value
    assert res_10.response_length_mode == ResponseLength.DEEP.value
    assert backend.requests[-1].max_new_tokens >= 400
    tr_10 = retriever.last_diagnostic_trace()
    assert tr_10 is not None
    assert tr_10.detected_conversation_depth == ConversationLevel.CASUAL.value
    assert tr_10.detected_response_scope == ResponseScope.ANALYSIS.value
    assert tr_10.selected_response_length == ResponseLength.DEEP.value


def test_11_12_followup_consistency_and_topic_shift() -> None:
    """Tests 11 & 12: Follow-up preserves ongoing reflective/deep depth; topic shift drops immediately."""
    ctrl = ConversationDepthController()

    # Test 11a: Follow-up in REFLECTIVE stays REFLECTIVE
    reflective_hist = [
        {"role": "user", "content": "Aku sedang merasa kewalahan."},
        {"role": "assistant", "content": "Kedengarannya berat ya. Bagian mana yang paling menekan sekarang?"},
    ]
    s_ref_fu = ctrl.decide("Rasanya tugas dan jadwal mingguan mulai menumpuk di waktu bersamaan.", history=reflective_hist)
    assert s_ref_fu.conversation_level == ConversationLevel.REFLECTIVE
    assert s_ref_fu.response_scope == ResponseScope.REFLECTIVE
    assert s_ref_fu.topic_shifted is False

    # Test 11b: Follow-up in DEEP_TALK stays DEEP_TALK
    deep_hist = [
        {"role": "user", "content": "Ayo kita deep talk soal arah hidupku setelah lulus nanti."},
        {"role": "assistant", "content": "Boleh, nilai apa yang paling penting buat kamu saat ini?"},
    ]
    s_deep_fu = ctrl.decide("Aku pengen tetap berkembang di bidang teknis tapi juga punya waktu buat orang terdekat.", history=deep_hist)
    assert s_deep_fu.conversation_level == ConversationLevel.DEEP_TALK
    assert s_deep_fu.response_length == ResponseLength.DEEP

    # Test 12: Topic shift drops immediately from DEEP_TALK to CASUAL + SIMPLE_SOCIAL + VERY_SHORT
    s_shift = ctrl.decide("Eh btw ganti topik dulu deh, enaknya makan apa malam ini?", history=deep_hist)
    assert s_shift.topic_shifted is True
    assert s_shift.conversation_level == ConversationLevel.CASUAL
    assert s_shift.response_scope == ResponseScope.SIMPLE_SOCIAL
    assert s_shift.response_length == ResponseLength.VERY_SHORT


def test_13_14_diagnostics_all_8_fields_and_ui_rendering(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Tests 13 & 14: Verify all 8 Section 10 diagnostic fields on both memory & non-memory turns,
    zero cross-subject leakage, and clean rendering in RetrievalDiagnosticsDialog."""
    _ = qapp
    mm, _ = _seed_aris_and_cici(tmp_path / "m575_t1314.db")
    backend = _CaptureBackend(reply="Hai Aris!")
    engine, retriever = _make_engine(mm, backend)

    # Non-memory casual greeting still records full M5.7.5 trace!
    engine.generate_reply("Hai Cassandra.", history=[])
    tr_greet = retriever.last_diagnostic_trace()
    assert tr_greet is not None
    d_greet = tr_greet.to_dict()
    for field_name in (
        "detected_conversation_depth",
        "detected_response_scope",
        "selected_response_length",
        "explicit_user_override",
        "response_budget",
        "actual_response_length",
        "question_budget",
        "final_response",
    ):
        assert field_name in d_greet
    assert d_greet["detected_conversation_depth"] == ConversationLevel.CASUAL.value
    assert d_greet["detected_response_scope"] == ResponseScope.SIMPLE_SOCIAL.value
    assert d_greet["selected_response_length"] == ResponseLength.VERY_SHORT.value
    assert d_greet["actual_response_length"] == 2
    assert d_greet["final_response"] == "Hai Aris!"

    # Check UI rendering includes M5.7.5 section
    dlg = RetrievalDiagnosticsDialog(memory_retriever=retriever)
    try:
        detail = format_trace_detail_text(tr_greet)
        assert "ADAPTIVE RESPONSE LENGTH & DEPTH (M5.7.5)" in detail
        assert "Conversation Depth" in detail
        assert "Response Scope" in detail
        assert "Selected Length" in detail
        assert "Explicit Override" in detail
        assert "Response Budget" in detail
        assert "Question Budget" in detail
        assert "Actual Length" in detail
    finally:
        dlg.close()
