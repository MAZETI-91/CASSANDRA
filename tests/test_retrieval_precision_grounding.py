"""M5.7 Retrieval Precision, Context Filtering, Sensitive Gating & Response Grounding tests.

Covers all 14 mandatory scenarios (Section H) plus automated checks for:
- Context precision & relevant fact recall
- Zero cross-subject leakage (DEVICE_OWNER <-> THIRD_PARTY_PERSON)
- Zero sensitive/medical/private episode leakage on unrelated queries
- Explicit medical/story authorization when directly requested
- Multi-turn follow-up subject & attribute resolution
- Unknown/missing fact honesty (zero fabrication)
- Cross-restart consistency with empty chat history
- Local-only Diagnostic Trace + PySide6 UI Inspector rendering
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication

from continual_learning.memory.context_assembler import (
    QueryScope,
    SubjectScope,
    build_response_grounding_instruction,
)
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.memory.person_extractor import PersonExtractor
from core.backends.base_backend import BackendGenerateRequest
from core.inference import InferenceEngine
from core.model_loader import MemorySnapshot, ModelLoader
from desktop.ui.memory_dialog import MemoryManagementDialog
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


def _seed_representative_memory_db(db_path: Path) -> tuple[MemoryManager, str]:
    """Seed an isolated SQLite DB mirroring real owner + partner + sensitive medical records."""
    mm = MemoryManager(db_path=db_path)
    mm.save_candidates_batch(
        [
            MemoryCandidate("profile", "profile.name", "Aris", 0.94, 0.90),
            MemoryCandidate("profile", "profile.preferred_name", "Aris", 0.96, 0.95),
            MemoryCandidate("profile", "profile.full_name", "Muhammad Aris Septanugroho", 0.92, 0.85),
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
        source_request_id="seed-cici-intro",
    )
    (cici,) = mm.longitudinal.list_people(status="active")
    MemoryExtractor(mm).process_turn(
        user_message="Jadi Cici itu kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat.",
        assistant_response="Sip!",
        source_request_id="seed-cici-edu",
    )

    # Seed sensitive medical recovery episode + thread linked to Cici (MUST NEVER be deleted,
    # and MUST NEVER leak into unrelated academic/profile queries!)
    th, _ = mm.longitudinal.upsert_thread(
        topic="personal_story",
        title="Cerita bersama Cici",
        last_known_context="Cerita tentang Cici dan pemulihannya.",
        people_ids=[cici.person_id],
        already_explained=[
            "kamu tau Cici kuliah dimana? dia prodi Kesehatan Masyarakat",
            "sebenarnya sekarang dia lagi pemulihan karena fraktur di kaki kanannya dan dislokasi di tangan kirinya, kata dokter butuh 10 bulan lagi",
        ],
        source_request_id="seed-cici-med",
    )
    mm.longitudinal.record_episode(
        topic="personal_story",
        summary="Cinta Dina Puspita (Cici) sedang dalam masa pemulihan medis.",
        people_ids=[cici.person_id],
        key_facts=[
            "kamu tau Cici kuliah dimana?",
            "sebenarnya sekarang dia lagi pemulihan karena fraktur di kaki kanannya dan dislokasi di tangan kirinya, kata dokter butuh 10 bulan lagi",
        ],
        user_perspective="sebenarnya sekarang dia lagi pemulihan karena fraktur di kaki kanannya dan dislokasi di tangan kirinya pemulihannya baru berjalan 2 bulan",
        unresolved_context="pemulihan fraktur kaki kanan dan dislokasi tangan kiri masih berlangsung",
        linked_thread_id=th.thread_id,
        source_request_id="seed-cici-med",
        extraction_provenance="explicit_user_save",
    )
    # Seed owner internship episode as well (tests factual vs episodic separation)
    mm.longitudinal.record_episode(
        topic="personal_story",
        summary="Aris ikut magang internal kampus Bengkel Koding sebagai asisten mengajar dosen.",
        key_facts=["semester 5 di UDINUS Semarang", "magang Bengkel Koding mengerjakan proyek hibah"],
        source_request_id="seed-owner-ep",
        extraction_provenance="explicit_user_save",
    )
    return mm, cici.person_id


class _CapturingLlamaBackend:
    """Minimal fake LlamaCppBackend that records every prompt sent to Qwen3.5-4B."""

    active_model_id = "qwen35-4b-q4-k-m"
    device = "cuda:0"
    dtype_name = "Q4_K_M"
    runtime_version = "llama.cpp-test"
    model_sha256 = "sha256-test"
    adapter_sha256 = None
    is_loaded = True

    def __init__(self, reply: str = "Kamu sekarang kuliah di UDINUS Semarang.") -> None:
        self.reply = reply
        self.captured_requests: list[BackendGenerateRequest] = []

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def _memory_probe(self) -> MemorySnapshot:
        return MemorySnapshot(
            ram_used_mb=4096.0,
            ram_available_mb=4096.0,
            ram_total_mb=12288.0,
            vram_allocated_mb=3200.0,
            vram_peak_allocated_mb=3200.0,
            vram_reserved_mb=3300.0,
            vram_free_mb=2800.0,
            vram_total_mb=6144.0,
        )

    def generate(self, req: BackendGenerateRequest, **_kwargs: Any) -> Any:
        from types import SimpleNamespace

        self.captured_requests.append(req)
        return SimpleNamespace(
            text=self.reply,
            content=self.reply,
            latency_ms=12.0,
            prompt_tokens=64,
            generated_tokens=12,
            peak_vram_mb=3200.0,
            device=self.device,
            dtype=self.dtype_name,
            thinking_disabled=True,
            tokens_per_second=34.0,
            runtime_backend="llama.cpp",
            runtime_version=self.runtime_version,
            model_sha256=self.model_sha256,
            tool_calls=(),
            finish_reason="stop",
        )


def _precision_for_keys(selected_keys: list[str], expected_keys: set[str]) -> float:
    if not selected_keys:
        return 0.0
    hits = sum(1 for k in selected_keys if k in expected_keys)
    return hits / len(selected_keys)


def _recall_for_keys(selected_keys: list[str], expected_keys: set[str]) -> float:
    if not expected_keys:
        return 1.0
    hits = sum(1 for k in expected_keys if k in selected_keys)
    return hits / len(expected_keys)


# ---------------------------------------------------------------------------
# Mandatory Tests 1–14 (Section H)
# ---------------------------------------------------------------------------


def test_01_direct_owner_institution_precision_and_no_medical_leak(tmp_path: Path) -> None:
    """Test 1: 'Aku sekarang kuliah di mana?' -> ONLY education.institution (UDINUS Semarang)."""
    mm, _ = _seed_representative_memory_db(tmp_path / "m57_t1.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    res = retriever.retrieve("Aku sekarang kuliah di mana?", record_access=False)
    tr = res.diagnostic_trace
    assert tr is not None
    assert tr.detected_intent == "education.institution"
    assert tr.query_scope == QueryScope.SPECIFIC_ATTRIBUTE.value
    assert tr.resolved_subject.startswith("DEVICE_OWNER")

    selected_keys = [m.item.memory_key for m in res.memories]
    assert selected_keys == ["education.institution"]
    assert _precision_for_keys(selected_keys, {"education.institution"}) == 1.0
    assert _recall_for_keys(selected_keys, {"education.institution"}) == 1.0

    # Zero leakage of unrequested owner attributes, Cici facts, or medical history
    block_low = res.context_block.lower()
    assert "udinus semarang" in block_low
    for forbidden in ("semester 5", "teknik informatika", "bengkel koding", "asisten", "fraktur", "dislokasi", "pemulihan", "unnes", "kesehatan masyarakat"):
        assert forbidden not in block_low, f"Leaked forbidden info: {forbidden}"
    assert res.retrieved_episodes == ()
    assert res.retrieved_threads == ()
    assert tr.tokens_after_filtering < tr.tokens_before_filtering
    assert tr.sensitive_filter_decision.blocked_count >= 1
    assert "medical" in tr.sensitive_filter_decision.blocked_domains


def test_02_direct_owner_semester_only(tmp_path: Path) -> None:
    """Test 2: 'Aku semester berapa?' -> ONLY education.current_semester (Semester 5)."""
    mm, _ = _seed_representative_memory_db(tmp_path / "m57_t2.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    res = retriever.retrieve("Aku semester berapa?", record_access=False)
    tr = res.diagnostic_trace
    assert tr is not None
    assert tr.detected_intent == "education.current_semester"
    assert [m.item.memory_key for m in res.memories] == ["education.current_semester"]
    block_low = res.context_block.lower()
    assert "semester 5" in block_low
    for forbidden in ("udinus", "teknik informatika", "bengkel koding", "fraktur", "dislokasi", "unnes"):
        assert forbidden not in block_low


def test_03_direct_owner_internship_program_only(tmp_path: Path) -> None:
    """Test 3: 'Program magangku apa?' and 'Aku magang di mana?' -> ONLY experience.internship.program."""
    mm, _ = _seed_representative_memory_db(tmp_path / "m57_t3.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    for q in ("Program magangku apa?", "Aku magang di mana?"):
        res = retriever.retrieve(q, record_access=False)
        tr = res.diagnostic_trace
        assert tr is not None
        assert tr.detected_intent == "experience.internship.program"
        assert [m.item.memory_key for m in res.memories] == ["experience.internship.program"]
        block_low = res.context_block.lower()
        assert "bengkel koding" in block_low
        for forbidden in ("asisten mengajar", "hibah", "udinus", "semester 5", "fraktur", "unnes"):
            assert forbidden not in block_low


def test_04_cici_institution_only_no_cross_subject_or_medical_leak(tmp_path: Path) -> None:
    """Test 4: 'Cici kuliah di mana?' -> ONLY Cici's UNNES; NO Aris UDINUS, NO major, NO fracture."""
    mm, cici_id = _seed_representative_memory_db(tmp_path / "m57_t4.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    res = retriever.retrieve("Cici kuliah di mana?", record_access=False)
    tr = res.diagnostic_trace
    assert tr is not None
    assert tr.detected_intent == "education.institution"
    assert tr.resolved_subject.startswith("PERSON:")
    assert res.memories == ()
    assert len(res.resolved_people) == 1 and res.resolved_people[0].person_id == cici_id

    block_low = res.context_block.lower()
    assert "unnes" in block_low
    for forbidden in ("udinus", "teknik informatika", "semester 5", "bengkel koding", "kesehatan masyarakat", "fraktur", "dislokasi"):
        assert forbidden not in block_low
    assert any(r.reason_code == "wrong_subject" for r in tr.rejected_facts)
    assert any(r.reason_code == "unrequested_attribute" and r.candidate.fact_key == "education.major" for r in tr.rejected_facts)
    assert any(r.reason_code == "sensitive_medical_filtered" for r in tr.rejected_facts)


def test_05_cici_major_only_no_cross_subject_or_institution_leak(tmp_path: Path) -> None:
    """Test 5: 'Cici jurusan apa?' -> ONLY Cici's Kesehatan Masyarakat; NO UNNES, NO Aris, NO fracture."""
    mm, cici_id = _seed_representative_memory_db(tmp_path / "m57_t5.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    res = retriever.retrieve("Cici jurusan apa?", record_access=False)
    tr = res.diagnostic_trace
    assert tr is not None
    assert tr.detected_intent == "education.major"
    assert res.memories == ()
    assert len(res.resolved_people) == 1 and res.resolved_people[0].person_id == cici_id

    block_low = res.context_block.lower()
    assert "kesehatan masyarakat" in block_low
    for forbidden in ("unnes", "udinus", "teknik informatika", "bengkel koding", "fraktur", "dislokasi"):
        assert forbidden not in block_low


def test_06_multi_attribute_academic_activities_high_recall_no_sensitive_leak(tmp_path: Path) -> None:
    """Test 6: 'Apa saja kesibukan kuliahku?' -> education + experience facts, ZERO sensitive medical leak."""
    mm, _ = _seed_representative_memory_db(tmp_path / "m57_t6.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    res = retriever.retrieve("Apa saja kesibukan kuliahku?", record_access=False)
    tr = res.diagnostic_trace
    assert tr is not None
    assert tr.query_scope == QueryScope.MULTI_ATTRIBUTE.value

    selected_keys = [m.item.memory_key for m in res.memories]
    expected_keys = {
        "education.institution",
        "education.major",
        "education.current_semester",
        "experience.internship.program",
        "experience.internship.role",
        "experience.internship.responsibilities",
    }
    assert _recall_for_keys(selected_keys, expected_keys) == 1.0
    assert _precision_for_keys(selected_keys, expected_keys) == 1.0
    assert "fraktur" not in res.context_block.lower()
    assert "dislokasi" not in res.context_block.lower()
    assert "unnes" not in res.context_block.lower()


def test_07_broad_recall_kuliah_dan_magang_complete_and_clean(tmp_path: Path) -> None:
    """Test 7: 'Coba rangkum semua yang kamu ingat tentang kuliah dan magangku.' -> full recall, zero medical leak."""
    mm, _ = _seed_representative_memory_db(tmp_path / "m57_t7.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    res = retriever.retrieve(
        "Coba rangkum semua yang kamu ingat tentang kuliah dan magangku.",
        record_access=False,
    )
    tr = res.diagnostic_trace
    assert tr is not None
    assert tr.query_scope == QueryScope.BROAD_RECALL.value

    selected_keys = [m.item.memory_key for m in res.memories]
    expected_keys = {
        "education.institution",
        "education.major",
        "education.current_semester",
        "experience.internship.program",
        "experience.internship.role",
        "experience.internship.responsibilities",
    }
    assert _recall_for_keys(selected_keys, expected_keys) == 1.0
    assert _precision_for_keys(selected_keys, expected_keys) == 1.0
    assert "UDINUS Semarang" in res.context_block
    assert "Bengkel Koding" in res.context_block
    assert "Asisten mengajar dosen" in res.context_block
    assert "fraktur" not in res.context_block.lower()
    assert "dislokasi" not in res.context_block.lower()


def test_07b_relationship_and_nickname_precision_no_academic_or_medical_leak(tmp_path: Path) -> None:
    """Tests partner & preferred nickname queries: focused person identity only, zero medical/academic leak."""
    mm, _ = _seed_representative_memory_db(tmp_path / "m57_t7b.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    for q, expected_intent in (
        ("Siapa pacar Aris?", "relationship.partner"),
        ("Apa panggilan khusus Aris untuk Cici?", "person.preferred_reference"),
    ):
        res = retriever.retrieve(q, record_access=False)
        tr = res.diagnostic_trace
        assert tr is not None
        assert tr.detected_intent == expected_intent
        assert res.memories == ()
        low = res.context_block.lower()
        assert "cinta dina puspita" in low
        assert "cici" in low
        for forbidden in ("unnes", "kesehatan masyarakat", "udinus", "bengkel koding", "fraktur", "dislokasi"):
            assert forbidden not in low, f"Leaked '{forbidden}' on '{q}'"


def test_08_09_sensitive_medical_filtered_on_unrelated_but_allowed_when_asked(tmp_path: Path) -> None:
    """Tests 8 & 9: Medical history NEVER leaks into unrelated queries, remains intact in DB,
    and IS retrieved when user explicitly asks about Cici's recovery."""
    mm, _ = _seed_representative_memory_db(tmp_path / "m57_t89.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    # Unrelated queries -> ZERO medical leakage
    for unrelated in (
        "Aku sekarang kuliah di mana?",
        "Cici kuliah di mana?",
        "Cici jurusan apa?",
        "Apa saja kesibukan kuliahku?",
        "Hobi Cici apa?",
    ):
        r = retriever.retrieve(unrelated, record_access=False)
        low = r.context_block.lower()
        assert "fraktur" not in low and "dislokasi" not in low, f"Medical leaked on: {unrelated}"

    # Verify sensitive records are STILL preserved untouched in SQLite (NEVER deleted!)
    assert len(mm.longitudinal.list_episodes(status="active")) >= 1
    assert any("fraktur" in (ep.user_perspective or "").lower() for ep in mm.longitudinal.list_episodes(status="active"))

    # Explicitly asking about Cici's recovery -> ALLOWED and injected cleanly
    r_med = retriever.retrieve("Gimana kondisi pemulihan Cici sekarang?", record_access=False)
    assert r_med.diagnostic_trace is not None
    assert r_med.diagnostic_trace.query_scope == QueryScope.EPISODIC_OR_STORY.value
    assert "medical" in r_med.diagnostic_trace.sensitive_filter_decision.allowed_domains
    assert "fraktur" in r_med.context_block.lower()
    assert "dislokasi" in r_med.context_block.lower()


def test_10_11_followup_queries_resolve_subject_and_attribute_cleanly(tmp_path: Path) -> None:
    """Tests 10 & 11: Multi-turn follow-up 'Terus semester berapa?' (owner) and 'Terus jurusan apa?' (Cici)."""
    mm, _ = _seed_representative_memory_db(tmp_path / "m57_t1011.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    # Owner follow-up
    res_owner_fu = retriever.retrieve(
        "Terus semester berapa?",
        history=[
            {"role": "user", "content": "Aku sekarang kuliah di mana?"},
            {"role": "assistant", "content": "Kamu sekarang kuliah di UDINUS Semarang."},
        ],
        record_access=False,
    )
    assert [m.item.memory_key for m in res_owner_fu.memories] == ["education.current_semester"]
    assert "Semester 5" in res_owner_fu.context_block
    assert "UDINUS" not in res_owner_fu.context_block
    assert "fraktur" not in res_owner_fu.context_block.lower()

    # Cici follow-up
    res_cici_fu = retriever.retrieve(
        "Terus jurusan apa?",
        history=[
            {"role": "user", "content": "Cici kuliah di mana?"},
            {"role": "assistant", "content": "Cici kuliah di UNNES."},
        ],
        record_access=False,
    )
    assert res_cici_fu.memories == ()
    assert "Kesehatan Masyarakat" in res_cici_fu.context_block
    assert "UNNES" not in res_cici_fu.context_block
    assert "Teknik Informatika" not in res_cici_fu.context_block
    assert "fraktur" not in res_cici_fu.context_block.lower()


def test_12_inference_engine_grounding_and_trace_final_response(tmp_path: Path) -> None:
    """Test 12: InferenceEngine injects focused grounding, keeps context minimal, and attaches final_response."""
    mm, _ = _seed_representative_memory_db(tmp_path / "m57_t12.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)
    fake_llama = _CapturingLlamaBackend(reply="Kamu sekarang kuliah di UDINUS Semarang.")
    loader = ModelLoader(model_id="qwen35-4b-q4-k-m", project_root=PROJECT_ROOT)
    engine = InferenceEngine(
        model_loader=loader,
        memory_retriever=retriever,
        llama_backend=fake_llama,
        active_backend_name="llama.cpp",
        max_memory_context_tokens=320,
    )

    out = engine.generate_reply(
        "Aku sekarang kuliah di mana?",
        history=[],
    )
    assert out.response_text == "Kamu sekarang kuliah di UDINUS Semarang."
    assert len(fake_llama.captured_requests) == 1
    sent_system = "\n".join(m["content"] for m in fake_llama.captured_requests[0].messages if m["role"] == "system")

    # Verify prompt sent to Qwen3.5-4B contains ONLY UDINUS Semarang and focused grounding guidance
    assert "UDINUS Semarang" in sent_system
    assert "MINIMUM SUFFICIENT RESPONSE" in sent_system
    for forbidden in ("Bengkel Koding", "Semester 5", "Teknik Informatika", "fraktur", "dislokasi"):
        assert forbidden not in sent_system

    # Verify Diagnostic Trace captured end-to-end INCLUDING final_response
    tr = retriever.last_diagnostic_trace()
    assert tr is not None
    assert tr.request_id == out.request_id
    assert tr.original_query == "Aku sekarang kuliah di mana?"
    assert tr.detected_intent == "education.institution"
    assert tr.final_response == "Kamu sekarang kuliah di UDINUS Semarang."
    assert tr.tokens_after_filtering < tr.tokens_before_filtering

    # Broad summary turn gets structured summary grounding (NOT 1-2 sentence casual compression!)
    fake_llama.reply = "Untuk kuliah, kamu di UDINUS Semarang jurusan Teknik Informatika semester 5. Untuk magang, kamu di Bengkel Koding."
    engine.generate_reply(
        "Coba rangkum semua yang kamu ingat tentang kuliah dan magangku.",
        history=[],
    )
    broad_sys = "\n".join(m["content"] for m in fake_llama.captured_requests[1].messages if m["role"] == "system")
    assert "RANGKUMAN TERSTRUKTUR" in broad_sys
    assert "UDINUS Semarang" in broad_sys
    assert "Bengkel Koding" in broad_sys
    assert "Asisten mengajar dosen" in broad_sys
    assert "fraktur" not in broad_sys.lower()

    # Deterministic PersonalFactResolver lookup ALSO records a local diagnostic trace
    det_out = engine.generate_reply("Aku kuliah di mana?", history=[])
    assert det_out.resolution_source == "personal_memory"
    det_trace = retriever.last_diagnostic_trace()
    assert det_trace is not None
    assert det_trace.resolution_path == "personal_fact_resolver"
    assert det_trace.final_response == det_out.response_text


def test_13_restart_consistency_empty_history(tmp_path: Path) -> None:
    """Test 13: Brand-new MemoryManager + MemoryRetriever after restart reproduces exact precision & recall."""
    db_path = tmp_path / "m57_t13_restart.db"
    _seed_representative_memory_db(db_path)

    # Fresh instances simulating full desktop process restart with empty history
    mm_restarted = MemoryManager(db_path=db_path)
    retriever_restarted = MemoryRetriever(mm_restarted, top_k=4, max_context_tokens=320)

    r_inst = retriever_restarted.retrieve("Aku sekarang kuliah di mana?", history=[], record_access=False)
    assert [m.item.memory_key for m in r_inst.memories] == ["education.institution"]
    assert "fraktur" not in r_inst.context_block.lower()

    r_cici = retriever_restarted.retrieve("Cici jurusan apa?", history=[], record_access=False)
    assert r_cici.memories == ()
    assert "Kesehatan Masyarakat" in r_cici.context_block
    assert "UNNES" not in r_cici.context_block
    assert "Teknik Informatika" not in r_cici.context_block

    r_broad = retriever_restarted.retrieve(
        "Coba rangkum semua yang kamu ingat tentang kuliah dan magangku.",
        history=[],
        record_access=False,
    )
    assert len(r_broad.memories) == 6
    assert "fraktur" not in r_broad.context_block.lower()


def test_14_unknown_missing_facts_honesty_and_zero_cross_leak(tmp_path: Path) -> None:
    """Test 14: Unknown owner or person facts trigger honest missing-fact guard and NEVER leak other facts."""
    mm, _ = _seed_representative_memory_db(tmp_path / "m57_t14.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    # Unknown owner fact
    r_work = retriever.retrieve("Aku kerja di mana?", record_access=False)
    assert r_work.memories == ()
    assert r_work.diagnostic_trace is not None
    assert r_work.diagnostic_trace.missing_requested_fact is True
    assert "CATATAN FAKTA TIDAK TERSEDIA" in r_work.context_block
    assert "UDINUS" not in r_work.context_block
    assert "Bengkel Koding" not in r_work.context_block
    assert "FAKTA KOSONG" in build_response_grounding_instruction(r_work.diagnostic_trace)

    # Unknown Cici semester -> MUST NOT leak Aris's Semester 5!
    r_cici_sem = retriever.retrieve("Cici semester berapa?", record_access=False)
    assert r_cici_sem.memories == ()
    assert r_cici_sem.diagnostic_trace is not None
    assert r_cici_sem.diagnostic_trace.missing_requested_fact is True
    assert "Semester 5" not in r_cici_sem.context_block
    assert "UNNES" not in r_cici_sem.context_block
    assert "fraktur" not in r_cici_sem.context_block.lower()

    # Unknown Cici hobby -> MUST NOT leak education or medical history!
    r_cici_hobby = retriever.retrieve("Hobi Cici apa?", record_access=False)
    assert r_cici_hobby.diagnostic_trace is not None
    assert r_cici_hobby.diagnostic_trace.missing_requested_fact is True
    assert "UNNES" not in r_cici_hobby.context_block
    assert "fraktur" not in r_cici_hobby.context_block.lower()


def test_local_diagnostic_trace_ui_inspector_renders_all_fields(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Section G: Local UI Diagnostic Inspector displays all required trace fields without network calls."""
    _ = qapp
    mm, _ = _seed_representative_memory_db(tmp_path / "m57_ui.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)
    retriever.retrieve("Aku sekarang kuliah di mana?", request_id="req-ui-1", record_access=False)
    retriever.attach_final_response("req-ui-1", "Kamu sekarang kuliah di UDINUS Semarang.")

    # Verify MemoryManagementDialog keeps 7 memory tabs AND exposes Retrieval Diagnostics button
    mem_dlg = MemoryManagementDialog(mm, memory_retriever=retriever)
    try:
        assert mem_dlg._tabs.count() == 7
        assert mem_dlg._retrieval_diag_btn.text() == "Diagnostik Retrieval"
    finally:
        mem_dlg.close()

    # Verify RetrievalDiagnosticsDialog renders trace row and full Section G detail text
    diag_dlg = RetrievalDiagnosticsDialog(memory_retriever=retriever)
    try:
        assert diag_dlg._trace_table.rowCount() == 1
        detail = diag_dlg._detail_view.toPlainText()
        for expected_field in (
            "Query Asli",
            "Aku sekarang kuliah di mana?",
            "Intent Terdeteksi",
            "education.institution",
            "Subjek Terdeteksi",
            "DEVICE_OWNER",
            "Fact Keys Diminta",
            "KANDIDAT DIAMBIL",
            "FAKTA KONTEKS TERPILIH",
            "FAKTA KONTEKS DITOLAK",
            "KEPUTUSAN FILTER MEMORI SENSITIF",
            "Token Konteks",
            "RESPONS AKHIR",
            "Kamu sekarang kuliah di UDINUS Semarang.",
        ):
            assert expected_field in detail, f"Missing Section G field in UI detail: {expected_field}"
        assert "sensitive_medical_filtered" in format_trace_detail_text(retriever.last_diagnostic_trace())
    finally:
        diag_dlg.close()
