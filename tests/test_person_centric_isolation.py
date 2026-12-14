"""M5.7.4 Person-Centric Retrieval, Strict Subject Isolation & Multi-Person Disambiguation tests.

Verifies:
- PERSON_PROFILE_RECALL scope ("Kamu tahu Cici?", "Coba ceritakan tentang Cici.",
  "Apa yang kamu tahu tentang pacarku?", "Ceritakan semua yang kamu ingat tentang Cici.")
- Strict 2-way subject isolation (DEVICE_OWNER <-> THIRD_PARTY_PERSON) across facts, episodes,
  threads, and multi-turn conversation state
- Person Fact Lookup vs Person Profile Recall vs Person Activity Lookup ("Cici magang di mana?")
- Subject comparison ("Apa perbedaan kegiatan akademikku dan Cici?") with distinct subject blocks
- Broad owner recall ("Coba ceritakan semua yang kamu ingat tentang aku.") with zero third-party leak
- Multi-person isolation (Cici + Budi) and similar/ambiguous names (Cinta vs Cintya; Rina vs Rina)
- Full provenance metadata + Section 8 diagnostic trace & PySide6 UI rendering
- Restart consistency with empty chat history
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
from core.inference import InferenceEngine
from core.model_loader import MemorySnapshot, ModelLoader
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


class _RecordingLlamaBackend:
    active_model_id = "qwen35-4b-q4-k-m"
    device = "cuda:0"
    dtype_name = "Q4_K_M"
    runtime_version = "llama.cpp-test"
    model_sha256 = "sha256-test"
    adapter_sha256 = None
    is_loaded = True

    def __init__(self, reply: str = "Tentu, Cici adalah pasanganmu yang kuliah di UNNES jurusan Kesehatan Masyarakat.") -> None:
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
            prompt_tokens=80,
            generated_tokens=16,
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


def _seed_aris_and_cici_with_owner_internship_thread(db_path: Path) -> tuple[MemoryManager, str]:
    """Seed Aris (UDINUS + Bengkel Koding + owner thread) and Cici (UNNES + Kesehatan Masyarakat + Cici episode)."""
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
        source_request_id="seed-cici-intro",
    )
    (cici,) = mm.longitudinal.list_people(status="active")
    MemoryExtractor(mm).process_turn(
        user_message="Jadi Cici itu kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat.",
        assistant_response="Sip!",
        source_request_id="seed-cici-edu",
    )

    # Owner-only thread mentioning UDINUS & magang internal kampus (exact production reproduction!)
    mm.longitudinal.upsert_thread(
        topic="personal_story",
        title="Cerita pribadi penting",
        last_known_context="Aris kuliah di UDINUS Semarang semester 5 dan magang internal kampus Bengkel Koding.",
        people_ids=(),
        already_explained=[
            "pengguna kuliah di UDINUS Semarang, udah semester 5, dan lagi ikut program magang internal kampus Bengkel Koding"
        ],
        source_request_id="seed-owner-thread",
    )

    # Cici-linked story (explicitly linked to cici.person_id)
    th_cici, _ = mm.longitudinal.upsert_thread(
        topic="personal_story",
        title="Cerita bersama Cici",
        last_known_context="Cerita tentang pemulihan Cici.",
        people_ids=[cici.person_id],
        already_explained=[
            "sebenarnya sekarang dia lagi pemulihan karena fraktur di kaki kanannya dan dislokasi di tangan kirinya, kata dokter butuh 10 bulan lagi"
        ],
        source_request_id="seed-cici-ep",
    )
    mm.longitudinal.record_episode(
        topic="personal_story",
        summary="Cici sedang dalam masa pemulihan medis.",
        people_ids=[cici.person_id],
        user_perspective="sebenarnya sekarang dia lagi pemulihan karena fraktur di kaki kanannya dan dislokasi di tangan kirinya",
        linked_thread_id=th_cici.thread_id,
        source_request_id="seed-cici-ep",
        extraction_provenance="explicit_user_save",
    )
    return mm, cici.person_id


def _make_engine(mm: MemoryManager, backend: _RecordingLlamaBackend) -> tuple[InferenceEngine, MemoryRetriever]:
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)
    engine = InferenceEngine(
        model_loader=ModelLoader(model_id="qwen35-4b-q4-k-m", project_root=PROJECT_ROOT),
        llama_backend=backend,
        memory_retriever=retriever,
        active_backend_name="llama.cpp",
        max_memory_context_tokens=320,
    )
    return engine, retriever


def test_01_kamu_tahu_cici_person_profile_recall_strict_isolation(tmp_path: Path) -> None:
    """'Kamu tahu Cici?' -> PERSON_PROFILE_RECALL with strict isolation even after owner internship turns."""
    mm, cici_id = _seed_aris_and_cici_with_owner_internship_thread(tmp_path / "m574_t1.db")
    backend = _RecordingLlamaBackend()
    engine, retriever = _make_engine(mm, backend)

    # Simulate realistic multi-turn session where Aris just talked about his campus internship
    prior_history = [
        {"role": "user", "content": "Coba rangkum semua yang kamu ingat tentang kuliah dan magangku."},
        {
            "role": "assistant",
            "content": "Kamu sedang kuliah Semester 5 Teknik Informatika di UDINUS Semarang dan mengikuti magang internal kampus Bengkel Koding.",
        },
    ]

    engine.generate_reply("Kamu tahu Cici?", history=prior_history)
    tr = retriever.last_diagnostic_trace()
    assert tr is not None
    assert tr.detected_intent == "PERSON_PROFILE_RECALL"
    assert tr.query_scope == QueryScope.PERSON_PROFILE_RECALL.value
    assert tr.subject_scope == SubjectScope.THIRD_PARTY_PERSON.value
    assert tr.resolved_person_ids == (cici_id,)

    # Context MUST carry explicit person_id header + Cici's facts ONLY, ZERO Aris internship/UDINUS
    ctx = tr.final_context_block
    assert f"PERSON: CICI [person_id: {cici_id}]" in ctx
    assert "UNNES" in ctx
    assert "Kesehatan Masyarakat" in ctx
    assert "src=OWNER_STATEMENT" in ctx
    for forbidden in ("Bengkel Koding", "magang internal", "UDINUS", "Semester 5", "Asisten mengajar"):
        assert forbidden.lower() not in ctx.lower(), f"Owner fact leaked into Cici context: {forbidden}"

    # System prompt MUST carry strict cross-subject isolation grounding AND NO stale USER internship state card
    sent_sys = "\n".join(m["content"] for m in backend.requests[-1].messages if m["role"] == "system")
    assert "ATURAN ISOLASI SUBJEK KETAT" in sent_sys
    assert "PERSON_PROFILE_RECALL" in sent_sys
    assert "CURRENT CONVERSATION CONTEXT" not in sent_sys
    assert "Bengkel Koding" not in sent_sys


def test_02_coba_ceritakan_tentang_cici_blocks_owner_thread_bengkel_koding(tmp_path: Path) -> None:
    """'Coba ceritakan tentang Cici.' MUST reject DEVICE_OWNER's 'Cerita pribadi penting' (Bengkel Koding)."""
    mm, cici_id = _seed_aris_and_cici_with_owner_internship_thread(tmp_path / "m574_t2.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    res = retriever.retrieve("Coba ceritakan tentang Cici.", record_access=False)
    tr = res.diagnostic_trace
    assert tr is not None
    assert tr.detected_intent == "PERSON_PROFILE_RECALL"
    assert tr.subject_scope == SubjectScope.THIRD_PARTY_PERSON.value
    assert tr.resolved_person_ids == (cici_id,)

    # Owner's thread containing "magang internal kampus" MUST be rejected with wrong_subject!
    assert any(
        r.candidate.source_type == "thread"
        and r.candidate.subject.startswith("DEVICE_OWNER")
        and r.reason_code == "wrong_subject"
        for r in tr.rejected_facts
    )
    ctx_low = res.context_block.lower()
    assert "unnes" in ctx_low
    assert "kesehatan masyarakat" in ctx_low
    for forbidden in ("bengkel koding", "magang internal", "udinus", "semester 5"):
        assert forbidden not in ctx_low


def test_03_person_activity_lookup_cici_magang_rejects_owner_bengkel_koding(tmp_path: Path) -> None:
    """'Cici magang di mana?' & 'Cici sedang magang di mana?' MUST NOT leak Aris's Bengkel Koding."""
    mm, cici_id = _seed_aris_and_cici_with_owner_internship_thread(tmp_path / "m574_t3.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    for q in ("Cici magang di mana?", "Cici sedang magang di mana?"):
        res = retriever.retrieve(q, record_access=False)
        tr = res.diagnostic_trace
        assert tr is not None
        assert tr.detected_intent == "experience.internship.program"
        assert tr.query_scope == QueryScope.SPECIFIC_ATTRIBUTE.value
        assert tr.subject_scope == SubjectScope.THIRD_PARTY_PERSON.value
        assert tr.resolved_person_ids == (cici_id,)
        assert tr.missing_requested_fact is True
        assert res.memories == ()
        assert "bengkel koding" not in res.context_block.lower()
        assert "CATATAN FAKTA TIDAK TERSEDIA" in res.context_block
        assert any(
            r.candidate.fact_key == "experience.internship.program"
            and r.reason_code == "wrong_subject"
            for r in tr.rejected_owner_facts
        )


def test_04_owner_internship_and_role_still_accurate(tmp_path: Path) -> None:
    """'Aku magang di mana?' -> Bengkel Koding; 'Apa peranku di Bengkel Koding?' -> Asisten mengajar dosen."""
    mm, _ = _seed_aris_and_cici_with_owner_internship_thread(tmp_path / "m574_t4.db")
    backend = _RecordingLlamaBackend(reply="Kamu magang di Bengkel Koding.")
    engine, retriever = _make_engine(mm, backend)

    engine.generate_reply("Aku magang di mana?", history=[])
    tr_prog = retriever.last_diagnostic_trace()
    assert tr_prog is not None
    assert tr_prog.subject_scope == SubjectScope.DEVICE_OWNER.value
    assert "DEVICE_OWNER: ARIS" in tr_prog.final_context_block
    assert "Bengkel Koding" in tr_prog.final_context_block
    assert "UNNES" not in tr_prog.final_context_block

    backend.reply = "Peranmu di Bengkel Koding adalah asisten mengajar dosen."
    engine.generate_reply("Apa peranku di Bengkel Koding?", history=[])
    tr_role = retriever.last_diagnostic_trace()
    assert tr_role is not None
    assert tr_role.subject_scope == SubjectScope.DEVICE_OWNER.value
    assert tr_role.detected_intent == "experience.internship.role"
    assert "Asisten mengajar dosen" in tr_role.final_context_block
    assert "UNNES" not in tr_role.final_context_block


def test_05_comparison_aris_and_cici_both_subjects_strictly_labeled(tmp_path: Path) -> None:
    """'Apa perbedaan kegiatan akademikku dan Cici?' -> BOTH subjects isolated in distinct blocks."""
    mm, cici_id = _seed_aris_and_cici_with_owner_internship_thread(tmp_path / "m574_t5.db")
    backend = _RecordingLlamaBackend(reply="Aris di UDINUS dan Bengkel Koding; Cici di UNNES prodi Kesehatan Masyarakat.")
    engine, retriever = _make_engine(mm, backend)

    engine.generate_reply("Apa perbedaan kegiatan akademikku dan Cici?", history=[])
    tr = retriever.last_diagnostic_trace()
    assert tr is not None
    assert tr.original_query == "Apa perbedaan kegiatan akademikku dan Cici?"
    assert tr.subject_scope == SubjectScope.BOTH.value
    assert tr.resolved_person_ids == (cici_id,)

    ctx = tr.final_context_block
    assert "DEVICE_OWNER: ARIS" in ctx
    assert f"PERSON: CICI [person_id: {cici_id}]" in ctx
    assert "UDINUS Semarang" in ctx
    assert "Bengkel Koding" in ctx
    assert "UNNES" in ctx
    assert "Kesehatan Masyarakat" in ctx
    assert "fraktur" not in ctx.lower()

    sent_sys = "\n".join(m["content"] for m in backend.requests[-1].messages if m["role"] == "system")
    assert "ATURAN GROUNDING PERBANDINGAN SUBJEK" in sent_sys
    assert "ATURAN ISOLASI SUBJEK KETAT" in sent_sys


def test_06_broad_recall_cici_only_vs_aris_only(tmp_path: Path) -> None:
    """'Ceritakan semua tentang Cici' vs 'Coba ceritakan semua yang kamu ingat tentang aku.' stay strictly separate."""
    mm, cici_id = _seed_aris_and_cici_with_owner_internship_thread(tmp_path / "m574_t6.db")
    backend = _RecordingLlamaBackend()
    engine, retriever = _make_engine(mm, backend)

    # 1. Cici-only full recall
    engine.generate_reply("Ceritakan semua yang kamu ingat tentang Cici.", history=[])
    tr_cici = retriever.last_diagnostic_trace()
    assert tr_cici is not None
    assert tr_cici.original_query == "Ceritakan semua yang kamu ingat tentang Cici."
    assert tr_cici.detected_intent == "PERSON_PROFILE_RECALL"
    assert tr_cici.subject_scope == SubjectScope.THIRD_PARTY_PERSON.value
    assert tr_cici.resolved_person_ids == (cici_id,)
    assert "UNNES" in tr_cici.final_context_block
    assert "Kesehatan Masyarakat" in tr_cici.final_context_block
    for forbidden in ("UDINUS", "Bengkel Koding", "Semester 5", "Asisten mengajar"):
        assert forbidden.lower() not in tr_cici.final_context_block.lower()

    # 2. Owner-only full recall (must NOT skip retrieval on short 8-word query!)
    engine.generate_reply("Coba ceritakan semua yang kamu ingat tentang aku.", history=[])
    tr_aris = retriever.last_diagnostic_trace()
    assert tr_aris is not None
    assert tr_aris.original_query == "Coba ceritakan semua yang kamu ingat tentang aku."
    assert tr_aris.query_scope == QueryScope.BROAD_RECALL.value
    assert tr_aris.subject_scope == SubjectScope.DEVICE_OWNER.value
    assert tr_aris.resolved_person_ids == ()
    assert "DEVICE_OWNER: ARIS" in tr_aris.final_context_block
    assert "UDINUS Semarang" in tr_aris.final_context_block
    assert "Bengkel Koding" in tr_aris.final_context_block
    assert "Asisten mengajar dosen" in tr_aris.final_context_block
    for forbidden in ("UNNES", "Kesehatan Masyarakat", "fraktur", "dislokasi"):
        assert forbidden.lower() not in tr_aris.final_context_block.lower()


def test_07_multi_person_and_similar_names_strict_isolation(tmp_path: Path) -> None:
    """Two+ people (Cici + Budi) and similar names (Cinta vs Cintya) never cross-contaminate;
    identical ambiguous names (Rina A vs Rina B) trigger clarification instead of guessing."""
    mm, cici_id = _seed_aris_and_cici_with_owner_internship_thread(tmp_path / "m574_t7.db")

    # Add Budi (friend at ITB, Teknik Elektro) and Cintya (similar name to Cinta, at UGM)
    budi, _ = mm.longitudinal.upsert_person(
        canonical_name="Budi",
        relationship_to_user="friend",
        source_request_id="seed-budi",
    )
    cintya, _ = mm.longitudinal.upsert_person(
        canonical_name="Cintya",
        relationship_to_user="colleague",
        source_request_id="seed-cintya",
    )
    MemoryExtractor(mm).process_turn(
        user_message="Budi kuliah di ITB, dia ambil prodi Teknik Elektro.",
        assistant_response="Dicatat.",
        source_request_id="seed-budi-edu",
    )
    MemoryExtractor(mm).process_turn(
        user_message="Cintya kuliah di UGM, dia ambil prodi Arsitektur.",
        assistant_response="Dicatat.",
        source_request_id="seed-cintya-edu",
    )

    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    # A. Asking about Budi -> ONLY Budi (ITB, Teknik Elektro), ZERO Cici, ZERO Aris
    res_budi = retriever.retrieve("Kamu tahu Budi?", record_access=False)
    assert res_budi.diagnostic_trace is not None
    assert res_budi.diagnostic_trace.resolved_person_ids == (budi.person_id,)
    assert f"PERSON: BUDI [person_id: {budi.person_id}]" in res_budi.context_block
    assert "ITB" in res_budi.context_block
    assert "Teknik Elektro" in res_budi.context_block
    for forbidden in ("UNNES", "Kesehatan Masyarakat", "UDINUS", "Bengkel Koding", "UGM"):
        assert forbidden not in res_budi.context_block

    # B. Multi-person comparison (Cici & Budi) -> distinct person_id blocks, ZERO Aris
    res_cmp = retriever.retrieve("Apa perbedaan kuliah Cici dan Budi?", record_access=False)
    assert res_cmp.diagnostic_trace is not None
    assert set(res_cmp.diagnostic_trace.resolved_person_ids) == {cici_id, budi.person_id}
    assert f"PERSON: CICI [person_id: {cici_id}]" in res_cmp.context_block
    assert f"PERSON: BUDI [person_id: {budi.person_id}]" in res_cmp.context_block
    assert "UNNES" in res_cmp.context_block and "ITB" in res_cmp.context_block
    assert "UDINUS" not in res_cmp.context_block and "Bengkel Koding" not in res_cmp.context_block

    # C. Similar names (Cintya vs Cinta/Cici) -> strictly separated!
    res_cintya = retriever.retrieve("Cintya kuliah di mana?", record_access=False)
    assert res_cintya.diagnostic_trace is not None
    assert res_cintya.diagnostic_trace.resolved_person_ids == (cintya.person_id,)
    assert "UGM" in res_cintya.context_block
    assert "UNNES" not in res_cintya.context_block
    assert "UDINUS" not in res_cintya.context_block

    # D. Identical ambiguous names (Rina A vs Rina B) -> clarifies without guessing
    rina1, _ = mm.longitudinal.upsert_person(
        canonical_name="Rina",
        relationship_to_user="friend",
        disambiguator="teman kampus",
        source_request_id="seed-rina-1",
    )
    mm.longitudinal.upsert_person(
        canonical_name="Rina",
        relationship_to_user="colleague",
        disambiguator="rekan kantor",
        separate_from=(rina1.person_id,),
        source_request_id="seed-rina-2",
    )
    res_rina = retriever.retrieve("Kamu tahu Rina?", record_access=False)
    assert res_rina.ambiguous_entity is True
    assert len(res_rina.ambiguous_candidates) == 2


def test_08_restart_consistency_and_diagnostic_ui_section8_fields(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Restart with empty history preserves strict isolation and UI renders all Section 8 trace fields."""
    _ = qapp
    db_path = tmp_path / "m574_restart_ui.db"
    _, cici_id = _seed_aris_and_cici_with_owner_internship_thread(db_path)

    # Fresh instances simulating full process restart with empty history
    mm2 = MemoryManager(db_path=db_path)
    retriever2 = MemoryRetriever(mm2, top_k=4, max_context_tokens=320)

    r_profile = retriever2.retrieve("Kamu tahu Cici?", request_id="req-m574-1", history=[], record_access=False)
    retriever2.attach_final_response("req-m574-1", "Tentu, Cici adalah pasanganmu yang kuliah di UNNES prodi Kesehatan Masyarakat.")
    tr = r_profile.diagnostic_trace
    assert tr is not None
    assert tr.resolved_person_ids == (cici_id,)
    assert tr.subject_scope == SubjectScope.THIRD_PARTY_PERSON.value
    assert len(tr.selected_person_facts) >= 2
    assert "Bengkel Koding" not in tr.final_context_block

    # Also test rejected_owner_facts on "Cici magang di mana?"
    r_magang = retriever2.retrieve("Cici magang di mana?", request_id="req-m574-2", history=[], record_access=False)
    retriever2.attach_final_response("req-m574-2", "Aku belum punya informasi tentang tempat magang Cici.")
    tr_m = r_magang.diagnostic_trace
    assert tr_m is not None
    assert len(tr_m.rejected_owner_facts) >= 3

    # Verify PySide6 RetrievalDiagnosticsDialog renders all Section 8 fields
    dlg = RetrievalDiagnosticsDialog(memory_retriever=retriever2)
    try:
        assert dlg._trace_table.rowCount() == 2
        detail = format_trace_detail_text(tr_m)
        for required_label in (
            "Resolved Person ID",
            cici_id,
            "Subject Scope",
            "THIRD_PARTY_PERSON",
            "Owner Facts Ditolak",
            "wrong_subject",
            "FINAL CONTEXT YANG DITERIMA QWEN",
            "RESPONS AKHIR",
            "Aku belum punya informasi tentang tempat magang Cici.",
        ):
            assert required_label in detail, f"Missing Section 8 field in UI detail: {required_label}"
    finally:
        dlg.close()
