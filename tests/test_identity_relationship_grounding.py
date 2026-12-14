"""M5.7 Refinement — Conversational Identity Grounding & Social Relationship Language tests.

Verifies all 10 required scenarios (Section 8) plus universal behavior across multiple people:
- Separation of KNOWLEDGE_ABOUT_PERSON, DIRECT_INTERACTION, and IDENTITY_VERIFICATION
- Accurate transition when real direct conversation_sessions history exists vs does not exist
- Directed relationship edges (Subject --REL_OF--> Owner) and CASSANDRA --AI_COMPANION_OF--> Owner
- Zero romantic framing on "Kamu kenal aku?" (standalone & immediately after "Kamu kenal Cici?")
- Honest handling of missing family group ("Kamu tahu keluargaku?") vs populated family group
- Restart consistency with empty chat history and local UI diagnostics rendering
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication

from continual_learning.memory.context_assembler import (
    QueryScope,
    SubjectScope,
    inspect_person_knowledge_state,
)
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.memory.person_extractor import PersonExtractor
from continual_learning.user_profiles import LinkEvidence
from core.identity import ActiveIdentity
from core.identity_signals import IdentityEvidence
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


class _CaptureBackend:
    active_model_id = "qwen35-4b-q4-k-m"
    device = "cuda:0"
    dtype_name = "Q4_K_M"
    runtime_version = "llama.cpp-test"
    model_sha256 = "sha256-test"
    adapter_sha256 = None
    is_loaded = True

    def __init__(self, reply: str = "Tentu, Aris! Aku tahu kamu dari cerita yang pernah kamu bagikan.") -> None:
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
            prompt_tokens=90,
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


def _seed_owner_and_cici(db_path: Path) -> tuple[MemoryManager, str]:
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
        ]
    )
    PersonExtractor(mm).learn(
        "Aku punya pacar, namanya Cinta Dina Puspita, biasa dipanggil orang Cinta, tapi aku manggilnya Cici.",
        source_request_id="seed-cici-intro",
    )
    (cici,) = mm.longitudinal.list_people(status="active")
    MemoryExtractor(mm).process_turn(
        user_message="Jadi Cici itu kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat.",
        assistant_response="Dicatat.",
        source_request_id="seed-cici-edu",
    )
    return mm, cici.person_id


def _make_engine(mm: MemoryManager, backend: _CaptureBackend) -> tuple[InferenceEngine, MemoryRetriever]:
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)
    engine = InferenceEngine(
        model_loader=ModelLoader(model_id="qwen35-4b-q4-k-m", project_root=PROJECT_ROOT),
        llama_backend=backend,
        memory_retriever=retriever,
        active_backend_name="llama.cpp",
        max_memory_context_tokens=320,
    )
    return engine, retriever


def test_01_02_kenal_and_tahu_siapa_cici_owner_story_only(tmp_path: Path) -> None:
    """Tests 1 & 2: 'Kamu kenal Cici?' and 'Kamu tahu siapa Cici?' separate KNOWLEDGE_ABOUT_PERSON
    from DIRECT_INTERACTION=False and emit directed PARTNER_OF relationship."""
    mm, cici_id = _seed_owner_and_cici(tmp_path / "t12.db")
    backend = _CaptureBackend(
        reply="Iya, aku tahu tentang Cici dari cerita kamu. Dia Cinta Dina Puspita, pasanganmu, kuliah di UNNES prodi Kesehatan Masyarakat."
    )
    engine, retriever = _make_engine(mm, backend)

    for q in ("Kamu kenal Cici?", "Kamu tahu siapa Cici?", "Coba ceritakan tentang Cici."):
        engine.generate_reply(q, history=[])
        tr = retriever.last_diagnostic_trace()
        assert tr is not None
        assert tr.detected_intent == "PERSON_PROFILE_RECALL"
        assert tr.subject_scope == SubjectScope.THIRD_PARTY_PERSON.value
        assert tr.resolved_person_ids == (cici_id,)

        ctx = tr.final_context_block
        assert "--PARTNER_OF--> Aris" in ctx
        assert "KNOWLEDGE_ABOUT_PERSON=True" in ctx
        assert "DIRECT_INTERACTION=False" in ctx
        assert "IDENTITY_VERIFICATION=NONE_OWNER_MENTION_ONLY" in ctx
        assert "UNNES" in ctx and "Kesehatan Masyarakat" in ctx

        sent_sys = "\n".join(m["content"] for m in backend.requests[-1].messages if m["role"] == "system")
        assert "DILARANG mengatakan 'aku kenalan sama dia'" in sent_sys
        assert "AI_COMPANION_OF" in sent_sys


def test_03_09_interaction_history_false_vs_true_dynamically(tmp_path: Path) -> None:
    """Tests 3 & 9: 'Kamu pernah ngobrol dengan Cici?' & 'Cici kenal kamu juga?' reflect actual
    SQLite conversation_sessions history — False before any direct chat, True (text-only) after."""
    mm, cici_id = _seed_owner_and_cici(tmp_path / "t39.db")
    backend = _CaptureBackend(reply="Belum, aku belum pernah ngobrol langsung dengan Cici.")
    engine, retriever = _make_engine(mm, backend)

    # A. Before any direct interaction -> DIRECT_INTERACTION=False
    for q in ("Kamu pernah ngobrol dengan Cici?", "Cici kenal kamu juga?"):
        engine.generate_reply(q, history=[])
        tr = retriever.last_diagnostic_trace()
        assert tr is not None
        assert tr.detected_intent == "person.interaction_history"
        assert tr.missing_requested_fact is False
        assert "DIRECT_INTERACTION=False" in tr.final_context_block
        assert "NONE_OWNER_MENTION_ONLY" in tr.final_context_block
        sent_sys = "\n".join(m["content"] for m in backend.requests[-1].messages if m["role"] == "system")
        assert "ATURAN GROUNDING RIWAYAT INTERAKSI LANGSUNG" in sent_sys

    # B. Now simulate a REAL direct text conversation session by Cici (linked via known_person_id)
    cici_profile = mm.profiles.introduce(
        "Cici",
        evidence=IdentityEvidence.SELF_INTRODUCTION,
        confidence=0.85,
    )
    mm.profiles.link_known_person(cici_profile.profile_id, cici_id, LinkEvidence.OWNER)
    sess = mm.profiles.start_session(cici_profile.profile_id)
    mm.profiles.record_turn(sess)
    mm.profiles.end_session(sess, reason="completed")

    cici_rec = mm.longitudinal.get_person(cici_id)
    assert cici_rec is not None
    ks = inspect_person_knowledge_state(mm, cici_rec, owner_name="Aris")
    assert ks.knowledge_about_person is True
    assert ks.direct_interaction is True
    assert ks.direct_interaction_count == 1
    assert ks.identity_verification == "TEXT_SELF_INTRODUCTION_ONLY"  # NEVER biometric!

    engine.generate_reply("Kamu pernah ngobrol dengan Cici?", history=[])
    tr_after = retriever.last_diagnostic_trace()
    assert tr_after is not None
    assert "DIRECT_INTERACTION=True (1 sesi langsung)" in tr_after.final_context_block
    assert "TEXT_SELF_INTRODUCTION_ONLY" in tr_after.final_context_block


def test_05_06_kenal_aku_and_siapa_aku_companion_not_partner(tmp_path: Path) -> None:
    """Tests 5 & 6: 'Kamu kenal aku?' (standalone & after 'Kamu kenal Cici?') retrieves owner facts
    with explicit CASSANDRA --AI_COMPANION_OF--> Aris boundary and NEVER implies romantic relationship."""
    mm, _ = _seed_owner_and_cici(tmp_path / "t56.db")
    backend = _CaptureBackend(reply="Tentu, Aris! Aku tahu kamu dari cerita yang pernah kamu bagikan.")
    engine, retriever = _make_engine(mm, backend)

    # Check ActiveIdentity prompt_block explicitly establishes AI_COMPANION_OF boundary
    ident_block = ActiveIdentity.load(mm, "Kamu kenal aku?").prompt_block
    assert "AI_COMPANION_OF" in ident_block
    assert "BUKAN pasangan romantis" in ident_block

    # Ask "Kamu kenal aku?" right after "Kamu kenal Cici?" (reproduces user screenshot flow!)
    hist = [
        {"role": "user", "content": "Kamu kenal Cici?"},
        {"role": "assistant", "content": "Iya, aku tahu tentang Cici dari cerita kamu, dia pasanganmu."},
    ]
    engine.generate_reply("Kamu kenal aku?", history=hist)
    tr = retriever.last_diagnostic_trace()
    assert tr is not None
    assert tr.detected_intent == "OWNER_IDENTITY_RECALL"
    assert tr.subject_scope == SubjectScope.DEVICE_OWNER.value
    assert "UDINUS Semarang" in tr.final_context_block
    assert "Teknik Informatika" in tr.final_context_block
    assert "Semester 5" in tr.final_context_block
    assert "CASSANDRA --AI_COMPANION_OF--> Aris" in tr.final_context_block
    assert "UNNES" not in tr.final_context_block

    sent_sys = "\n".join(m["content"] for m in backend.requests[-1].messages if m["role"] == "system")
    assert "OWNER_IDENTITY_RECALL" in sent_sys
    assert "DILARANG KERAS menyiratkan hubungan romantis" in sent_sys
    assert "CURRENT CONVERSATION CONTEXT" not in sent_sys

    # Test 6: "Siapa aku?" resolves accurately from owner facts without romantic language
    res_siapa = engine.generate_reply("Siapa aku?", history=[])
    assert "Aris" in res_siapa.response_text
    assert "UDINUS" in res_siapa.response_text
    assert "pasangan" not in res_siapa.response_text.lower()


def test_07_08_directed_relationships_and_universal_other_people(tmp_path: Path) -> None:
    """Tests 7 & 8: 'Apa hubungan Cici denganku?', 'Siapa pasangan Aris?', plus universal support for
    non-partner people (e.g. Budi as sibling, Dewi as friend)."""
    mm, cici_id = _seed_owner_and_cici(tmp_path / "t78.db")
    mm.longitudinal.upsert_person(
        canonical_name="Dewi",
        relationship_to_user="friend",
        source_request_id="seed-dewi",
    )
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    for q in ("Apa hubungan Cici denganku?", "Siapa pasangan Aris?"):
        res = retriever.retrieve(q, record_access=False)
        tr = res.diagnostic_trace
        assert tr is not None
        assert tr.detected_intent == "relationship.partner"
        assert tr.resolved_person_ids == (cici_id,)
        assert "Cinta Dina Puspita (Cici) --PARTNER_OF--> Aris" in res.context_block
        assert any("--PARTNER_OF--> Aris" in d for d in tr.relationship_direction)
        assert any("CASSANDRA --AI_COMPANION_OF--> Aris" in d for d in tr.relationship_direction)

    # Verify non-partner person ("Kamu kenal Dewi?") works identically without any hardcoding!
    res_dewi = retriever.retrieve("Kamu kenal Dewi?", record_access=False)
    assert res_dewi.diagnostic_trace is not None
    assert res_dewi.diagnostic_trace.detected_intent == "PERSON_PROFILE_RECALL"
    assert "Dewi --FRIEND_OF--> Aris" in res_dewi.context_block
    assert "DIRECT_INTERACTION=False" in res_dewi.context_block


def test_10_family_lookup_honest_when_empty_and_accurate_when_present(tmp_path: Path) -> None:
    """Test 10: 'Kamu tahu keluargaku?' honestly reports missing family when none stored (never
    confusing partner Cici as family!), and retrieves ONLY family members once stored."""
    mm, _ = _seed_owner_and_cici(tmp_path / "t10.db")
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=320)

    # A. No family stored yet -> Cici (partner) rejected, honest missing-fact guard active
    res_empty = retriever.retrieve("Kamu tahu keluargaku?", record_access=False)
    tr_empty = res_empty.diagnostic_trace
    assert tr_empty is not None
    assert tr_empty.detected_intent == "relationship.family"
    assert tr_empty.missing_requested_fact is True
    assert tr_empty.resolved_person_ids == ()
    assert "CATATAN FAKTA TIDAK TERSEDIA" in res_empty.context_block
    assert "Cici" not in res_empty.context_block
    assert any(r.reason_code == "wrong_relationship_group" for r in tr_empty.rejected_facts)

    # B. Add sibling Budi -> "Kamu tahu keluargaku?" retrieves ONLY Budi (--SIBLING_OF--> Aris), NOT Cici
    budi, _ = mm.longitudinal.upsert_person(
        canonical_name="Budi",
        relationship_to_user="sibling",
        source_request_id="seed-budi-fam",
    )
    res_fam = retriever.retrieve("Kamu tahu keluargaku?", record_access=False)
    tr_fam = res_fam.diagnostic_trace
    assert tr_fam is not None
    assert tr_fam.missing_requested_fact is False
    assert tr_fam.resolved_person_ids == (budi.person_id,)
    assert "Budi --SIBLING_OF--> Aris" in res_fam.context_block
    assert "Cici" not in res_fam.context_block


def test_restart_and_ui_diagnostics_show_relationship_direction_and_interaction_state(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Restart with empty history preserves knowledge-state & directed relationships in UI Inspector."""
    _ = qapp
    db_path = tmp_path / "t_restart_ui.db"
    _, cici_id = _seed_owner_and_cici(db_path)

    # Fresh instances after restart, empty history
    mm2 = MemoryManager(db_path=db_path)
    retriever2 = MemoryRetriever(mm2, top_k=4, max_context_tokens=320)
    res = retriever2.retrieve("Kamu kenal Cici?", request_id="req-ref-1", history=[], record_access=False)
    retriever2.attach_final_response(
        "req-ref-1",
        "Iya, aku tahu tentang Cici dari cerita kamu. Dia pasanganmu yang kuliah di UNNES prodi Kesehatan Masyarakat.",
    )
    tr = res.diagnostic_trace
    assert tr is not None
    assert tr.resolved_person_ids == (cici_id,)
    assert any("--PARTNER_OF--> Aris" in d for d in tr.relationship_direction)
    assert any("DIRECT_INTERACTION=False" in s for s in tr.interaction_history_summary)

    dlg = RetrievalDiagnosticsDialog(memory_retriever=retriever2)
    try:
        detail = format_trace_detail_text(tr)
        assert "ARAH HUBUNGAN & STATUS INTERAKSI" in detail
        assert "--PARTNER_OF--> Aris" in detail
        assert "CASSANDRA --AI_COMPANION_OF--> Aris" in detail
        assert "DIRECT_INTERACTION=False" in detail
    finally:
        dlg.close()
