"""Tests for Person Fact Attribution & Structured Attribute Persistence.

Covers all 10 mandatory requirements:
1-4. Single-message & two-turn extraction of institution + major onto Cici without leaking to Aris.
5-7. Persistence after restart & answering "Cici kuliah jurusan apa?" from Person Facts alone (without Topic Threads).
8. Multi-person attribution (Aris vs Cici, Budi vs Cici).
9. Updating a major preserves immutable history.
10. Zero duplication when repeated verbatim or paraphrased.
Plus People UI Detail Fakta inspection and Topic Thread separation.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterator

import pytest
from PySide6.QtWidgets import QApplication

from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.memory.person_extractor import PersonExtractor
from core.person_facts import read_facts
from desktop.ui.memory_dialog import MemoryManagementDialog

INTRO_CICI = (
    "Aku punya pacar namanya Cinta Dina Puspita, orang-orang biasa manggil dia Cinta, "
    "tapi aku punya panggilan kesayangan khusus dia yaitu Cici."
)


@pytest.fixture(scope="module")
def qapp() -> Iterator[QApplication]:
    yield QApplication.instance() or QApplication([])


def _make_manager(db_path: Path) -> MemoryManager:
    mm = MemoryManager(db_path)
    owner = mm.profiles.get_owner()
    mm.rename_profile(owner.profile_id, "Aris", actor=owner)
    return mm


def _seed_aris_and_cici(db_path: Path) -> tuple[MemoryManager, str]:
    mm = _make_manager(db_path)
    mm.save_candidates_batch(
        [
            MemoryCandidate("profile", "profile.name", "Aris", 0.94, 0.90),
            MemoryCandidate("profile", "profile.preferred_name", "Aris", 0.96, 0.95),
            MemoryCandidate("education", "education.institution", "UDINUS Semarang", 0.86, 0.76),
            MemoryCandidate("education", "education.major", "Teknik Informatika", 0.86, 0.76),
        ]
    )
    PersonExtractor(mm).learn(INTRO_CICI, source_request_id="req-intro-cici")
    (cici,) = mm.longitudinal.list_people(status="active")
    return mm, cici.person_id


def test_single_message_extracts_both_institution_and_major_onto_cici_not_aris(tmp_path: Path) -> None:
    db_path = tmp_path / "single_msg.db"
    mm, cici_id = _seed_aris_and_cici(db_path)
    extractor = MemoryExtractor(mm)

    msg = "Jadi Cici itu kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat."
    extractor.process_turn(user_message=msg, assistant_response="Wah keren!", source_request_id="req-cici-edu-1")

    cici = mm.longitudinal.get_person(cici_id)
    assert cici is not None
    assert cici.owner_id == mm.active_profile.profile_id

    inst_fact = cici.get_fact("education.institution")
    major_fact = cici.get_fact("education.major")
    assert inst_fact is not None and inst_fact.fact_value == "UNNES"
    assert major_fact is not None and major_fact.fact_value == "Kesehatan Masyarakat"

    for fact in (inst_fact, major_fact):
        assert fact.source.value == "OWNER_STATEMENT"
        assert fact.source_request_id == "req-cici-edu-1"
        assert fact.told_at
        assert fact.confidence >= 0.85
        assert fact.status == "active"

    # Both facts must share Cici's person_id & owner_id in structured_facts
    structured = {f["fact_key"]: f for f in cici.structured_facts}
    assert structured["education.institution"]["person_id"] == cici_id
    assert structured["education.major"]["person_id"] == cici_id
    assert structured["education.institution"]["owner_id"] == mm.active_profile.profile_id
    assert structured["education.major"]["owner_id"] == mm.active_profile.profile_id

    # Aris's own education memories MUST remain untouched (UDINUS Semarang & Teknik Informatika)
    aris_edu = {m.memory_key: m.memory_value for m in mm.list_memories(category="education")}
    assert aris_edu == {
        "education.institution": "UDINUS Semarang",
        "education.major": "Teknik Informatika",
    }


def test_two_turn_pronoun_and_production_sequence_store_both_facts_on_cici(tmp_path: Path) -> None:
    db_path = tmp_path / "two_turn.db"
    mm, cici_id = _seed_aris_and_cici(db_path)
    extractor = MemoryExtractor(mm)

    # Mandatory scenarios 1-4:
    extractor.process_turn(
        user_message="Cici kuliah di UNNES.",
        assistant_response="Oh, di UNNES ya.",
        source_request_id="req-t1",
    )
    extractor.process_turn(
        user_message="Dia mengambil program studi Kesehatan Masyarakat.",
        assistant_response="Keren, Kesehatan Masyarakat.",
        recent_user_messages=["Cici kuliah di UNNES."],
        source_request_id="req-t2",
    )

    cici = mm.longitudinal.get_person(cici_id)
    assert cici is not None
    assert cici.get_fact("education.institution") is not None
    assert cici.get_fact("education.institution").fact_value == "UNNES"
    assert cici.get_fact("education.major") is not None
    assert cici.get_fact("education.major").fact_value == "Kesehatan Masyarakat"

    # Aris must still have only his own education facts
    aris_edu = {m.memory_key: m.memory_value for m in mm.list_memories(category="education")}
    assert aris_edu == {
        "education.institution": "UDINUS Semarang",
        "education.major": "Teknik Informatika",
    }

    # Exact production DB sequence: question turn then bare "dia prodi Kesehatan Masyarakat"
    db_prod_seq = tmp_path / "prod_seq.db"
    mm2, cici_id2 = _seed_aris_and_cici(db_prod_seq)
    ext2 = MemoryExtractor(mm2)
    ext2.process_turn(
        user_message="dia prodi Kesehatan Masyarakat",
        assistant_response="Oke.",
        recent_user_messages=["kamu tau Cici kuliah dimana?"],
        source_request_id="req-prod-seq",
    )
    cici2 = mm2.longitudinal.get_person(cici_id2)
    assert cici2 is not None
    assert cici2.get_fact("education.major") is not None
    assert cici2.get_fact("education.major").fact_value == "Kesehatan Masyarakat"


def test_contrastive_subject_attribution_splits_aris_and_cici_cleanly(tmp_path: Path) -> None:
    db_path = tmp_path / "contrast.db"
    mm = _make_manager(db_path)
    PersonExtractor(mm).learn(INTRO_CICI, source_request_id="req-intro")
    (cici,) = mm.longitudinal.list_people(status="active")

    extractor = MemoryExtractor(mm)
    extractor.process_turn(
        user_message="Aris kuliah di UDINUS, sedangkan Cici kuliah di UNNES.",
        assistant_response="Sip.",
        source_request_id="req-contrast-1",
    )
    extractor.process_turn(
        user_message="Cici mengambil jurusan Kesehatan Masyarakat.",
        assistant_response="Oke.",
        source_request_id="req-contrast-2",
    )

    aris_edu = {m.memory_key: m.memory_value for m in mm.list_memories(category="education")}
    assert aris_edu == {"education.institution": "UDINUS"}

    cici_after = mm.longitudinal.get_person(cici.person_id)
    assert cici_after is not None
    assert cici_after.get_fact("education.institution") is not None
    assert cici_after.get_fact("education.institution").fact_value == "UNNES"
    assert cici_after.get_fact("education.major") is not None
    assert cici_after.get_fact("education.major").fact_value == "Kesehatan Masyarakat"


def test_multi_person_attribution_routes_facts_to_correct_profiles(tmp_path: Path) -> None:
    db_path = tmp_path / "multi_person.db"
    mm, cici_id = _seed_aris_and_cici(db_path)
    pe = PersonExtractor(mm)
    pe.learn("Temanku namanya Budi.", source_request_id="req-budi")
    budi = next(p for p in mm.longitudinal.list_people(status="active") if p.canonical_name == "Budi")

    extractor = MemoryExtractor(mm)
    extractor.process_turn(
        user_message="Budi kuliah di ITB, sedangkan Cici kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat.",
        assistant_response="Oke.",
        source_request_id="req-mp-1",
    )
    extractor.process_turn(
        user_message="Budi ambil prodi Teknik Mesin dan sekarang semester 7.",
        assistant_response="Oke.",
        source_request_id="req-mp-2",
    )

    budi_after = mm.longitudinal.get_person(budi.person_id)
    cici_after = mm.longitudinal.get_person(cici_id)
    assert budi_after is not None and cici_after is not None

    assert budi_after.get_fact("education.institution").fact_value == "ITB"
    assert budi_after.get_fact("education.major").fact_value == "Teknik Mesin"
    assert budi_after.get_fact("education.current_semester").fact_value == "Semester 7"

    assert cici_after.get_fact("education.institution").fact_value == "UNNES"
    assert cici_after.get_fact("education.major").fact_value == "Kesehatan Masyarakat"
    assert cici_after.get_fact("education.current_semester") is None


def test_major_update_preserves_history_and_repeat_creates_no_duplicates(tmp_path: Path) -> None:
    db_path = tmp_path / "history_dedup.db"
    mm, cici_id = _seed_aris_and_cici(db_path)
    extractor = MemoryExtractor(mm)

    msg = "Jadi Cici itu kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat."
    extractor.process_turn(user_message=msg, assistant_response="Oke.", source_request_id="req-1")
    # Repeat exact and paraphrased statements -> ZERO duplicates
    extractor.process_turn(user_message=msg, assistant_response="Oke.", source_request_id="req-2")
    extractor.process_turn(
        user_message="Cici mengambil program studi Kesehatan Masyarakat.",
        assistant_response="Oke.",
        source_request_id="req-3",
    )

    cici = mm.longitudinal.get_person(cici_id)
    assert cici is not None
    assert len(cici.facts) == 2

    # Update major twice -> active fact updates cleanly while full history is preserved
    extractor.process_turn(
        user_message="Cici sekarang pindah prodi ke Ilmu Gizi.",
        assistant_response="Oke.",
        source_request_id="req-4",
    )
    extractor.process_turn(
        user_message="Prodi Cici sekarang Kedokteran.",
        assistant_response="Oke.",
        source_request_id="req-5",
    )

    # Re-open from SQLite (restart check)
    mm_reloaded = MemoryManager(db_path)
    cici_reloaded = mm_reloaded.longitudinal.get_person(cici_id)
    assert cici_reloaded is not None
    assert len(cici_reloaded.facts) == 2
    assert cici_reloaded.get_fact("education.institution").fact_value == "UNNES"

    major = cici_reloaded.get_fact("education.major")
    assert major is not None
    assert major.fact_value == "Kedokteran"
    assert major.status == "active"
    hist_values = [h.get("fact_value") for h in major.history]
    assert hist_values == ["Kesehatan Masyarakat", "Ilmu Gizi"]
    assert all(h.get("status") == "superseded" for h in major.history)


def test_restart_persistence_and_retrieval_without_topic_thread(tmp_path: Path) -> None:
    db_path = tmp_path / "restart_recall.db"
    mm, cici_id = _seed_aris_and_cici(db_path)
    extractor = MemoryExtractor(mm)

    extractor.process_turn(
        user_message="Jadi Cici itu kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat.",
        assistant_response="Sip!",
        source_request_id="req-save",
    )

    # Verify raw SQLite row in memory_people and ensure zero memory_threads exist
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT person_id, profile_id, relevant_context_json FROM memory_people WHERE person_id = ?",
        (cici_id,),
    ).fetchone()
    thread_count = conn.execute("SELECT COUNT(*) FROM memory_threads").fetchone()[0]
    conn.close()
    assert row is not None
    assert thread_count == 0
    stored_facts = json.loads(row["relevant_context_json"])
    assert {f["fact_key"]: f["fact_value"] for f in stored_facts} == {
        "education.institution": "UNNES",
        "education.major": "Kesehatan Masyarakat",
    }

    # Simulated full restart: brand-new MemoryManager & MemoryRetriever, empty history
    mm_fresh = MemoryManager(db_path)
    retriever = MemoryRetriever(mm_fresh, top_k=6, max_context_tokens=220)
    ret_major = retriever.retrieve("Cici kuliah jurusan apa?", history=[])
    assert ret_major.retrieved_threads == ()
    assert len(ret_major.resolved_people) == 1
    assert ret_major.resolved_people[0].person_id == cici_id
    assert "CONFIRMED PERSON:" in ret_major.context_block
    assert "Program Studi (education.major): Kesehatan Masyarakat" in ret_major.context_block

    ret_inst = retriever.retrieve("Cici kuliah di mana?", history=[])
    assert ret_inst.retrieved_threads == ()
    assert len(ret_inst.resolved_people) == 1
    assert ret_inst.resolved_people[0].person_id == cici_id
    assert "Institusi (education.institution): UNNES" in ret_inst.context_block


def test_people_ui_detail_fakta_shows_structured_attributes_and_excludes_topic_threads(
    qapp: QApplication, tmp_path: Path
) -> None:
    db_path = tmp_path / "ui_people.db"
    mm, cici_id = _seed_aris_and_cici(db_path)
    extractor = MemoryExtractor(mm)

    extractor.process_turn(
        user_message="Jadi Cici itu kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat.",
        assistant_response="Sip!",
        source_request_id="req-ui-1",
    )
    # Add an unrelated conversation topic thread linked to Cici; it MUST NOT masquerade as a Person Fact
    mm.longitudinal.upsert_thread(
        topic="personal_story",
        title="Perbandingan kuliah Aris dan Cici",
        last_known_context="Sedang membahas rencana lomba futsal minggu depan",
        people_ids=[cici_id],
    )

    dialog = MemoryManagementDialog(mm)
    try:
        assert dialog._people_table.rowCount() == 1
        dialog._people_table.selectRow(0)
        inspector_text = dialog._people_inspector.toPlainText()
        assert "DETAIL FAKTA (2)" in inspector_text
        assert "Institusi: UNNES" in inspector_text
        assert "Program Studi: Kesehatan Masyarakat" in inspector_text
        assert "lomba futsal" not in inspector_text

        # Now update major and verify history renders in Detail Fakta
        extractor.process_turn(
            user_message="Cici sekarang pindah prodi ke Ilmu Gizi.",
            assistant_response="Oke.",
            source_request_id="req-ui-2",
        )
        dialog.refresh_memories()
        dialog._people_table.selectRow(0)
        updated_text = dialog._people_inspector.toPlainText()
        assert "Program Studi: Ilmu Gizi" in updated_text
        assert "Riwayat sebelumnya: Kesehatan Masyarakat" in updated_text
    finally:
        dialog.close()


def test_additional_personal_fact_phrases_and_combined_clause_splitting() -> None:
    known = ["Cinta Dina Puspita", "Cinta", "Cici"]
    combined = read_facts("Cici kuliah di UNNES ambil prodi Kesehatan Masyarakat.", known_names=known)
    assert [(f.about, f.fact_key, f.fact_value) for f in combined] == [
        ("Cici", "education.institution", "UNNES"),
        ("Cici", "education.major", "Kesehatan Masyarakat"),
    ]
    and_joined = read_facts("Cici kuliah di UNNES dan ambil prodi Kesehatan Masyarakat.", known_names=known)
    assert [(f.about, f.fact_key, f.fact_value) for f in and_joined] == [
        ("Cici", "education.institution", "UNNES"),
        ("Cici", "education.major", "Kesehatan Masyarakat"),
    ]
    own_forms = read_facts("Kampus Cici UNNES, prodi Cici Kesehatan Masyarakat, semesternya 5.", known_names=known)
    assert [(f.about, f.fact_key, f.fact_value) for f in own_forms] == [
        ("Cici", "education.institution", "UNNES"),
        ("Cici", "education.major", "Kesehatan Masyarakat"),
        (None, "education.current_semester", "Semester 5"),
    ]
