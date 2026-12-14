"""Tests for Automatic Person Registration, Owner Relationship Verification,
Social Intelligence Matching, and Memory UI Orang Tab.

Covers all requirements and mandatory scenarios:
- Natural Indonesian person, alias, and relationship extraction (including
  "Cinta adalah pacarku.", "Aku memanggilnya Cici.", "Aku biasa memanggilnya Cici.",
  "Cici adalah teman kuliahku.", "Namanya Budi, dia kakakku.", lowercase & multi-word).
- Explicit story save prior-turn person recovery.
- Owner relationship verification (OWNER_CONFIRMED / OWNER_CORRECTED / OUTDATED / DISPUTED).
- Safety & ambiguity guards (casual mentions, questions, negations, hypotheticals, pronouns).
- Multiple people with similar or identical names (disambiguation without leaking full names).
- Relationship transitions and conflicting visitor claims.
- Mandatory 10-step desktop + restart flow (Aris registers Cinta/Cici -> restart -> Cici
  introduces herself -> matched without duplicate -> Aris asks "Tadi kamu ngobrol sama siapa?").
- Memory Management UI Tab 2 ("Orang") verification status & provenance display.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest
from PySide6.QtWidgets import QApplication

from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.person_registry import PersonRegistry
from continual_learning.social_memory import RelationshipStatus, SocialMemory
from desktop.ui.memory_dialog import MemoryManagementDialog
from tests.test_speaker_sessions import Desk


@pytest.fixture(scope="module")
def qapp() -> Iterator[QApplication]:
    yield QApplication.instance() or QApplication([])


def _owner_manager(tmp_path: Path, name: str = "people.db") -> MemoryManager:
    mm = MemoryManager(tmp_path / name)
    owner = mm.profiles.get_owner()
    mm.rename_profile(owner.profile_id, "Aris", actor=owner)
    return mm


# ----------------------------------------------------------------------
# 1. Natural Indonesian Automatic Person & Alias Registration
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("utterance", "expected_name", "expected_rel"),
    [
        ("Cinta adalah pacarku.", "Cinta", "partner"),
        ("cinta adalah pacarku", "Cinta", "partner"),
        ("Cinta itu adalah pacarku.", "Cinta", "partner"),
        ("Cinta merupakan pacarku.", "Cinta", "partner"),
        ("Cinta Dina Puspita adalah pacarku.", "Cinta Dina Puspita", "partner"),
        ("Cici adalah teman kuliahku.", "Cici", "classmate"),
        ("Namanya Budi, dia kakakku.", "Budi", "sibling"),
        ("namanya budi, dia kakakku", "Budi", "sibling"),
        ("Dia kakakku, namanya Budi.", "Budi", "sibling"),
        ("Namanya Cinta Dina Puspita, dia pacarku.", "Cinta Dina Puspita", "partner"),
        ("Aku pacaran sama Cinta.", "Cinta", "partner"),
        ("Pak Hadi adalah dosenku.", "Pak Hadi", "lecturer"),
        ("Tante Ani adalah keluargaku.", "Tante Ani", "family"),
        ("Mas Dimas mentorku.", "Mas Dimas", "mentor"),
        ("Budi adalah kakakku.", "Budi", "sibling"),
        ("Siti adalah ibuku.", "Siti", "mother"),
        ("Hendra adalah ayahku.", "Hendra", "father"),
    ],
)
def test_automatic_person_registration_natural_indonesian_phrases(
    tmp_path: Path, utterance: str, expected_name: str, expected_rel: str
) -> None:
    mm = _owner_manager(tmp_path)
    ext = MemoryExtractor(mm)

    batch = ext.process_turn(
        user_message=utterance,
        assistant_response="Oke, terima kasih sudah berbagi.",
        source_request_id="req-1",
    )
    assert batch.people_saved >= 1

    people = mm.longitudinal.list_people(status="active")
    assert len(people) == 1
    p = people[0]
    assert p.canonical_name == expected_name
    assert p.relationship_to_user == expected_rel
    assert p.relationship_status == "active"

    # Relationship must be persisted as OWNER_CONFIRMED from source='owner'
    records = SocialMemory(mm).history(contact_id=p.person_id)
    assert len(records) == 1
    assert records[0].relationship == expected_rel
    assert records[0].status is RelationshipStatus.OWNER_CONFIRMED
    assert records[0].source == "owner"
    assert records[0].verified_at is not None


@pytest.mark.parametrize(
    "alias_utterance",
    [
        "Aku memanggilnya Cici.",
        "Aku biasa memanggilnya Cici.",
        "aku memanggilnya cici",
        "aku biasa memanggilnya cici",
        "Aku biasa manggil dia Cici.",
        "Aku memanggil dia Cici.",
        "Biasa aku memanggilnya Cici.",
        "Panggilannya Cici.",
        "Cinta biasa aku memanggilnya Cici.",
    ],
)
def test_alias_registration_attaches_to_existing_person_without_duplicate(
    tmp_path: Path, alias_utterance: str
) -> None:
    mm = _owner_manager(tmp_path)
    ext = MemoryExtractor(mm)

    ext.process_turn(
        user_message="Cinta adalah pacarku.",
        assistant_response="Oke.",
        source_request_id="req-1",
    )
    ext.process_turn(
        user_message=alias_utterance,
        assistant_response="Baik, aku ingat panggilannya Cici.",
        source_request_id="req-2",
        recent_user_messages=["Cinta adalah pacarku."],
    )

    people = mm.longitudinal.list_people(status="active")
    assert len(people) == 1
    cinta = people[0]
    assert cinta.canonical_name == "Cinta"
    assert cinta.preferred_reference == "Cici"
    assert "Cici" in cinta.aliases
    assert cinta.relationship_to_user == "partner"


def test_explicit_story_save_recovers_and_registers_person_from_prior_turns(tmp_path: Path) -> None:
    """When owner tells a story in prior turns and then says 'Simpan cerita ini',
    person registration must also recover and link the person to the saved episode."""
    mm = _owner_manager(tmp_path)
    ext = MemoryExtractor(mm)

    prior_story = (
        "Aku punya pacar yang bernama Cinta, biasa aku memanggilnya Cici, "
        "dan kemarin kami sempat salah paham soal jadwal ketemu."
    )
    batch = ext.process_turn(
        user_message="Tolong simpan cerita ini untuk kita lanjutkan di sesi berikutnya.",
        assistant_response="Baik, ceritanya sudah kusimpan.",
        source_request_id="req-save",
        recent_user_messages=[prior_story],
    )
    assert batch.explicit_save_committed is True
    people = mm.longitudinal.list_people(status="active")
    assert len(people) == 1
    assert people[0].canonical_name == "Cinta"
    assert people[0].preferred_reference == "Cici"
    assert people[0].relationship_to_user == "partner"

    episodes = mm.longitudinal.list_episodes(status="active", person_id=people[0].person_id)
    assert len(episodes) == 1
    assert people[0].person_id in episodes[0].people_ids


# ----------------------------------------------------------------------
# 2. Ambiguity, Negation, Questions & Casual Mention Safety Guards
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "utterance",
    [
        "Tadi aku ketemu Andi di kafe deket kampus.",
        "Andi keren banget waktu presentasi tadi.",
        "Apakah Cinta pacarku?",
        "Siapa nama pacarku?",
        "Budi bukan kakakku.",
        "Cinta bukan pacarku.",
        "Seandainya Cinta pacarku, pasti seru.",
        "Kalau aku punya pacar namanya Rara, aku bakal ajak jalan.",
        "Aku kangen pacarku hari ini.",
        "Pacarku lagi sakit dari kemarin.",
        "Dia adalah pacarku.",
        "Itu pacarku.",
        "Cici itu temannya Budi.",
    ],
)
def test_ambiguous_negated_or_casual_mentions_do_not_create_confirmed_profiles(
    tmp_path: Path, utterance: str
) -> None:
    mm = _owner_manager(tmp_path)
    ext = MemoryExtractor(mm)
    ext.process_turn(user_message=utterance, assistant_response="Oke.", source_request_id="req-guard")
    assert mm.longitudinal.list_people(status="active") == []


def test_owner_self_nickname_does_not_leak_onto_contact_aliases(tmp_path: Path) -> None:
    mm = _owner_manager(tmp_path)
    ext = MemoryExtractor(mm)
    ext.process_turn(user_message="Cinta adalah pacarku.", assistant_response="Oke.", source_request_id="r1")
    ext.process_turn(
        user_message="Aku biasa dipanggil Aris.",
        assistant_response="Oke Aris.",
        source_request_id="r2",
        recent_user_messages=["Cinta adalah pacarku."],
    )
    (cinta,) = mm.longitudinal.list_people(status="active")
    assert "Aris" not in cinta.aliases
    assert cinta.preferred_reference is None


def test_ambiguous_pronoun_alias_refuses_to_guess_between_two_people(tmp_path: Path) -> None:
    mm = _owner_manager(tmp_path)
    ext = MemoryExtractor(mm)
    ext.process_turn(
        user_message="Cinta adalah pacarku dan Rina adalah teman kuliahku.",
        assistant_response="Oke.",
        source_request_id="r1",
    )
    ext.process_turn(
        user_message="Aku memanggilnya Cici.",
        assistant_response="Yang mana yang kamu panggil Cici?",
        source_request_id="r2",
        recent_user_messages=["Cinta adalah pacarku dan Rina adalah teman kuliahku."],
    )
    people = {p.canonical_name: p for p in mm.longitudinal.list_people(status="active")}
    assert set(people) == {"Cinta", "Rina"}
    assert "Cici" not in people["Cinta"].aliases
    assert "Cici" not in people["Rina"].aliases


# ----------------------------------------------------------------------
# 3. Relationship Changes & Conflicting Information
# ----------------------------------------------------------------------


def test_relationship_change_updates_existing_person_and_preserves_history(tmp_path: Path) -> None:
    mm = _owner_manager(tmp_path)
    ext = MemoryExtractor(mm)

    ext.process_turn(user_message="Cinta adalah pacarku.", assistant_response="Oke.", source_request_id="r1")
    ext.process_turn(
        user_message="Cinta sekarang bukan pacarku lagi, kami cuma teman.",
        assistant_response="Oke, aku perbarui.",
        source_request_id="r2",
        recent_user_messages=["Cinta adalah pacarku."],
    )
    people = mm.longitudinal.list_people(status="active")
    assert len(people) == 1
    cinta = people[0]
    assert cinta.canonical_name == "Cinta"
    assert cinta.relationship_to_user == "friend"

    records = SocialMemory(mm).history(contact_id=cinta.person_id)
    statuses = {(r.relationship, r.status) for r in records}
    assert ("partner", RelationshipStatus.OUTDATED) in statuses
    assert ("friend", RelationshipStatus.OWNER_CORRECTED) in statuses


def test_owner_confirmed_relationship_not_overwritten_by_conflicting_visitor_claim(
    qapp: QApplication, tmp_path: Path
) -> None:
    desk = Desk(qapp, tmp_path / "conflict.db")
    try:
        desk.say("Cinta adalah pacarku.")
        desk.say("Aku memanggilnya Cici.")

        # Cici visits and introduces herself, then makes a conflicting claim
        q = desk.say("Halo, aku Cici.")
        assert "Apa benar itu kamu?" in q
        desk.say("Iya, benar.")
        desk.say("Boleh")
        desk.say("Aku sahabatnya Aris, bukan pacarnya.")

        # Aris returns and confirms identity
        desk.press_owner_button()
        reply = desk.say("Tadi kamu ngobrol sama siapa?")
        assert "Cici" in reply
        assert "sahabatmu" in reply
        assert "pacarmu" in reply

        # Owner-confirmed relationship in memory_people stays 'partner' (not silently overwritten!)
        with desk.context.bound(desk.aris.profile_id):
            (cinta,) = desk.manager.longitudinal.list_people(status="active")
            assert cinta.relationship_to_user == "partner"
    finally:
        desk.close()


# ----------------------------------------------------------------------
# 4. Multiple People with Similar / Same Names (Social Disambiguation)
# ----------------------------------------------------------------------


def test_multiple_contacts_with_shared_first_name_triggers_natural_clarification(
    qapp: QApplication, tmp_path: Path
) -> None:
    desk = Desk(qapp, tmp_path / "multi_cinta.db")
    try:
        desk.say("Cinta Dina Puspita adalah pacarku.")
        desk.say("Cinta Laura adalah teman kuliahku.")

        with desk.context.bound(desk.aris.profile_id):
            people = desk.manager.longitudinal.list_people(status="active")
            assert {p.canonical_name for p in people} == {"Cinta Dina Puspita", "Cinta Laura"}

        # A visitor introduces themself only as "Cinta" -> MUST ask clarification without leaking full names!
        clarify = desk.say("Halo, aku Cinta.")
        assert "lebih dari satu" in clarify
        assert "nama lengkapmu" in clarify
        assert "Puspita" not in clarify and "Laura" not in clarify

        # Visitor clarifies full name -> matches ONLY Cinta Dina Puspita
        match_q = desk.say("Cinta Dina Puspita")
        assert "Cinta Dina Puspita" in match_q and "Apa benar itu kamu?" in match_q
        desk.say("Iya, benar.")
        desk.say("Cinta saja")
        desk.say("Boleh")

        # Zero duplicate memory_people!
        with desk.context.bound(desk.aris.profile_id):
            people_after = desk.manager.longitudinal.list_people(status="active")
            assert len(people_after) == 2
    finally:
        desk.close()


def test_two_single_word_same_name_contacts_disambiguate_without_looping(
    qapp: QApplication, tmp_path: Path
) -> None:
    desk = Desk(qapp, tmp_path / "two_rinas.db")
    try:
        desk.say("Teman kampusku namanya Rina.")
        desk.say("Rekan kerjaku namanya Rina.")

        with desk.context.bound(desk.aris.profile_id):
            rinas = desk.manager.longitudinal.list_people(status="active")
            assert len(rinas) == 2

        clarify = desk.say("Halo, aku Rina.")
        assert "lebih dari satu" in clarify and "nama lengkapmu" in clarify

        # Even when providing a full name, must not loop forever or blindly link either contact
        nxt = desk.say("Rina Putri")
        assert "lebih dari satu" not in nxt
        assert "panggil kamu apa" in nxt
    finally:
        desk.close()


# ----------------------------------------------------------------------
# 5. Mandatory 10-Step End-to-End Flow Across Restart (Section 6)
# ----------------------------------------------------------------------


def test_mandatory_10_step_cinta_cici_flow_across_restart(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Exact 10-step scenario from Section 6 through the real PySide6 Desk harness + restart."""
    db_path = tmp_path / "mandatory_10_step.db"

    # Session 1: Aris registers Cinta + alias Cici
    desk1 = Desk(qapp, db_path)
    try:
        # Step 1-2: Aris says "Cinta adalah pacarku."
        desk1.say("Cinta adalah pacarku.")
        with desk1.context.bound(desk1.aris.profile_id):
            people_s1 = desk1.manager.longitudinal.list_people(status="active")
            assert len(people_s1) == 1
            assert people_s1[0].canonical_name == "Cinta"
            assert people_s1[0].relationship_to_user == "partner"
            recs_s1 = SocialMemory(desk1.manager).history(contact_id=people_s1[0].person_id)
            assert recs_s1[0].status is RelationshipStatus.OWNER_CONFIRMED
            assert recs_s1[0].source == "owner"

        # Step 3-4: Aris says "Aku memanggilnya Cici."
        desk1.say("Aku memanggilnya Cici.")
        with desk1.context.bound(desk1.aris.profile_id):
            people_s2 = desk1.manager.longitudinal.list_people(status="active")
            assert len(people_s2) == 1
            cinta_id = people_s2[0].person_id
            assert people_s2[0].canonical_name == "Cinta"
            assert people_s2[0].preferred_reference == "Cici"
            assert "Cici" in people_s2[0].aliases
    finally:
        # Step 5: Close application completely
        desk1.close()

    # Step 6: Reopen application in a brand new session on the same SQLite database
    desk2 = Desk(qapp, db_path)
    try:
        with desk2.context.bound(desk2.aris.profile_id):
            persisted = desk2.manager.longitudinal.list_people(status="active")
            assert len(persisted) == 1
            assert persisted[0].person_id == cinta_id
            assert persisted[0].canonical_name == "Cinta"
            assert persisted[0].preferred_reference == "Cici"
            assert "Cici" in persisted[0].aliases
            assert persisted[0].relationship_to_user == "partner"
            recs_after = SocialMemory(desk2.manager).history(contact_id=cinta_id)
            assert recs_after[0].status is RelationshipStatus.OWNER_CONFIRMED

        # Step 7-8: Cici introduces herself in the new session -> matched without duplicate!
        match_prompt = desk2.say("Halo, aku Cici.")
        assert "bernama Cici" in match_prompt and "Apa benar itu kamu?" in match_prompt
        welcome = desk2.say("Iya, benar.")
        assert "Senang kenalan langsung denganmu, Cici" in welcome
        desk2.say("Boleh")
        desk2.say("Aku lagi nunggu hujan reda sambil minum kopi.")

        # Verify ZERO duplicates in memory_people and PersonRegistry!
        with desk2.context.bound(desk2.aris.profile_id):
            assert len(desk2.manager.longitudinal.list_people(status="active")) == 1
        reg_people = PersonRegistry(desk2.manager).people()
        cici_entries = [p for p in reg_people if not p.is_owner]
        assert len(cici_entries) == 1
        assert cici_entries[0].known_person_id == cinta_id
        assert cici_entries[0].relationship == "partner"

        # Step 9-10: Aris returns and asks "Tadi kamu ngobrol sama siapa?"
        desk2.press_owner_button()
        who_reply = desk2.say("Tadi kamu ngobrol sama siapa?")
        assert "Cici" in who_reply
        assert "pacarmu" in who_reply
        assert "hanya dari nama yang diketik, bukan dari suara atau wajah" in who_reply
        # Does NOT ask Aris to re-confirm partner relationship (only confirms identity link once)
        assert "Apa benar Cici pacarmu?" not in who_reply

        # Once Aris confirms that it really was his Cici, subsequent recall needs no re-confirmation
        confirm_reply = desk2.say("Iya, itu memang Cici.")
        assert "Cici" in confirm_reply
        who_again = desk2.say("Tadi kamu ngobrol sama siapa?")
        assert "Cici, pacarmu" in who_again
        assert "?" not in who_again
    finally:
        desk2.close()


# ----------------------------------------------------------------------
# 6. Memory UI Tab 2 ("Orang") Display & Verification Status (Section 5)
# ----------------------------------------------------------------------


def test_memory_ui_people_tab_shows_all_fields_and_owner_confirmed_status(
    qapp: QApplication, tmp_path: Path
) -> None:
    _ = qapp
    mm = _owner_manager(tmp_path)
    ext = MemoryExtractor(mm)

    ext.process_turn(user_message="Cinta adalah pacarku.", assistant_response="Oke.", source_request_id="r1")
    ext.process_turn(
        user_message="Aku memanggilnya Cici.",
        assistant_response="Oke.",
        source_request_id="r2",
        recent_user_messages=["Cinta adalah pacarku."],
    )
    (cinta,) = mm.longitudinal.list_people(status="active")
    mm.longitudinal.record_episode(
        topic="personal_story",
        summary="Pengguna bercerita tentang rencana akhir pekan bersama Cici.",
        people_ids=[cinta.person_id],
    )

    dlg = MemoryManagementDialog(mm)
    try:
        headers = [
            dlg._people_table.horizontalHeaderItem(c).text()
            for c in range(dlg._people_table.columnCount())
        ]
        assert headers == [
            "Nama Utama",
            "Panggilan Pilihan",
            "Alias",
            "Hubungan",
            "Status Hubungan",
            "Cerita Terkait",
            "Terakhir Disebut",
        ]
        assert dlg._people_table.rowCount() == 1
        row = [dlg._people_table.item(0, c).text() for c in range(7)]
        assert row[0] == "Cinta"
        assert row[1] == "Cici"
        assert row[2] == "-"  # no common name was told; the owner's own nickname has its own column
        assert "Pasangan / Pacar" in row[3]
        assert "OWNER_CONFIRMED" in row[4]
        assert "1 cerita" in row[5]
        assert len(row[6]) >= 10

        # Selecting row displays verification provenance & episode in inspector
        dlg._people_table.selectRow(0)
        inspector = dlg._people_inspector.toPlainText()
        assert "OWNER_CONFIRMED" in inspector
        assert "Sumber: owner" in inspector
        assert "Cinta" in inspector and "Cici" in inspector

        # All management action buttons exist
        for btn in (
            dlg._add_alias_btn,
            dlg._set_pref_ref_btn,
            dlg._edit_person_btn,
            dlg._merge_person_btn,
            dlg._unmerge_person_btn,
            dlg._archive_person_btn,
            dlg._delete_person_btn,
        ):
            assert btn.isEnabled()
    finally:
        dlg.close()
