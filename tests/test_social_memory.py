"""Remembering visitors and telling the owner about them (M5.6.2).

Runs the desktop app of ``tests.test_speaker_sessions``: real widgets, worker, engine, and
SQLite. Only the language model is replaced by a recorder.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from continual_learning.person_registry import PersonKind, PersonRegistry
from continual_learning.social_memory import RelationshipStatus, SocialMemory
from continual_learning.user_profiles import GUEST_PROFILE_ID, ProfilePermissionError, UserProfile
from core.social_recall import PERSONAL_TOPIC, asks_to_keep_quiet, read_visit_notes
from desktop.ui.people_dialog import PeopleDialog, StoredDataDialog
from tests.test_speaker_sessions import ARIS_STORY, CICI_STORY, Desk

FULL_NAME = "Cinta Dina Puspita"


@pytest.fixture(scope="module")
def qapp() -> Iterator[QApplication]:
    yield QApplication.instance() or QApplication([])


@pytest.fixture()
def desk(qapp: QApplication, tmp_path: Path) -> Iterator[Desk]:
    d = Desk(qapp, tmp_path / "desk.db")
    yield d
    d.close()


def _tell_about_cinta(desk: Desk, relationship: str = "acquaintance") -> str:
    """The owner's own list: somebody called Cinta, whom Aris calls Cici."""
    with desk.context.bound(desk.aris.profile_id):
        contact, _ = desk.manager.longitudinal.upsert_person(
            canonical_name="Cinta", preferred_reference="Cici", relationship_to_user=relationship
        )
    return contact.person_id


def _person(desk: Desk, name: str) -> UserProfile:
    everybody = (*desk.profiles.list_profiles(), *desk.profiles.list_visitors())
    (found,) = [p for p in everybody if p.display_name == name]
    return found


def _state(desk: Desk, name: str):  # type: ignore[no-untyped-def]
    return SocialMemory(desk.manager).state(_person(desk, name))


def _history(desk: Desk, name: str) -> list[tuple[str, str]]:
    records = SocialMemory(desk.manager).history(profile=_person(desk, name))
    return sorted((r.relationship, r.status.value) for r in records)


def _cinta_visits(desk: Desk) -> None:
    """Cinta is matched, picks a name, claims to be Aris's partner, and Aris returns."""
    _tell_about_cinta(desk)
    desk.say(f"Halo, aku {FULL_NAME}, pacarnya Aris")
    desk.say("iya benar")
    desk.say("Cici aja")
    desk.say("boleh")
    desk.say("Aku lagi belajar masak rendang")
    desk.press_owner_button()


# ----------------------------------------------------------------------
# Meeting somebody
# ----------------------------------------------------------------------


def test_cinta_is_matched_with_cici_only_after_she_confirms(desk: Desk) -> None:
    contact_id = _tell_about_cinta(desk)
    requests = len(desk.backend.requests)
    question = desk.say(f"Halo, aku {FULL_NAME}")
    assert question == (
        f"Oh, kamu {FULL_NAME}? Aku punya catatan bahwa Aris mengenal seseorang bernama Cinta dan "
        "memanggilnya Cici. Apa benar kamu orang yang sama?"
    )
    assert not desk.sessions.speaker.is_owner and not desk.sessions.can_open_personal_data
    assert desk.profiles.list_visitors() == [], "nobody is linked before the answer"
    assert "Cici atau Cinta" in desk.say("iya, itu aku")
    reply = desk.say("Cici aja")
    assert reply.startswith("Oke, aku panggil Cici.") and "boleh aku mengingat" in reply
    assert len(desk.backend.requests) == requests, "settled without the model"
    cici = _person(desk, "Cici")
    assert (cici.full_name, cici.known_person_id, cici.link_evidence) == (FULL_NAME, contact_id, "self")
    assert desk.panel.speaker_text.startswith("Cici")


def test_the_same_name_can_be_another_person(desk: Desk) -> None:
    contact_id = _tell_about_cinta(desk, "partner")
    desk.say(f"Halo, aku {FULL_NAME}. Aku lagi nunggu hujan reda")
    desk.say("bukan")
    cinta = _person(desk, FULL_NAME)
    assert cinta.known_person_id is None and cinta.distinct_from == (contact_id,)
    assert _state(desk, FULL_NAME).status is RelationshipStatus.UNKNOWN
    desk.say("Cinta aja")
    assert "hujan reda" in desk.prompt(), "the message that waited is answered"
    assert "acar" not in desk.prompt(), "the owner's relationship is not revealed"
    people = PersonRegistry(desk.manager).people()
    assert [p.kind for p in people] == [
        PersonKind.DEVICE_OWNER, PersonKind.GUEST, PersonKind.KNOWN_PERSON,
    ]  # fmt: skip


def test_a_short_name_does_not_reveal_the_full_one(desk: Desk) -> None:
    with desk.context.bound(desk.aris.profile_id):
        desk.manager.longitudinal.upsert_person(canonical_name=FULL_NAME, preferred_reference="Cici")
    reply = desk.say("Halo, aku Cici")
    assert "bernama Cici" in reply and "Puspita" not in reply and "Dina" not in reply


def test_a_returning_person_is_asked_once_per_day_not_every_time(qapp: QApplication, desk: Desk) -> None:
    desk.meet_cici()
    desk.say("aku Cici")
    assert desk.sessions.speaker.name == "Cici", "met today, so no question"
    desk.say(CICI_STORY)
    desk.close()
    again = Desk(qapp, desk.db_path)
    try:
        assert "pernah ngobrol denganku sebelumnya" in again.say("Halo, aku Cici")
        assert "cat air" not in again.say("Cerita apa ya")  # no clear yes opens nothing
        assert not again.sessions.can_open_personal_data
        again.press_owner_button()
        assert "Apa kamu Cici" in again.say("aku Cici")
        assert again.say("iya") == "Senang bertemu lagi, Cici!"
        assert again.sessions.session.profile_id == again.cici.profile_id
        again.say("Ingat nggak cerita kelas melukisku?")
        assert "cat air" in again.prompt()
    finally:
        again.close()


@pytest.mark.parametrize("answer", ("Cici aja", "Panggil aja Cici", "cici saja ya"))
def test_the_calling_name_can_be_one_nobody_suggested(desk: Desk, answer: str) -> None:
    assert "panggil kamu apa" in desk.say(f"Halo, aku {FULL_NAME}")
    assert desk.say(answer).startswith("Oke, aku panggil Cici.")
    assert _person(desk, "Cici").full_name == FULL_NAME


def test_the_calling_name_can_be_the_longer_one(desk: Desk) -> None:
    assert "Cinta saja?" in desk.say("Halo, aku Cinta Laura")
    assert desk.say("Cinta Laura aja").startswith("Oke, aku panggil Cinta Laura.")


def test_a_returning_visitor_is_answered_from_what_they_told(qapp: QApplication, desk: Desk) -> None:
    _cinta_visits(desk)
    desk.close()
    again = Desk(qapp, desk.db_path)
    try:
        again.say("Kamu tahu aku suka masak apa?")
        assert "rendang" not in again.prompt(), "nobody else's prompt, not even the owner's"
        again.say("Halo, aku Cici lagi")
        again.say("Kamu ingat aku lagi belajar masak apa?")
        prompt = again.prompt()
        assert "PERNAH DICERITAKAN CICI SENDIRI" in prompt and "belajar masak rendang" in prompt
        again.press_owner_button()
        assert "aku Cici lagi" not in again.say("Tadi Cici ngomong apa?")
    finally:
        again.close()


def test_people_with_the_same_name_stay_apart(qapp: QApplication, desk: Desk) -> None:
    desk.meet_cici()
    desk.say("aku Cici")
    desk.say(CICI_STORY)
    first = desk.cici.profile_id
    desk.press_owner_button()
    desk.close()
    again = Desk(qapp, desk.db_path)
    try:
        again.say("Halo, aku Cici")
        assert "nama lengkapmu" in again.say("bukan, aku Cici yang lain")
        assert "Cici saja" in again.say("Cici Lestari")
        again.say("iya")
        other = again.sessions.session.profile_id
        assert other not in (first, GUEST_PROFILE_ID)
        again.say("Ingat nggak cerita kelas melukisku?")
        assert "cat air" not in again.prompt()
        again.press_owner_button()
        assert "lebih dari satu Cici" in again.say("aku Cici")
        again.say("Cici Lestari")
        assert again.sessions.session.profile_id == other
        again.press_owner_button()
        assert "lebih dari satu" not in again.say("aku Cici Lestari")
        assert again.sessions.session.profile_id == other
    finally:
        again.close()


# ----------------------------------------------------------------------
# Claims
# ----------------------------------------------------------------------


def test_a_claimed_relationship_stays_a_claim(desk: Desk) -> None:
    _cinta_visits(desk)
    state = _state(desk, "Cici")
    assert (state.relationship, state.status) == ("partner", RelationshipStatus.SELF_CLAIMED)
    assert state.claim.source == "person" and "pacarnya Aris" in state.claim.statement
    assert state.claim.valid_from and state.claim.session_id
    assert "Cici bilang dia pacar Aris, tetapi Aris belum memastikannya" in desk.prompt()


def test_a_claim_can_be_taken_back(desk: Desk) -> None:
    desk.say("Halo, namaku Rara. Aku pacarnya Aris")
    desk.say("Bercanda, aku bukan pacarnya Aris")
    assert _history(desk, "Rara") == [("partner", "OUTDATED")]
    assert _state(desk, "Rara").status is RelationshipStatus.UNKNOWN


def test_a_matching_note_is_not_a_confirmation_and_is_not_revealed(desk: Desk) -> None:
    _tell_about_cinta(desk, "friend")
    desk.say("Halo, aku Cici")
    desk.say("iya")
    state = _state(desk, "Cici")
    assert state.verified is None and state.contact_relationship == "friend"
    desk.say("Aku siapanya Aris menurutmu?")
    assert "belum dipastikan" in desk.prompt() and "teman Aris" not in desk.prompt()


# ----------------------------------------------------------------------
# The owner returns
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "question", ["Tadi kamu ngobrol sama siapa?", "Siapa yang tadi pakai CASSANDRA?"]
)
def test_the_owner_hears_who_was_here(desk: Desk, question: str) -> None:
    _cinta_visits(desk)
    requests = len(desk.backend.requests)
    reply = desk.say(question)
    assert len(desk.backend.requests) == requests, "built from stored rows, not by the model"
    for part in (
        FULL_NAME, "biasa dipanggil Cici", "pacarmu", "masih menunggu konfirmasi darimu", "makanan",
        "hanya dari nama yang diketik, bukan dari suara atau wajah",
    ):
        assert part in reply, reply
    assert reply.endswith("Apa benar Cici pacarmu?")


def test_the_owner_hears_what_was_said(desk: Desk) -> None:
    _cinta_visits(desk)
    assert '"Aku lagi belajar masak rendang"' in desk.say("Tadi Cici ngomong apa?")


def test_without_consent_only_topics_are_told(desk: Desk) -> None:
    desk.say("Halo, namaku Rara. Aku lagi belajar masak rendang")
    desk.say("nggak usah")
    desk.press_owner_button()
    reply = desk.say("Tadi Rara ngomong apa?")
    assert "belum menyetujuinya" in reply and "makanan" in reply and "rendang" not in reply
    assert "rendang" not in desk.stored(_person(desk, "Rara").profile_id)


def test_new_people_and_news(desk: Desk) -> None:
    assert "tidak ada orang baru" in desk.say("Ada orang yang baru kenalan sama kamu?")
    _cinta_visits(desk)
    assert FULL_NAME in desk.say("Ada orang yang baru kenalan sama kamu?")
    news = desk.say("Apa ada informasi baru tentang teman-temanku?")
    assert "rendang" in news and "belum kamu pastikan" in news


def test_an_unknown_guest_is_reported_as_unknown(desk: Desk) -> None:
    assert "Yang kucatat untuk Aris cuma" in desk.say("Aku bukan Aris")
    desk.say("Males ah. Aku lagi pilih kampus buat kuliah")
    desk.press_owner_button()
    reply = desk.say("Tadi kamu ngobrol sama siapa?")
    assert "tidak menyebutkan namanya" in reply and "aku tidak tahu itu siapa" in reply
    assert "kuliah" in reply and "Isi obrolannya tidak kusimpan" in reply


def test_nothing_is_invented_when_nobody_was_here(desk: Desk) -> None:
    assert desk.say("Tadi kamu ngobrol sama siapa?").startswith("Tadi tidak ada orang lain")
    assert desk.say("Siapa presiden pertama Indonesia?") == desk.backend.reply


def test_what_somebody_said_is_not_invented_when_they_were_never_here(desk: Desk) -> None:
    desk.say("Aku punya teman namanya Nabila, biasanya kupanggil Bila")
    requests = len(desk.backend.requests)
    never = "Belum ada yang memperkenalkan diri sebagai Budi"
    for question in ("Tadi Budi ngomong apa aja?", "Tadi Budi ngomong apa aja?", "Budi pernah ngobrol sama kamu?"):
        assert desk.say(question).startswith(never)
    assert "Bila belum pernah ngobrol langsung denganku" in desk.say("Bila bilang apa ke kamu?")
    assert len(desk.backend.requests) == requests

    desk.say("Halo, namaku Rara")
    desk.press_owner_button()
    reply = desk.say("Tadi Budi ngomong apa?")
    assert reply.startswith(never) and "memperkenalkan diri sebagai Rara" in reply


@pytest.mark.parametrize(
    "text",
    (
        "Tadi Budi bilang apa ke aku ya?",
        "Presiden ngomong apa soal pajak?",
        "Kamu bisa ngobrol sama Alexa?",
        "Kamu tadi bilang apa?",
    ),
)
def test_other_questions_go_to_the_model(desk: Desk, text: str) -> None:
    assert desk.say(text) == desk.backend.reply


def test_a_story_the_owner_told_is_answered_from_the_conversation(desk: Desk) -> None:
    desk.say("Tadi Budi bilang dia capek banget habis lembur")
    assert desk.say("Tadi Budi bilang apa?") == desk.backend.reply


def test_the_whole_story_from_one_sentence_about_a_friend(desk: Desk) -> None:
    """Aris mentions a friend, she visits and claims more, and Aris confirms."""
    desk.say("Aku punya teman namanya Cinta, biasanya kupanggil Cici")
    assert "memanggilnya Cici" in desk.say(f"Halo, aku {FULL_NAME}")
    desk.say("Iya, itu aku")
    desk.say("Cici aja")
    desk.say("Boleh")
    desk.say("Aku pacarnya Aris, hehe")
    assert _state(desk, "Cici").status is RelationshipStatus.SELF_CLAIMED
    desk.press_owner_button()
    reply = desk.say("Tadi kamu ngobrol sama siapa?")
    assert "menunggu konfirmasi darimu" in reply and reply.endswith("Apa benar Cici pacarmu?")
    assert "sudah dipastikan olehmu" in desk.say("Iya, benar. Cici itu pacarku.")
    state = _state(desk, "Cici")
    assert (state.verified, state.status) == ("partner", RelationshipStatus.OWNER_CONFIRMED)
    assert ("friend", "OUTDATED") in _history(desk, "Cici")


def test_the_answer_stays_in_the_conversation_for_the_model(desk: Desk) -> None:
    _cinta_visits(desk)
    reply = desk.say("Tadi kamu ngobrol sama siapa?")
    desk.say("Menurutmu dia gimana orangnya waktu ngobrol?")
    assert reply in desk.prompt()


# ----------------------------------------------------------------------
# The owner confirms and corrects
# ----------------------------------------------------------------------


@pytest.mark.parametrize("answer", ["Iya, benar. Cici itu pacarku.", "iya benar"])
def test_the_owner_confirms(desk: Desk, answer: str) -> None:
    _cinta_visits(desk)
    desk.say("Tadi kamu ngobrol sama siapa?")
    assert "sudah dipastikan olehmu: Cici pacarmu" in desk.say(answer)
    state = _state(desk, "Cici")
    assert (state.relationship, state.status) == ("partner", RelationshipStatus.OWNER_CONFIRMED)
    assert _person(desk, "Cici").link_evidence == "owner"
    assert _history(desk, "Cici") == [("partner", "OWNER_CONFIRMED")], "the claim was confirmed"
    with desk.context.bound(desk.aris.profile_id):
        (contact,) = desk.manager.longitudinal.list_people()
    assert contact.relationship_to_user == "partner", "the owner's own memory agrees"
    desk.say("aku Cici")
    desk.say("Aku lagi bosan")
    assert "Cici adalah pacar Aris" in desk.prompt()


def test_the_owner_corrects_and_the_past_is_kept(qapp: QApplication, desk: Desk) -> None:
    _cinta_visits(desk)
    desk.say("Tadi kamu ngobrol sama siapa?")
    desk.say("Iya, benar. Cici itu pacarku.")
    visits = len(desk.profiles.list_visits(actor=desk.aris))
    reply = desk.say("Dia memang Cinta, tapi sekarang bukan pacarku lagi. Kami hanya teman.")
    assert "sekarang Cici temanmu" in reply and "riwayat" in reply
    state = _state(desk, "Cici")
    assert (state.relationship, state.status) == ("friend", RelationshipStatus.OWNER_CORRECTED)
    assert _history(desk, "Cici") == [("friend", "OWNER_CORRECTED"), ("partner", "OUTDATED")]
    records = SocialMemory(desk.manager).history(profile=_person(desk, "Cici"))
    old = next(r for r in records if r.status is RelationshipStatus.OUTDATED)
    new = next(r for r in records if r.is_current)
    assert old.valid_until and new.source == "owner" and "hanya teman" in new.statement
    assert len(desk.profiles.list_visits(actor=desk.aris)) == visits
    assert _person(desk, "Cici").full_name == FULL_NAME, "who she is did not change"
    desk.close()

    again = Desk(qapp, desk.db_path)
    try:
        reply = again.say("Tadi kamu ngobrol sama siapa?")
        assert "Cici, temanmu" in reply and "pacar" not in reply
        again.say("Halo, aku Cici lagi")
        again.say("Aku lagi bosan")
        assert "teman Aris" in again.prompt() and "pacar" not in again.prompt()
    finally:
        again.close()


def test_the_owner_rejects_a_claim(desk: Desk) -> None:
    desk.say("Halo, namaku Rara. Aku pacarnya Aris")
    desk.press_owner_button()
    desk.say("Tadi kamu ngobrol sama siapa?")
    assert "siapanya kamu?" in desk.say("bukan")
    assert _history(desk, "Rara") == [("partner", "DISPUTED")]
    assert "Rara temanmu" in desk.say("cuma teman")
    assert _state(desk, "Rara").relationship == "friend"
    desk.say("aku Rara")
    desk.say("Aku pacarnya Aris, serius")
    assert _state(desk, "Rara").verified == "friend", "a claim never outranks the owner"
    assert "pacar Aris" not in desk.prompt()


def test_deleting_a_contact_keeps_the_visitor(desk: Desk) -> None:
    """The owner tidies their own list. What Cici said about herself is hers."""
    contact_id = _tell_about_cinta(desk, "friend")
    desk.say(f"Halo, aku {FULL_NAME}, pacarnya Aris")
    desk.say("iya benar")
    desk.say("Cici aja")
    with desk.context.bound(desk.aris.profile_id):
        desk.manager.longitudinal.delete_person(contact_id)
    cici = _person(desk, "Cici")
    assert (cici.full_name, cici.known_person_id, cici.link_evidence) == (FULL_NAME, None, None)
    assert _history(desk, "Cici") == [("partner", "SELF_CLAIMED")]


def test_merging_contacts_keeps_the_link_and_the_history(desk: Desk) -> None:
    duplicate = _tell_about_cinta(desk, "friend")
    desk.say("Halo, aku Cici")
    desk.say("iya")
    desk.press_owner_button()
    desk.say("Tadi kamu ngobrol sama siapa?")
    desk.say("iya")
    with desk.context.bound(desk.aris.profile_id):
        longitudinal = desk.manager.longitudinal
        primary, _ = longitudinal.upsert_person(canonical_name="Puspita")
        longitudinal.merge_people(primary.person_id, duplicate)
    assert _person(desk, "Cici").known_person_id == primary.person_id
    assert ("friend", "OWNER_CONFIRMED") in _history(desk, "Cici")


def test_somebody_can_agree_later(desk: Desk) -> None:
    desk.say("Halo, namaku Rara")
    desk.say("Nggak usah")
    desk.say("Aku lagi belajar melukis")
    assert not desk.sessions.speaker.is_remembered
    assert "ingat" in desk.say("Eh, boleh kok kamu ingat obrolan kita")
    assert desk.sessions.speaker.is_remembered


def test_the_owner_says_it_is_somebody_else(desk: Desk) -> None:
    contact_id = _tell_about_cinta(desk, "friend")
    desk.say("Halo, aku Cici")
    desk.say("iya")
    desk.press_owner_button()
    assert desk.say("Tadi kamu ngobrol sama siapa?").endswith("Apa itu memang Cici yang kamu kenal?")
    assert "orang yang berbeda" in desk.say("bukan")
    cici = _person(desk, "Cici")
    assert cici.known_person_id is None and cici.distinct_from == (contact_id,)


def test_only_the_owner_at_the_device_hears_or_confirms(desk: Desk) -> None:
    _cinta_visits(desk)
    desk.say("aku Cici")
    reply = desk.say("Tadi kamu ngobrol sama siapa?")
    assert "hanya kuceritakan ke Aris" in reply
    desk.say("ini aku Aris")
    assert 'tombol "Ini Aris"' in desk.say("Tadi kamu ngobrol sama siapa?")
    desk.say("Iya, benar. Cici itu pacarku.")
    assert _state(desk, "Cici").status is RelationshipStatus.SELF_CLAIMED, "a typed name confirms nothing"
    cici = _person(desk, "Cici")
    social = SocialMemory(desk.manager)
    with pytest.raises(ProfilePermissionError):
        social.owner_states(cici, "partner", actor=cici)
    with pytest.raises(ProfilePermissionError):
        desk.profiles.list_visits(actor=cici)


def test_talking_about_a_namesake_does_not_confirm_the_visitor(desk: Desk) -> None:
    desk.say("Halo, namaku Cici. Aku pacarnya Aris")
    desk.press_owner_button()
    desk.say("Cici itu pacarku")
    assert _state(desk, "Cici").status is RelationshipStatus.SELF_CLAIMED


# ----------------------------------------------------------------------
# Privacy
# ----------------------------------------------------------------------


def test_what_should_stay_between_us_is_not_told(desk: Desk) -> None:
    _cinta_visits(desk)
    desk.say("aku Cici")
    secret = "Aku lagi siapin kado sepatu, jangan bilang Aris ya"
    assert "tidak kucatat" in desk.say(secret)
    desk.say("Aku juga lagi belajar main gitar")
    assert "tidak kusimpan" in desk.say("yang tadi jangan bilang Aris ya")
    desk.press_owner_button()
    reply = desk.say("Tadi Cici ngomong apa?")
    assert "sepatu" not in reply and "gitar" not in reply
    assert "sepatu" not in desk.stored(_person(desk, "Cici").profile_id)


def test_retroactive_secret_before_consent_is_not_re_recorded_after_agreeing(desk: Desk) -> None:
    desk.say("Halo, namaku Rara")
    desk.say("nggak usah")
    desk.say("Aku lagi siapin kejutan jam tangan buat ulang tahun")
    assert "tidak kusimpan" in desk.say("yang tadi jangan bilang Aris ya")
    desk.say("Aku juga lagi belajar melukis cat air")
    assert "ingat" in desk.say("Eh, boleh kok kamu ingat obrolan kita")
    assert desk.sessions.speaker.is_remembered
    desk.press_owner_button()
    reply = desk.say("Tadi Rara ngomong apa?")
    assert "jam tangan" not in reply
    assert "melukis" in reply
    assert "jam tangan" not in desk.stored(_person(desk, "Rara").profile_id)


def test_aris_memories_stay_private_after_recognition(desk: Desk) -> None:
    desk.say(ARIS_STORY)
    _cinta_visits(desk)
    desk.say("Tadi kamu ngobrol sama siapa?")
    desk.say("iya benar")
    desk.say("aku Cici")
    desk.say("Aris kemarin lulus sertifikasi apa, ya?")
    assert "tiga kali gagal" not in desk.prompt()
    assert not desk.sessions.can_administer and not desk.sessions.speaker.permissions.sensitive_records


def test_notes_separate_general_topics_from_personal_stories() -> None:
    notes = read_visit_notes(
        "Aku lagi belajar masak rendang. Aku sakit dan sedih banget. Aris nyebelin ya. "
        "Password wifi aku rahasia123", owner_names=["Aris"],
    )  # fmt: skip
    assert notes.highlights == ("Aku lagi belajar masak rendang",)
    assert set(notes.topics) == {"makanan", PERSONAL_TOPIC}
    assert asks_to_keep_quiet("ini rahasia ya") and not asks_to_keep_quiet("jangan lupa makan")


def test_old_visits_of_people_without_consent_are_forgotten(desk: Desk) -> None:
    desk.say("Halo, namaku Rara. Aku pacarnya Aris")
    desk.press_owner_button()
    desk.say("aku bukan Aris")
    desk.press_owner_button()
    _cinta_visits(desk)
    later = datetime.now(timezone.utc) + timedelta(days=91)
    assert desk.profiles.prune_visits(now=later) == 2
    assert desk.profiles.list_visitors() == []
    assert {v.name for v in desk.profiles.list_visits(actor=desk.aris)} == {"Cici"}


def test_the_owner_sees_corrects_and_deletes_in_the_dialog(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.StandardButton.Yes)
    _cinta_visits(desk)
    desk.say("Halo, namaku Rara")
    desk.say("jangan")
    desk.say("aku bukan Rara")
    desk.press_owner_button()
    dialog = PeopleDialog(desk.manager, parent=desk.widget)
    rows = {
        dialog._table.item(r, 0).text(): (dialog._table.item(r, 1).text(), dialog._table.item(r, 6).text())
        for r in range(dialog._table.rowCount())
    }
    assert rows["Cici"] == ("Pasangan / Pacar (belum dipastikan)", "Diingat dengan izin")
    assert rows["Rara"] == ("Belum dipastikan", "Tidak mau diingat")
    names = list(rows)

    dialog._table.selectRow(names.index("Rara"))
    assert dialog._memory_checkbox.isHidden() and dialog._separate_button.isHidden()
    dialog._table.selectRow(names.index("Cici"))
    assert "belum kamu pastikan" in dialog._relation_note.text()
    dialog._relation_combo.setCurrentIndex(dialog._relation_combo.findData("friend"))
    dialog._relation_button.click()
    assert _state(desk, "Cici").relationship == "friend"
    assert _history(desk, "Cici") == [("friend", "OWNER_CORRECTED"), ("partner", "DISPUTED")]

    shown = StoredDataDialog(desk.manager, dialog.selected_person, dialog)
    texts = [shown._table.item(r, 1).text() for r in range(shown._table.rowCount())]
    assert any("rendang" in t and "pesan" in t for t in texts) and any("pengakuan sendiri" in t for t in texts)
    for _ in texts:
        shown._delete_button.click()
    assert not shown._empty.isHidden() and _history(desk, "Cici") == []
    dialog._separate_button.click()
    assert _person(desk, "Cici").known_person_id is None

    assert not dialog._unnamed_button.isHidden()
    unnamed = StoredDataDialog(desk.manager, None, dialog)
    assert unnamed._table.rowCount() == 1
    unnamed._delete_button.click()
    dialog.refresh()
    assert dialog._unnamed_button.isHidden()
    dialog.deleteLater()
