"""Who said something, whom it is about, and how it was meant (M5.6)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import pytest

from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.user_profiles import ActiveSpeaker
from core.attribution import StatementAttribution, asks_for_a_fact, attribute_statement, note_for
from core.conversation_state import ConversationStateTracker
from core.identity_signals import IdentityEvidence


@pytest.mark.parametrize(
    ("speaker", "text", "subjects", "stance", "heard_from", "when"),
    [
        ("Aris", "Cici kemarin sedang sakit.", ("Cici",), "fact", None, "kemarin"),
        ("Cici", "Aku kemarin sedang sakit.", ("Cici",), "fact", None, "kemarin"),
        ("Aris", "Aku kuliah di UDINUS dan Cici mengambil jurusan Psikologi", ("Aris", "Cici"), "fact", None, None),
        ("Aris", "Cici temanku, mengambil jurusan Psikologi", ("Cici",), "fact", None, None),
        ("Aris", "Kata Dinda, Rara putus sama pacarnya", ("Rara",), "fact", "Dinda", None),
        ("Aris", "Kayaknya temanku Budi marah sama aku", ("Budi",), "conjecture", None, None),
        ("Aris", "Menurutku Cici orangnya baik", ("Cici",), "opinion", None, None),
        ("Aris", "Bukan, yang sakit itu Cici", ("Cici",), "correction", None, None),
        ("Aris", "Ibuku lagi sakit", ("ibuku",), "fact", None, None),
        ("Aris", "Skripsi lagi macet, capek banget", (), "fact", None, None),
        ("Aris", "Simpan cerita ini ya", (), "fact", None, None),
        ("Aris", "Habis pulang kerja langsung tidur", (), "fact", None, None),
        ("Cici", "Enaknya makan di rumah aja", (), "fact", None, None),
        ("Cici", "Anya makan di rumah", ("Anya",), "fact", None, None),
    ],
)  # fmt: skip
def test_speaker_and_subject_are_told_apart(
    speaker: str, text: str, subjects: tuple[str, ...], stance: str,
    heard_from: Optional[str], when: Optional[str],
) -> None:  # fmt: skip
    found = attribute_statement(text, speaker=speaker, speaker_id="x")
    assert (found.speaker, found.subjects, found.stance.value) == (speaker, subjects, stance)
    assert (found.heard_from, found.about_time) == (heard_from, when)
    assert found.basis.value == ("hearsay" if heard_from else "firsthand")


def test_stored_attribution_survives_and_old_rows_stay_unmarked() -> None:
    found = attribute_statement("Kata Dinda, Rara pindah", speaker="Aris", speaker_id="x")
    assert StatementAttribution.from_json(found.to_json()) == found
    assert note_for(found.to_json()) == "tentang Rara, kata Dinda"
    assert note_for(None) == "" and note_for("not json") == ""


@pytest.fixture()
def manager(tmp_path: Path) -> Iterator[MemoryManager]:
    m = MemoryManager(tmp_path / "said.db")
    owner = m.profiles.get_owner()
    m.rename_profile(owner.profile_id, "Aris", actor=owner)
    yield m


def test_facts_about_somebody_else_are_not_stored_as_the_speakers_own(manager: MemoryManager) -> None:
    extractor = MemoryExtractor(manager)
    extractor.process_turn(
        user_message="Aku kuliah di UDINUS dan Cici mengambil jurusan Psikologi", source_request_id="r1"
    )
    facts = {m.memory_key: m.memory_value for m in manager.list_memories()}
    assert "UDINUS" in facts.get("education.institution", "")
    assert "Psikologi" not in repr(facts)


def test_every_memory_records_who_said_it_and_when(manager: MemoryManager) -> None:
    cici = manager.profiles.register_person("Cici")
    speaker = ActiveSpeaker.of(cici, IdentityEvidence.SELF_INTRODUCTION)
    with manager.profile_context.bound(cici.profile_id, speaker):
        MemoryExtractor(manager).process_turn(
            user_message="Simpan cerita ini: kemarin temanku Rina jatuh dari motor", source_request_id="r1"
        )
        (episode,) = manager.longitudinal.list_episodes()
        found = StatementAttribution.from_json(episode.attribution)
        assert found is not None
        assert (found.speaker, found.speaker_id, found.subjects) == ("Cici", cici.profile_id, ("Rina",))
        assert found.said_at and found.speaker_confidence == speaker.confidence
        context = MemoryRetriever(manager).retrieve("Ingat cerita soal Rina?").context_block
    assert "Rina" in context
    assert manager.longitudinal.list_episodes() == [], "Aris's own space stays empty"


def test_taking_back_a_turn_restores_what_it_replaced(manager: MemoryManager) -> None:
    extractor = MemoryExtractor(manager)
    extractor.process_turn(user_message="Aku tinggal di Semarang", source_request_id="r1")
    before = [(m.memory_key, m.memory_value) for m in manager.list_memories()]
    assert before, "the sentence is stored"
    extractor.process_turn(user_message="Aku tinggal di Denpasar", source_request_id="r2")
    assert [(m.memory_key, m.memory_value) for m in manager.list_memories()] != before
    assert manager.retract_turn("r2", since="2000-01-01T00:00:00+00:00") == 1
    assert [(m.memory_key, m.memory_value) for m in manager.list_memories()] == before
    assert manager.retract_turn("r2", since="2000-01-01T00:00:00+00:00") == 0, "only once"

    extractor.process_turn(user_message="Aku tinggal di Denpasar", source_request_id="r3")
    extractor.process_turn(user_message="Aku tinggal di Solo", source_request_id="r4")
    assert manager.retract_turn("r3", since="2000-01-01T00:00:00+00:00") == 0
    assert "Solo" in repr([m.memory_value for m in manager.list_memories()]), "newer facts stay"


@pytest.mark.parametrize(
    ("sentence", "asks"),
    [
        ("Aku lagi ngerjain proyek apa sih?", True),
        ("Kamu tahu namaku siapa?", True),
        ("Apa yang harus aku lakukan?", False),
        ("Kenapa dia marah sama aku?", False),
        ("Aku lupa tadi mau apa.", False),
    ],
)
def test_asking_for_a_fact_differs_from_telling_one(sentence: str, asks: bool) -> None:
    assert asks_for_a_fact(sentence) is asks


def test_questions_are_not_stored_as_facts_of_a_story(manager: MemoryManager) -> None:
    earlier = ["Halo, namaku Aris. Kamu tahu namaku siapa?", "Aku lagi ngerjain proyek apa sih?"]
    MemoryExtractor(manager).process_turn(
        user_message="Simpan cerita ini: hari ini aku menang lomba melukis di kampus",
        source_request_id="r1",
        recent_user_messages=earlier,
    )
    (told_at_once,) = manager.longitudinal.list_episodes()
    assert "lomba melukis" in told_at_once.summary
    assert "proyek apa" not in repr(told_at_once) and "siapa" not in repr(told_at_once)

    MemoryExtractor(manager).process_turn(
        user_message="Simpan cerita tadi ya",
        source_request_id="r2",
        recent_user_messages=[*earlier, "Temanku Rina kemarin pindah rumah ke Bandung sendirian"],
    )
    stored = repr(manager.longitudinal.list_episodes())
    assert "Bandung" in stored and "proyek apa" not in stored


def _card(*messages: str, speaker: str = "Cici") -> str:
    tracker = ConversationStateTracker()
    history = [{"role": "user", "content": text} for text in messages[:-1]]
    tracker.sync_from_conversation(history=history, current_user_message=messages[-1], active_speaker=speaker)
    return tracker.build_context_card()


@pytest.mark.parametrize(
    "text",
    [
        "Aris lagi ada masalah apa?",
        "Cuacanya dingin banget di sini",
        "Ada masalah sama laptopku",
        "Aku lagi ngerjain proyek apa sih?",
        "Enaknya makan apa ya?",
    ],
)
def test_the_conversation_card_invents_no_quarrel_fact_or_person(text: str) -> None:
    card = _card(text)
    assert "perselisihan" not in card and "proyek apa" not in card and "Enaknya" not in card


@pytest.mark.parametrize("text", ["Aku lagi marahan sama Rina", "Aku ada masalah sama Rina", "Hubungan kami lagi dingin"])
def test_a_real_quarrel_is_still_noticed(text: str) -> None:
    assert "perselisihan" in _card(text)
