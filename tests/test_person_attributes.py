"""Everything a message says about a person is kept on that person, and used in the reply.

The message in ``EXACT`` is the one that went wrong in the app: the profile was made, but the
common name and the owner's own nickname were lost, and CASSANDRA asked for them.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Iterator

import pytest
from PySide6.QtWidgets import QApplication

from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.memory.person_extractor import PersonExtractor
from continual_learning.person_registry import PersonRegistry
from continual_learning.social_memory import RelationshipStatus, SocialMemory
from core.person_briefing import PersonBrief, drop_answered_questions, spell_names
from desktop.ui.memory_dialog import MemoryManagementDialog, PersonEditDialog
from tests.test_speaker_sessions import Desk

EXACT = (
    "Aku punya pacar namanya Cinta Dina Puspita, orang-orang biasa manggil dia Cinta, "
    "tapi aku punya panggilan kesayangan khusus dia yaitu Cici."
)
STAGED = (
    "Aku punya pacar namanya Cinta Dina Puspita.",
    "Orang-orang biasa memanggilnya Cinta.",
    "Aku punya panggilan khusus buat dia, Cici.",
)
ASKS_AGAIN = (
    "Wah, keren banget kalau kamu punya panggilan spesial kayak gitu buat Cici. "
    "Dia biasanya dipanggil apa sama orang lain?"
)


@pytest.fixture(scope="module")
def qapp() -> Iterator[QApplication]:
    yield QApplication.instance() or QApplication([])


def _manager(path: Path) -> MemoryManager:
    mm = MemoryManager(path)
    owner = mm.profiles.get_owner()
    mm.rename_profile(owner.profile_id, "Aris", actor=owner)
    return mm


@pytest.fixture()
def mm(tmp_path: Path) -> MemoryManager:
    return _manager(tmp_path / "people.db")


def _learn(mm: MemoryManager, *messages: str, first_id: int = 0) -> None:
    people = PersonExtractor(mm)
    for i, message in enumerate(messages):
        people.learn(
            message, recent_user_messages=messages[:i][-4:], source_request_id=f"r{first_id + i}"
        )


def _people(mm: MemoryManager) -> list[str]:
    return sorted(
        f"{p.canonical_name}|{p.relationship_to_user}|{','.join(p.common_aliases)}|{p.owner_given_nickname or ''}"
        for p in mm.longitudinal.list_people(status="active")
    )


def _only(mm: MemoryManager) -> Any:
    (person,) = mm.longitudinal.list_people(status="active")
    return person


def _rows(path: Path, *tables: str) -> dict[str, list[dict[str, Any]]]:
    """The stored rows, read without the app. When they were last touched is left out."""
    times = ("last_mentioned_at", "updated_at", "verified_at")
    with closing(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        return {
            t: sorted(
                ({k: row[k] for k in row.keys() if k not in times} for row in conn.execute(f"SELECT * FROM {t}")),
                key=repr,
            )
            for t in tables
        }


def _assert_is_cinta(mm: MemoryManager) -> None:
    attributes = PersonRegistry(mm).attributes(_only(mm))
    assert attributes.canonical_name == "Cinta Dina Puspita"
    assert list(attributes.aliases) == ["Cinta"]
    assert attributes.owner_given_nickname == "Cici"
    assert attributes.preferred_name_for_owner == "Cici"
    assert not attributes.name_chosen_by_themself  # Cinta never said so
    assert attributes.relationship_type == "PARTNER"
    assert attributes.relationship_target == "DEVICE_OWNER"
    assert attributes.verification_status == "OWNER_CONFIRMED"
    assert attributes.relationship_source == "OWNER_STATEMENT"
    assert attributes.nickname_source == "OWNER_STATEMENT"


# ----------------------------------------------------------------------
# One message, and the same told in steps
# ----------------------------------------------------------------------


@pytest.mark.parametrize("messages", [(EXACT,), STAGED], ids=["one message", "three messages"])
def test_every_attribute_is_stored_on_one_person(tmp_path: Path, messages: tuple[str, ...]) -> None:
    mm = _manager(tmp_path / "a.db")
    _learn(mm, *messages)
    _assert_is_cinta(mm)
    _assert_is_cinta(MemoryManager(tmp_path / "a.db"))  # as after a restart


def test_reading_the_same_message_again_changes_nothing(tmp_path: Path) -> None:
    mm = _manager(tmp_path / "a.db")
    _learn(mm, EXACT)
    tables = ("memory_people", "relationship_records", "memory_episodes")
    before = _rows(tmp_path / "a.db", *tables)
    _learn(mm, EXACT)
    assert _rows(tmp_path / "a.db", *tables) == before


def test_later_news_never_empties_or_lowers_what_is_stored(mm: MemoryManager) -> None:
    _learn(mm, EXACT)
    created = _only(mm).person_id
    for i, message in enumerate(
        ("Pacarku Cinta lagi sakit.", "Cinta Dina Puspita itu pacarku.", "Cinta itu pacarku dari 2023.")
    ):
        MemoryExtractor(mm).process_turn(
            user_message=message, assistant_response="Oke.", source_request_id=f"later{i}"
        )
        assert _only(mm).person_id == created
        _assert_is_cinta(mm)
    mm.longitudinal.upsert_person(canonical_name="Cinta Dina Puspita")
    _assert_is_cinta(mm)
    (record,) = SocialMemory(mm).history(contact_id=created)
    assert record.status is RelationshipStatus.OWNER_CONFIRMED


def test_a_second_common_name_joins_the_first(mm: MemoryManager) -> None:
    _learn(mm, EXACT, "Keluarganya manggil dia Dina.")
    assert _people(mm) == ["Cinta Dina Puspita|partner|Cinta,Dina|Cici"]


def test_a_new_nickname_leaves_the_name_alone(mm: MemoryManager) -> None:
    _learn(mm, EXACT, "Sekarang aku manggil dia Caca.")
    person = _only(mm)
    assert (person.canonical_name, person.owner_given_nickname) == ("Cinta Dina Puspita", "Caca")
    assert "Cici" in person.all_names  # what she was called before still finds her


# (messages, ["name|relationship|common names|nickname given by the owner", ...])
FULL = "Cinta Dina Puspita|partner|Cinta|Cici"
CONVERSATIONS = [
    ([EXACT, "Dia memang Cinta, tapi sekarang bukan pacarku lagi. Kami hanya teman."], ["Cinta Dina Puspita|friend|Cinta|Cici"]),
    ([EXACT, "Cinta sekarang bukan pacarku lagi. Kami udah putus."], ["Cinta Dina Puspita|ex_partner|Cinta|Cici"]),
    ([EXACT, "Cinta sekarang bukan pacarku lagi. Rina yang sekarang jadi pacarku."], ["Cinta Dina Puspita|ex_partner|Cinta|Cici", "Rina|partner||"]),
    ([EXACT, "Cinta lagi sakit. Kami cuma teman kok, aku sama Rina."], [FULL]),
    ([EXACT, "Aku ketemu Cinta tadi. Dia temannya Rina dari kampus."], [FULL]),
    ([EXACT], [FULL]),
    ([EXACT, EXACT], [FULL]),
    ([EXACT.lower()], [FULL]),
    (["Aku punya pacar namanya Cinta Dina Puspita.", "Orang-orang biasa memanggilnya Cinta.", "Aku punya panggilan khusus buat dia, Cici."], [FULL]),
    (["Aku punya pacar. Namanya Cinta Dina Puspita.", "Biasa dipanggil Cinta.", "Kalau aku manggilnya Cici."], [FULL]),
    (["Aku punya pacar lho", "Namanya Cinta Dina Puspita", "orang orang manggilnya Cinta", "aku manggilnya Cici"], [FULL]),
    (["Cinta adalah pacarku.", "Nama lengkapnya Cinta Dina Puspita.", "Aku manggil dia Cici."], [FULL]),
    ([EXACT, "Pacarku Cinta lagi sakit.", "Cinta itu pacarku dari 2023."], [FULL]),
    ([EXACT, "Temen kampusku namanya Cinta Laura."], [FULL, "Cinta Laura|classmate||"]),
    ([EXACT, "Temenku Cinta tadi dateng."], [FULL, "Cinta|friend||"]),
    (["Pacarku biasa dipanggil Cinta."], ["Cinta|partner||"]),
    (["Aku manggil pacarku Cici."], ["Cici|partner||Cici"]),
    (["Aku manggil pacarku Cici.", "Nama aslinya Cinta Dina Puspita, orang lain manggil dia Cinta."], [FULL]),
    (["Pacarku namanya Cinta, temanku namanya Budi, biasa dipanggil Bud."], ["Cinta|partner||", "Budi|friend|Bud|"]),
    (["Pacarku namanya Cinta, aku manggilnya Cici. Temanku namanya Budi, aku manggilnya Bud."], ["Cinta|partner||Cici", "Budi|friend||Bud"]),
    (["Cinta adalah pacarku dan Rina adalah teman kuliahku.", "Aku memanggilnya Cici."], ["Cinta|partner||", "Rina|classmate||"]),
    (["Cinta adalah pacarku.", "Aku juga punya kucing namanya Momo.", "Aku manggilnya Momomo."], ["Cinta|partner||"]),
    (["Aku punya pacar.", "Aku juga punya kucing.", "Namanya Momo."], []),
    (["Pacarku lagi baca buku, namanya Laskar Pelangi."], []),
    (["Pacarku lagi baca buku namanya Laskar Pelangi."], []),
    (["Pacarku punya adik namanya Rara"], []),
    (["Pacarku punya kucing namanya Momo"], []),
    (["Cinta adalah pacarku.", "Cinta punya adik namanya Rara, biasa dipanggil Ra."], ["Cinta|partner||"]),
    (["Cinta adalah pacarku.", "Dia punya adik namanya Rara."], ["Cinta|partner||"]),
    (["Cinta adalah pacarku.", "Aku biasa dipanggil Aris."], ["Cinta|partner||"]),
    (["Cinta adalah pacarku.", "Cinta biasa dipanggil Cici sama temen-temennya."], ["Cinta|partner|Cici|"]),
    (["Cinta adalah pacarku.", "Panggilannya Cici."], ["Cinta|partner|Cici|"]),
    (["Cinta adalah pacarku.", "Rina bukan pacarku, pacarku itu Cinta."], ["Cinta|partner||"]),
    (["Cinta adalah pacarku.", "Temannya Cinta bukan pacarku."], ["Cinta|partner||"]),
    (["Cinta adalah pacarku.", "Cinta Laura bukan pacarku."], ["Cinta|partner||"]),
    (["Cinta adalah pacarku.", "Cinta sekarang bukan pacarku lagi, kami cuma teman."], ["Cinta|friend||"]),
    (["Cinta adalah pacarku.", "Aku sama Cinta udah putus."], ["Cinta|ex_partner||"]),
    (["Cinta adalah pacarku.", "Dulu Cinta temanku."], ["Cinta|partner||"]),
    (["Raka itu sahabatku.", "Temenku Raka tadi ngajak futsal."], ["Raka|best_friend||"]),
    (["Cinta adalah pacarku.", "Cici itu temen kantorku.", "Cinta dan Cici itu orang yang sama."], ["Cinta|partner|Cici|"]),
    (["Cinta adalah pacarku.", "Cinta dan Cici itu orang yang sama."], ["Cinta|partner|Cici|"]),
    (["Laras adalah temanku.", "Laras itu aku panggil Lala.", "Panggilan Laras bukan Lala tapi Ara."], ["Laras|friend||Ara"]),
    (["Cinta adalah pacarku.", "Aku panggil dia Cici.", "Bukan Cici, panggilannya Caca."], ["Cinta|partner||Caca"]),
    (["Aku punya pacar namanya Cinta Dina Puspita, temen-temenku biasa manggil dia Cinta, aku manggilnya Cici."], [FULL]),
    (["Pacarku lagi sakit. Aku biasa manggil dia Cici."], ["Cici|partner||Cici"]),
    (["Cinta adalah pacarku.", "Temenku tadi ketawa soalnya aku manggil dia Cici."], ["Cinta|partner||Cici"]),
    (["Cinta adalah pacarku.", "Cici itu panggilan aku buat dia, temenku suka ketawa denger itu."], ["Cinta|partner||Cici"]),
    (["Budi biasa dipanggil Bud."], []),
    (["Aku punya teman namanya Budi. Nanti aku panggil Sari"], ["Budi|friend||"]),
    (["Aku biasa manggil dia Cici, Cinta itu pacarku."], ["Cinta|partner||Cici"]),
    (["Ibuku namanya Siti Aminah, tetangga biasa manggil beliau Bu Siti."], ["Siti Aminah|mother|Bu Siti|"]),
    (["Aku punya sahabat namanya Muhammad Rizky Ramadhan, biasa dipanggil Iky, kadang aku panggil dia Kiki."], ["Muhammad Rizky Ramadhan|best_friend|Iky|Kiki"]),
    (["Aku punya pacar namanya Cinta.", "Kami udah putus."], ["Cinta|partner||"]),
    (["Cinta itu pacarku. Dia biasa dipanggil Cinta sama orang, tapi aku manggilnya Cici. Nama panjangnya Cinta Dina Puspita."], [FULL]),
    (["Kalau aku punya pacar namanya Rara, aku bakal manggil dia Rere."], []),
    (["katanya Budi itu biasa dipanggil Bud"], []),
    (["Pacarku namanya Cinta Dina Puspita, biasa dipanggil Cinta, aku manggilnya Cici. Enaknya kasih kado apa ya?"], [FULL]),
    (["Aku punya pacar, orangnya lucu, namanya Cinta."], ["Cinta|partner||"]),
    (["Pacarku lagi sakit.", "Namanya Cinta Dina Puspita."], ["Cinta Dina Puspita|partner||"]),
    (["Cinta dulu temanku.", "Cinta dulu temanku, sekarang pacarku."], []),
    (["Cinta itu temanku.", "Cinta dulu temanku, sekarang dia pacarku."], ["Cinta|partner||"]),
    (["Aku punya temen namanya Budi.", "Aku manggil dia Bud.", "Temenku tadi telat."], ["Budi|friend||Bud"]),
    (["Aku punya temen namanya Budi.", "Pacarku lagi sakit.", "Aku biasa manggil dia Cici."], ["Budi|friend||", "Cici|partner||Cici"]),
    (["Aku dan Cinta udah bukan pacaran lagi"], []),
    (["Cinta adalah pacarku.", "Cinta biasa dipanggil Cici, tapi Rina, temen kampusku, manggil dia Cinci."], ["Cinta|partner|Cici|", "Rina|classmate||"]),
]


@pytest.mark.parametrize(("messages", "expected"), CONVERSATIONS, ids=lambda v: " / ".join(v)[:60])
def test_people_after_a_conversation(mm: MemoryManager, messages: list[str], expected: list[str]) -> None:
    _learn(mm, *messages)
    assert _people(mm) == sorted(expected)


# ----------------------------------------------------------------------
# Facts about a person
# ----------------------------------------------------------------------

# (messages, {name: facts})
FACT_CONVERSATIONS = [
    (["Cinta itu pacarku.", "Cinta suka kopi susu."], {"Cinta": ["suka kopi susu"]}),
    (["Cinta itu pacarku.", "Cinta tadi nelpon.", "Dia suka banget sama kucing."], {"Cinta": ["suka banget sama kucing"]}),
    (["Aku punya pacar namanya Cinta, orangnya pemalu."], {"Cinta": ["pemalu"]}),
    (["Aku punya pacar namanya Cinta Dina Puspita, dia kuliah di UGM."], {"Cinta Dina Puspita": ["kuliah di UGM"]}),
    (["Cinta itu pacarku.", "Pacarku suka seblak."], {"Cinta": ["suka seblak"]}),
    (["Cinta itu pacarku.", "Cinta suka kopi.", "Cinta suka kopi."], {"Cinta": ["suka kopi"]}),
    (["Cinta itu pacarku.", "Cinta suka kopi.", "Cinta udah nggak suka kopi lagi."], {"Cinta": ["udah nggak suka kopi"]}),
    (["Cinta itu pacarku.", "Temanku namanya Rina.", "Rina suka kopi, Cinta suka teh."], {"Cinta": ["suka teh"], "Rina": ["suka kopi"]}),
    (["Cinta itu pacarku.", "Temanku namanya Rina.", "Cinta sama Rina ketemu. Dia suka kopi."], {"Cinta": [], "Rina": []}),
    (["Budi suka kopi."], {}),
    (["Pacarku suka kopi."], {}),
    (["Cinta itu pacarku.", "Aku suka kopi."], {"Cinta": []}),
    (["Cinta itu pacarku.", "Kucingku namanya Momo. Dia suka ikan."], {"Cinta": []}),
    (["Cinta itu pacarku.", "Cinta umurnya 21.", "Ulang tahun Cinta tanggal 3 Mei."], {"Cinta": ["umurnya 21", "ulang tahunnya tanggal 3 Mei"]}),
    (["Cinta itu pacarku.", "Cinta umurnya 21.", "Cinta umurnya 22 tahun."], {"Cinta": ["umurnya 22 tahun"]}),
    (["Cinta itu pacarku.", "Nomor HP Cinta 081234567890.", "Cinta tinggal di Jalan Mawar No. 3"], {"Cinta": []}),
    (["Cinta itu pacarku.", "Cinta punya kucing namanya Momo.", "Dia suka ikan."], {"Cinta": ["punya kucing namanya Momo"]}),
    (["Cinta itu pacarku.", "Cinta punya adik namanya Rara.", "Dia masih sekolah di SMA 3."], {"Cinta": ["punya adik namanya Rara"]}),
    (["Cinta itu pacarku.", "Cinta bilang dia suka kopi."], {"Cinta": []}),
]


@pytest.mark.parametrize(("messages", "expected"), FACT_CONVERSATIONS, ids=lambda v: " / ".join(v)[:60])
def test_facts_after_a_conversation(mm: MemoryManager, messages: list[str], expected: dict[str, list[str]]) -> None:
    _learn(mm, *messages)
    _learn(mm, *messages)  # told twice, kept once
    people = mm.longitudinal.list_people(status="active")
    assert {p.canonical_name: list(p.relevant_context) for p in people} == expected


def test_taking_back_a_message_brings_the_earlier_fact_back(mm: MemoryManager) -> None:
    _learn(mm, "Cinta itu pacarku.", "Cinta suka kopi.", "Cinta nggak suka kopi.")
    assert list(_only(mm).relevant_context) == ["nggak suka kopi"]
    mm.longitudinal.take_back_about_people("r2")
    assert list(_only(mm).relevant_context) == ["suka kopi"]


def test_facts_reach_the_model_when_the_person_is_meant(mm: MemoryManager) -> None:
    _learn(mm, EXACT, "Cinta suka kopi susu.")
    retriever = MemoryRetriever(mm)
    assert "suka kopi susu" in retriever.retrieve("Kado apa ya buat pacarku?").context_block
    assert "suka kopi susu" not in retriever.retrieve("Aku mau bikin kopi").context_block


def test_merging_two_people_can_be_undone_with_their_facts(mm: MemoryManager) -> None:
    _learn(mm, "Cinta itu pacarku.", "Cinta suka teh.", "Cici itu temen kantorku.", "Cici hobi melukis.")
    ids = {p.canonical_name: p.person_id for p in mm.longitudinal.list_people(status="active")}
    _learn(mm, "Cinta dan Cici itu orang yang sama.", first_id=10)
    merged = _only(mm)
    assert set(merged.relevant_context) == {"suka teh", "hobi melukis"}
    other = next(i for i in ids.values() if i != merged.person_id)
    assert mm.longitudinal.unmerge_person(other)
    facts = {p.person_id: list(p.relevant_context) for p in mm.longitudinal.list_people(status="active")}
    assert facts == {ids["Cinta"]: ["suka teh"], ids["Cici"]: ["hobi melukis"]}


# ----------------------------------------------------------------------
# Stories
# ----------------------------------------------------------------------


def test_telling_who_somebody_is_makes_no_story(mm: MemoryManager) -> None:
    for i, message in enumerate((EXACT, "Cinta suka kopi susu.")):
        MemoryExtractor(mm).process_turn(
            user_message=message, assistant_response="Lucu!", source_request_id=f"r{i}"
        )
    assert mm.longitudinal.list_episodes() == []
    assert mm.longitudinal.list_episodes(person_id=_only(mm).person_id) == []


def test_an_event_is_linked_to_the_person_it_is_about(mm: MemoryManager) -> None:
    _learn(mm, EXACT)
    MemoryExtractor(mm).process_turn(
        user_message=(
            "Kemarin Cici sempat salah paham sama aku soal jadwal ketemu di kampus, aku agak kepikiran."
        ),
        assistant_response="Semoga cepat baikan.",
        source_request_id="story",
    )
    (story,) = mm.longitudinal.list_episodes(person_id=_only(mm).person_id)
    assert "jadwal" in story.summary


def test_a_story_from_before_the_person_was_known_is_linked_once(mm: MemoryManager) -> None:
    store = mm.longitudinal
    store.record_episode(
        topic="personal_story",
        summary="Aku punya pacar, namanya Cinta Dina Puspita, biasa dipanggil Cinta, namun aku punya "
        "panggilan kesayangan untuk dia yaitu Cici.",
    )
    store.record_episode(topic="personal_story", summary="Kemarin aku jatuh cinta sama kota Solo.")
    store.upsert_person(canonical_name="Cinta Dina Puspita", relationship_to_user="partner")
    people = PersonExtractor(mm)
    assert people.connect_stories() == 1
    assert people.connect_stories() == 0
    assert _people(mm) == ["Cinta Dina Puspita|partner|Cinta|Cici"]
    assert len(store.list_episodes(person_id=_only(mm).person_id)) == 1
    assert len(store.list_episodes()) == 2


# ----------------------------------------------------------------------
# The reply
# ----------------------------------------------------------------------

FULL_NAME = PersonBrief("Cinta Dina Puspita", "partner", ("Cinta",), "Cici")
NAME = PersonBrief("Cinta Dina Puspita", "partner")
COMMON = PersonBrief("Cinta Dina Puspita", "partner", ("Cinta",))
SHORT = PersonBrief("Rina", "friend")
BUDI = PersonBrief("Budi", "friend", ("Bud",))

# (people the reply is about, what the model wrote, what is shown)
REPLIES = [
    # the reply from the screenshot
    (FULL_NAME, "Wah, keren banget kalau kamu punya panggilan spesial kayak gitu buat Cici. Dia biasanya dipanggil apa sama orang lain?",
    "Wah, keren banget kalau kamu punya panggilan spesial kayak gitu buat Cici."),
    (FULL_NAME, "Lucu! Orang-orang manggil dia apa?", "Lucu!"),
    (FULL_NAME, "Kamu manggil dia apa?", ""),
    (FULL_NAME, "Wah manis banget. Kamu punya panggilan khusus buat dia?", "Wah manis banget."),
    (FULL_NAME, "Wah manis banget. Kamu punya panggilan khusus buat dia nggak?", "Wah manis banget."),
    (FULL_NAME, "Siapa nama pacarmu?", ""),
    (FULL_NAME, "Halo. Nama lengkapnya siapa?", "Halo."),
    (SHORT, "Halo. Nama lengkapnya siapa?", "Halo. Nama lengkapnya siapa?"),
    (SHORT, "Halo. Namanya siapa?", "Halo."),
    (NAME, "Seru! Dia biasanya dipanggil apa?", "Seru! Dia biasanya dipanggil apa?"),
    (NAME, "Seru! Kamu punya panggilan khusus buat dia?", "Seru! Kamu punya panggilan khusus buat dia?"),
    (COMMON, "Seru! Kamu punya panggilan khusus buat dia?", "Seru! Kamu punya panggilan khusus buat dia?"),
    (COMMON, "Seru! Kamu sendiri manggil dia apa?", "Seru! Kamu sendiri manggil dia apa?"),
    (COMMON, "Seru! Dia biasanya dipanggil apa?", "Seru!"),
    (COMMON, "Seru! Teman-temannya manggil dia apa?", "Seru!"),
    # new questions stay
    (FULL_NAME, "Manis banget! Udah lama pacaran?", "Manis banget! Udah lama pacaran?"),
    (FULL_NAME, "Kenapa kamu manggil dia Cici?", "Kenapa kamu manggil dia Cici?"),
    (FULL_NAME, "Gimana ceritanya kamu bisa manggil dia Cici?", "Gimana ceritanya kamu bisa manggil dia Cici?"),
    (FULL_NAME, "Dia suka nggak dipanggil Cici?", "Dia suka nggak dipanggil Cici?"),
    (FULL_NAME, "Dia manggil kamu apa?", "Dia manggil kamu apa?"),
    (FULL_NAME, "Terus dia punya panggilan khusus buat kamu juga?", "Terus dia punya panggilan khusus buat kamu juga?"),
    (FULL_NAME, "Kalian kenal di mana?", "Kalian kenal di mana?"),
    (FULL_NAME, "Pacarmu lagi di mana sekarang?", "Pacarmu lagi di mana sekarang?"),
    (FULL_NAME, "Gimana hubungan kalian sekarang?", "Gimana hubungan kalian sekarang?"),
    (FULL_NAME, "Apa yang paling kamu suka dari Cici?", "Apa yang paling kamu suka dari Cici?"),
    (FULL_NAME, "Apa arti panggilan itu buat dia?", "Apa arti panggilan itu buat dia?"),
    (FULL_NAME, "Boleh aku ikut manggil dia Cici?", "Boleh aku ikut manggil dia Cici?"),
    (FULL_NAME, "Cici suka makan apa?", "Cici suka makan apa?"),
    (FULL_NAME, "Nama kamu siapa?", "Nama kamu siapa?"),
    (FULL_NAME, "Kamu biasanya dipanggil apa?", "Kamu biasanya dipanggil apa?"),
    # repeating as a question
    (FULL_NAME, "Oooh, jadi nama lengkapnya Cinta Dina Puspita, biasanya dipanggil Cinta, dan kamu manggil dia Cici, ya? Lucu!",
    "Oooh, jadi nama lengkapnya Cinta Dina Puspita, biasanya dipanggil Cinta, dan kamu manggil dia Cici, ya. Lucu!"),
    (FULL_NAME, "Jadi Cici itu pacarmu?", "Jadi Cici itu pacarmu."),
    (FULL_NAME, "Jadi Cici itu temanmu?", ""),
    (FULL_NAME, "Cici itu siapa?", ""),
    (FULL_NAME, "Oh ya, Cici itu siapamu?", ""),
    (FULL_NAME, "Siapa itu Cici?", ""),
    (FULL_NAME, "Apa hubungan kalian?", ""),
    (FULL_NAME, "Dia pacarmu atau temanmu?", ""),
    (FULL_NAME, "Dia biasa dipanggil Cinta atau Dina?", ""),
    (PersonBrief("Cinta"), "Cinta itu siapa?", "Cinta itu siapa?"),
    # asking without a question mark
    (FULL_NAME, "Wah asik. Ceritain dong, dia biasanya dipanggil apa sama teman-temannya.", "Wah asik."),
    (FULL_NAME, "Aku penasaran dia biasanya dipanggil apa sama orang lain.", ""),
    (FULL_NAME, "Aku penasaran gimana kalian ketemu.", "Aku penasaran gimana kalian ketemu."),
    (FULL_NAME, "Ceritain dong tentang Cici.", "Ceritain dong tentang Cici."),
    # only the last thought asks
    (FULL_NAME, "Wah, Cici lucu banget panggilannya, terus orang lain biasanya manggil dia apa?", "Wah, Cici lucu banget panggilannya."),
    (FULL_NAME, "Keren banget panggilan itu dan dia biasanya dipanggil apa sama orang lain?", "Keren banget panggilan itu."),
    (FULL_NAME, "Ada panggilan lain buat dia?", ""),
    (COMMON, "Ada panggilan lain buat dia?", "Ada panggilan lain buat dia?"),
    (FULL_NAME, "Aku harus panggil dia apa?", ""),
    (FULL_NAME, "Wah keren.\n\nDia dipanggil apa biasanya?", "Wah keren."),
    ((FULL_NAME, SHORT), "Rina biasanya dipanggil apa?", "Rina biasanya dipanggil apa?"),
    ((FULL_NAME, SHORT), "Cinta biasanya dipanggil apa sama temannya?", ""),
    ((FULL_NAME, SHORT), "Dia biasanya dipanggil apa?", "Dia biasanya dipanggil apa?"),
    ((FULL_NAME, BUDI), "Mereka biasanya dipanggil apa?", ""),
    (FULL_NAME, "Nama yang cantik! Apa kabar kamu hari ini?", "Nama yang cantik! Apa kabar kamu hari ini?"),
    (FULL_NAME, "Siapa yang pertama kali nembak?", "Siapa yang pertama kali nembak?"),
    (FULL_NAME, "Apa dia tahu kamu manggil dia Cici?", "Apa dia tahu kamu manggil dia Cici?"),
    (FULL_NAME, "Dia tahu nggak kalau kamu punya panggilan itu?", "Dia tahu nggak kalau kamu punya panggilan itu?"),
    (FULL_NAME, "Kamu lagi sama dia sekarang?", "Kamu lagi sama dia sekarang?"),
]


@pytest.mark.parametrize(("people", "reply", "shown"), REPLIES, ids=lambda v: v if isinstance(v, str) else "")
def test_questions_with_a_known_answer_are_dropped(people: Any, reply: str, shown: str) -> None:
    people = people if isinstance(people, tuple) else (people,)
    assert drop_answered_questions(reply, people) == shown


@pytest.mark.parametrize(
    ("reply", "said", "shown"),
    [
        # what the model really wrote
        ("Jadi dia itu Cintadina Puspita, yang dipanggil Cinta.", "", "Jadi dia itu Cinta Dina Puspita, yang dipanggil Cinta."),
        ("Seru punya pasangan seperti Cintu.", "", "Seru punya pasangan seperti Cinta."),
        ("Aku tangkap: Cint Dina Puspita.", "", "Aku tangkap: Cinta Dina Puspita."),
        # other words and other people
        ("Aku lihat Cintya juga.", "Temanku Cintya ikut.", "Aku lihat Cintya juga."),
        ("Mungkin Cindy dan Dita tahu.", "", "Mungkin Cindy dan Dita tahu."),
        ("Kamu jatuh cinta, ya. Cintai dia.", "", "Kamu jatuh cinta, ya. Cintai dia."),
    ],
)
def test_names_are_spelled_as_stored(reply: str, said: str, shown: str) -> None:
    assert spell_names(reply, [FULL_NAME], said=said) == shown


def test_the_model_learns_who_uses_which_name(mm: MemoryManager) -> None:
    _learn(mm, EXACT)
    context = MemoryRetriever(mm).retrieve("Orang-orang manggil pacarku apa?").context_block
    assert 'Orang lain biasa memanggilnya "Cinta"' in context
    assert 'Pengguna punya panggilan sendiri untuknya: "Cici"' in context
    assert "Belum diketahui nama mana yang dia sendiri lebih suka" in context


@pytest.fixture()
def desk(qapp: QApplication, tmp_path: Path) -> Iterator[Desk]:
    d = Desk(qapp, tmp_path / "desk.db")
    yield d
    d.close()


def test_the_message_from_the_app_is_not_asked_about_again(desk: Desk) -> None:
    desk.backend.reply = ASKS_AGAIN
    reply = desk.say(EXACT)
    assert "?" not in reply and "Cici" in reply
    prompt = desk.prompt(0)
    guidance = prompt[prompt.index("ORANG YANG DICERITAKAN PENGGUNA") :]
    for known in ('"Cinta Dina Puspita"', 'memanggilnya "Cinta"', '"Cici"'):
        assert known in guidance
    _assert_is_cinta(desk.manager)


def test_three_messages_in_the_app_update_one_person(desk: Desk) -> None:
    for message in STAGED:
        desk.backend.reply = ASKS_AGAIN
        reply = desk.say(message)
    assert "?" not in reply
    _assert_is_cinta(desk.manager)


def test_a_reply_that_only_asks_again_is_replaced(desk: Desk) -> None:
    desk.backend.reply = "Dia biasanya dipanggil apa sama orang lain?"
    reply = desk.say(EXACT)
    assert len(desk.backend.requests) == 2  # the model got a second try
    assert "?" not in reply
    assert all(name in reply for name in ("Cinta Dina Puspita", "Cici"))


def test_the_person_is_stored_before_the_model_is_asked(desk: Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []
    generate = desk.backend.generate

    def look_then_generate(request: Any, **kwargs: Any) -> Any:
        seen.append(_people(desk.manager))
        return generate(request, **kwargs)

    monkeypatch.setattr(desk.backend, "generate", look_then_generate)
    desk.say(EXACT)
    assert seen[0] == ["Cinta Dina Puspita|partner|Cinta|Cici"]


def test_a_failed_reply_takes_the_message_back(desk: Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_request: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("server gone")

    monkeypatch.setattr(desk.backend, "generate", fail)
    desk.panel.submit_text(EXACT)
    desk.wait(desk.idle)
    assert _people(desk.manager) == []


def test_a_message_answered_without_the_model_is_learned_too(desk: Desk) -> None:
    desk.meet_cici()
    desk.say("Tadi kamu ngobrol sama siapa?")
    asked = len(desk.backend.requests)
    desk.say("Cici itu pacarku, orang-orang manggil dia Cinta.")
    assert len(desk.backend.requests) == asked
    (cici,) = [p for p in desk.manager.longitudinal.list_people(status="active")]
    assert cici.relationship_to_user == "partner" and {"Cici", "Cinta"} <= set(cici.all_names)


def test_what_somebody_else_tells_stays_out_of_the_owners_people(desk: Desk) -> None:
    desk.meet_cici()
    owner_people = _people(desk.manager)
    desk.say("Halo, ini Cici")
    assert not desk.sessions.speaker.is_owner
    desk.say("Aku punya pacar namanya Raka Mahendra, orang-orang manggil dia Raka.")
    desk.press_owner_button()
    assert desk.sessions.speaker.is_owner
    assert _people(desk.manager) == owner_people
    desk.say("Siapa itu Raka?")
    assert "Mahendra" not in desk.context_sent()


# ----------------------------------------------------------------------
# The memory window, also after the app was closed
# ----------------------------------------------------------------------


def _row(dialog: MemoryManagementDialog, row: int = 0) -> list[str]:
    table = dialog._people_table
    return [table.item(row, column).text() for column in range(table.columnCount())]


@pytest.mark.parametrize("messages", [(EXACT,), STAGED], ids=["one message", "three messages"])
def test_the_memory_window_after_a_restart(qapp: QApplication, tmp_path: Path, messages: tuple[str, ...]) -> None:
    path = tmp_path / "app.db"
    first = Desk(qapp, path)
    try:
        for message in messages:
            first.say(message)
    finally:
        first.close()
    stored = _rows(path, "memory_people", "relationship_records")

    second = Desk(qapp, path)
    try:
        second.wait(second.idle)
        assert _rows(path, "memory_people", "relationship_records") == stored
        dialog = MemoryManagementDialog(second.manager)
        assert dialog._people_table.rowCount() == 1
        row = _row(dialog)
        assert row[:4] == ["Cinta Dina Puspita", "Cici", "Cinta", "Pasangan / Pacar"]
        assert "OWNER_CONFIRMED" in row[4] and row[5] == "0 cerita"
        dialog.close()
    finally:
        second.close()


def test_the_window_shows_who_told_what(qapp: QApplication, mm: MemoryManager) -> None:
    _learn(mm, EXACT, "Cinta suka kopi susu.")
    dialog = MemoryManagementDialog(mm)
    dialog._people_table.selectRow(0)
    details = dialog._people_inspector.toPlainText()
    for part in ("SIAPA DIA", "FAKTA", "CERITA", "suka kopi susu", "Cici", "Sumber: owner"):
        assert part in details
    dialog.refresh_memories()
    assert dialog._people_inspector.toPlainText() == details  # the selection stays
    dialog.close()


def test_no_nickname_is_shown_as_none(qapp: QApplication, mm: MemoryManager) -> None:
    _learn(mm, STAGED[0])
    dialog = MemoryManagementDialog(mm)
    assert _row(dialog)[1:3] == ["-", "-"]
    dialog.close()


def test_the_edit_window_changes_facts(qapp: QApplication, mm: MemoryManager) -> None:
    _learn(mm, EXACT, "Cinta suka kopi susu.")
    person = _only(mm)
    editor = PersonEditDialog(person)
    assert editor.edited_facts == ["suka kopi susu"]
    mm.longitudinal.update_person(person.person_id, facts=["suka teh"])
    assert list(_only(mm).relevant_context) == ["suka teh"]
    _assert_is_cinta(mm)
    editor.close()


# ----------------------------------------------------------------------
# Audit regression guards: rollback, pause, spell_names, first-name facts
# ----------------------------------------------------------------------


def test_failed_inference_rolls_back_fact_only_turn(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk.say("Cinta adalah pacarku.")
    desk.say("Cinta suka teh.")
    assert list(_only(desk.manager).relevant_context) == ["suka teh"]

    def fail(_request: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("server gone")

    monkeypatch.setattr(desk.backend, "generate", fail)
    desk.panel.submit_text("Cinta suka kopi susu.")
    desk.wait(desk.idle)
    assert list(_only(desk.manager).relevant_context) == ["suka teh"]


def test_fact_only_turn_is_tracked_for_speaker_correction_retraction(desk: Desk) -> None:
    desk.say("Cinta adalah pacarku.")
    req_intro = desk.sessions._last_stored_request
    desk.say("Cinta suka kopi susu.")
    req_fact = desk.sessions._last_stored_request
    assert req_fact is not None and req_fact != req_intro
    assert list(_only(desk.manager).relevant_context) == ["suka kopi susu"]


def test_failed_inference_rolls_back_relationship_change_and_records(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk.say("Cinta adalah pacarku.")
    pid = _only(desk.manager).person_id
    before_recs = [(r.relationship, r.status) for r in SocialMemory(desk.manager).history(contact_id=pid)]
    assert before_recs == [("partner", RelationshipStatus.OWNER_CONFIRMED)]

    def fail(_request: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("server gone")

    monkeypatch.setattr(desk.backend, "generate", fail)
    desk.panel.submit_text("Cinta sekarang bukan pacarku lagi, kami cuma teman.")
    desk.wait(desk.idle)

    after_p = _only(desk.manager)
    assert after_p.relationship_to_user == "partner"
    assert after_p.relationship_status == "active"
    assert after_p.relationship_history == ()
    after_recs = [(r.relationship, r.status) for r in SocialMemory(desk.manager).history(contact_id=pid)]
    assert after_recs == [("partner", RelationshipStatus.OWNER_CONFIRMED)]


def test_failed_inference_on_alias_correction_restores_previous_alias(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk.say("Cinta adalah pacarku.")
    desk.say("Aku panggil dia Cici.")
    assert set(_only(desk.manager).all_names) == {"Cinta", "Cici"}
    assert _only(desk.manager).preferred_reference == "Cici"

    def fail(_request: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("server gone")

    monkeypatch.setattr(desk.backend, "generate", fail)
    desk.panel.submit_text("Bukan Cici, panggilannya Caca.")
    desk.wait(desk.idle)

    after_p = _only(desk.manager)
    assert set(after_p.all_names) == {"Cinta", "Cici"}
    assert after_p.preferred_reference == "Cici"


def test_paused_auto_memory_skips_startup_connect_stories(
    qapp: QApplication, tmp_path: Path
) -> None:
    db_path = tmp_path / "paused_startup.db"
    mm = _manager(db_path)
    mm.longitudinal.record_episode(
        topic="personal_story",
        summary="Aku punya pacar namanya Cinta Dina Puspita, biasa dipanggil Cinta, panggilan khusus Cici.",
    )
    mm.longitudinal.upsert_person(canonical_name="Cinta Dina Puspita", relationship_to_user="partner")
    mm.pause_auto_memory()

    desk = Desk(qapp, db_path)
    try:
        desk.wait(desk.idle)
        p = _only(desk.manager)
        assert p.preferred_reference is None
        assert p.aliases == ()
        assert desk.manager.longitudinal.list_episodes(person_id=p.person_id) == []
    finally:
        desk.close()


def test_spell_names_preserves_valid_indonesian_capitalised_words() -> None:
    assert spell_names("Kamu suka Masakan Cina juga ya?", [FULL_NAME]) == "Kamu suka Masakan Cina juga ya?"
    assert (
        spell_names("Itu melanggar Hak Cipta kalau dipakai tanpa izin.", [FULL_NAME])
        == "Itu melanggar Hak Cipta kalau dipakai tanpa izin."
    )


def test_facts_match_unambiguous_first_name_before_alias_exists_and_refuse_when_ambiguous(
    mm: MemoryManager,
) -> None:
    _learn(mm, "Aku punya pacar namanya Cinta Dina Puspita.", "Cinta suka kopi susu.")
    assert list(_only(mm).relevant_context) == ["suka kopi susu"]

    # Adding a second person sharing the same first name makes "Cinta" ambiguous -> refuses to guess!
    _learn(mm, "Teman kuliahku namanya Cinta Laura.", "Cinta suka seblak.", first_id=10)
    by_name = {p.canonical_name: list(p.relevant_context) for p in mm.longitudinal.list_people(status="active")}
    assert by_name == {"Cinta Dina Puspita": ["suka kopi susu"], "Cinta Laura": []}
