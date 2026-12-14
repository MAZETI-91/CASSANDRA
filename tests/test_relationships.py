"""Reading who somebody is to the owner, from both sides (M5.6.2)."""

from __future__ import annotations

from typing import Optional

import pytest

from core.relationships import OwnerStatement, read_claim, read_owner_statement


@pytest.mark.parametrize(
    ("text", "relationship", "denied"),
    [
        ("Aku pacarnya Aris", "partner", False),
        ("aku Cici, pacarnya aris", "partner", False),
        ("Halo, aku Cici pacarnya Aris", "partner", False),
        ("Aku ini Cinta Dina Puspita, pacar Aris", "partner", False),
        ("saya teman kuliah Aris", "classmate", False),
        ("aku temennya Aris", "friend", False),
        ("Aris itu kakakku", "sibling", False),
        ("Aris dosenku", "other", False),
        ("aku sama Aris udah pacaran", "partner", False),
        ("Aku sama Aris sekantor", "colleague", False),
        ("aku bukan pacarnya Aris", "partner", True),
        ("Aku tetangganya Aris", "acquaintance", False),
    ],
)
def test_claims_about_the_owner(text: str, relationship: str, denied: bool) -> None:
    claim = read_claim(text, owner_names=["Aris"])
    assert claim is not None and (claim.relationship, claim.denied) == (relationship, denied)


@pytest.mark.parametrize(
    "text",
    [
        "Aku pacarnya Budi", "Pacarnya Aris siapa?", "aku pacarnya Aris?", "kalau aku pacarnya Aris",
        "aku pengen jadi pacarnya Aris", "katanya aku pacarnya Aris", "Aku ketemu teman Aris",
        "Temannya Aris baik", 'Dia bilang "aku pacarnya Aris"', "Aku suka sama Aris",
    ],
)  # fmt: skip
def test_other_sentences_are_no_claims(text: str) -> None:
    assert read_claim(text, owner_names=["Aris"]) is None


@pytest.mark.parametrize(
    ("text", "relationship", "denied", "ended"),
    [
        ("Iya, benar. Cici itu pacarku.", "partner", None, False),
        ("iya, Cici memang pacar aku", "partner", None, False),
        ("Cici teman kuliahku", "classmate", None, False),
        ("dia temanku", "friend", None, False),
        ("Cuma teman", "friend", None, False),
        ("Aku pacarnya Cici", "partner", None, False),
        (
            "Dia memang Cinta, tapi sekarang bukan pacarku lagi. Kami hanya teman.",
            "friend", "partner", True,
        ),
        ("Cici bukan pacarku", None, "partner", False),
        ("bukan pacarku, cuma temen kampus", "classmate", "partner", False),
        ("Aku sama Cici udah putus", None, "partner", True),
        ("Kami cuma teman kerja kok", "colleague", None, False),
    ],
)  # fmt: skip
def test_what_the_owner_says_about_somebody(
    text: str, relationship: Optional[str], denied: Optional[str], ended: bool
) -> None:
    found = read_owner_statement(text, names=["Cici", "Cinta"], subject_is_clear=True)
    assert found == OwnerStatement(relationship, denied, ended)


@pytest.mark.parametrize(
    "text",
    [
        "Cici itu pacarku?", "Kalau Cici pacarku gimana", "Budi itu temanku", "Cici lagi sakit",
        "Pacarku lagi sibuk", "Kami makan bareng teman", "Cici ketemu temanku",
    ],
)  # fmt: skip
def test_other_owner_sentences_say_nothing(text: str) -> None:
    assert read_owner_statement(text, names=["Cici"]) is None
