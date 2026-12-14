"""Recognising who is typing, from text alone (M5.6)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import pytest

from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.person_registry import PersonRegistry
from core.identity_signals import (
    IDENTITY_CAPABILITIES,
    CapabilityStatus,
    IdentityEvidence,
    IdentitySignal,
    IdentityState,
    Modality,
    fuse_identity_signals,
)
from core.speaker_identity import ActiveSpeakerContext, read_identity_claim

INTRODUCED, NAME_ONLY = IdentityEvidence.SELF_INTRODUCTION, IdentityEvidence.NAME_ONLY
HANDOVER = IdentityEvidence.HANDOVER


def _claim(text: str):  # type: ignore[no-untyped-def]
    known = {"cici", "aris", "nabila", "sayang"}
    return read_identity_claim(text, own_names=["Aris"], knows=lambda n: n.split()[0].lower() in known)


@pytest.mark.parametrize(
    ("text", "name", "evidence", "corrects"),
    [
        ("Aku Cici", "Cici", INTRODUCED, False),
        ("halo aku cici", "Cici", INTRODUCED, False),
        ("Aku ini Cici, temannya Aris", "Cici", INTRODUCED, False),
        ("Cassandra, aku Cici. Aku mau cerita", "Cici", INTRODUCED, False),
        ("aku Cici mau curhat", "Cici", INTRODUCED, False),
        ("sekarang Cici yang ngetik", "Cici", INTRODUCED, False),
        ("namaku Rara", "Rara", INTRODUCED, False),
        ("Halo, aku Rara", "Rara", NAME_ONLY, False),
        ("Ini Rara", "Rara", NAME_ONLY, False),
        ("Halo, aku Cici Dina Puspita, pacarnya Aris", "Cici Dina Puspita", INTRODUCED, False),
        ("Aku Rara Lestari", "Rara Lestari", NAME_ONLY, False),
        ("Bukan, ini aku Aris", "Aris", INTRODUCED, True),
        ("bukan Aris, aku Cici", "Cici", INTRODUCED, True),
        ("eh salah, ini Cici", "Cici", INTRODUCED, True),
        ("aku bukan Aris", None, IdentityEvidence.NONE, True),
        ("Cici mau ngobrol sama kamu", "Cici", HANDOVER, False),
        ("gantian Cici ya", "Cici", HANDOVER, False),
        ("temanku mau ngobrol sama kamu", None, HANDOVER, False),
    ],
)
def test_claims_about_who_is_typing(
    text: str, name: Optional[str], evidence: IdentityEvidence, corrects: bool
) -> None:
    claim = _claim(text)
    assert claim is not None
    assert (claim.name, claim.evidence, claim.corrects) == (name, evidence, corrects)


@pytest.mark.parametrize(
    "text",
    [
        "Cici kemarin sakit", "aku sayang Cici", "aku dan Cici pergi", "aku lagi sama Cici",
        "Aku temannya Cici", "ini soal Cici", "Ini tentang Cici, dia sakit", 'Cici bilang "aku Cici"',
        "kalau aku Cici, aku bakal marah", "besok Cici mau ngobrol sama kamu", "Aku Cici?",
        "Aku capek", "Aku juga", "aku lapar nih", "aku sayang kamu", "Aku mahasiswa UDINUS",
        "Ini penting", "panggil aku Bos",
    ],
)  # fmt: skip
def test_mentioning_somebody_is_not_a_claim(text: str) -> None:
    assert _claim(text) is None


@pytest.fixture()
def manager(tmp_path: Path) -> Iterator[MemoryManager]:
    m = MemoryManager(tmp_path / "people.db")
    owner = m.profiles.get_owner()
    m.rename_profile(owner.profile_id, "Aris", actor=owner)
    yield m


def _context(manager: MemoryManager) -> ActiveSpeakerContext:
    return ActiveSpeakerContext(PersonRegistry(manager))


def test_the_owner_is_the_default_speaker(manager: MemoryManager) -> None:
    speaker = _context(manager).speaker
    assert speaker.is_owner and speaker.name == "Aris"
    assert speaker.state is IdentityState.IDENTIFIED and speaker.confidence == 1.0


def test_an_uncertain_name_is_checked_once_and_the_answer_is_remembered(manager: MemoryManager) -> None:
    context = _context(manager)
    asked = context.handle("Ini Rara")
    assert asked.reply == "Ini Rara yang sedang ngobrol denganku, ya?"
    assert context.speaker.is_owner, "nothing changes before the answer"
    denied = context.handle("bukan")
    assert denied.speaker.is_owner and denied.reply is None
    assert context.handle("Ini Rara").reply is None, "the same wrong guess is not repeated"


def test_the_waiting_message_goes_to_the_person_who_wrote_it(manager: MemoryManager) -> None:
    context = _context(manager)
    assert context.handle("Halo, aku Rara").reply is not None
    answered = context.handle("iya")
    assert (answered.speaker.name, answered.message) == ("Rara", "Halo, aku Rara")
    assert answered.takes_held_message and not answered.speaker.is_remembered


def test_denying_the_name_leaves_the_speaker_unknown(manager: MemoryManager) -> None:
    context = _context(manager)
    decision = context.handle("aku bukan Aris")
    assert context.speaker.is_unknown and context.speaker.name is None
    assert "siapa" in (decision.reply or "")
    assert not context.speaker.permissions.sensitive_records


def test_recognition_by_name_never_grants_device_rights(manager: MemoryManager) -> None:
    context = _context(manager)
    context.handle("namaku Cici")
    assert context.speaker.name == "Cici" and not context.speaker.permissions.administer
    back = context.handle("aku Aris").speaker
    assert back.is_owner and not back.permissions.administer and not back.permissions.sensitive_records
    confirmed = context.confirm_owner()
    assert confirmed.permissions.administer and confirmed.permissions.sensitive_records


def test_the_registry_lists_people_without_creating_accounts(manager: MemoryManager) -> None:
    registry = PersonRegistry(manager)
    owner = manager.profiles.get_owner()
    with manager.profile_context.bound(owner.profile_id):
        manager.longitudinal.upsert_person(canonical_name="Cici", relationship_to_user="friend")
    cici = registry.find("cici")
    assert [(p.name, p.relationship, p.has_space) for p in cici] == [("Cici", "friend", False)]
    assert [p.profile_type for p in manager.profiles.list_profiles()] == ["owner"]
    assert registry.find("Budi") == [], "an unfamiliar name is not invented"

    context = _context(manager)
    assert "Apa benar itu kamu?" in (context.handle("Aku Cici").reply or "")
    context.handle("iya")
    context.remember_speaker()
    (cici,) = registry.find("Cici")
    assert cici.has_space and cici.relationship == "friend", "one person, not a second entry"
    assert registry.owner().name == "Aris"


# ----------------------------------------------------------------------
# Combining sources
# ----------------------------------------------------------------------


def _signal(person: str, confidence: float, modality: Modality = Modality.TEXT, **kw: bool) -> IdentitySignal:
    return IdentitySignal(modality, person, confidence, **kw)


@pytest.mark.parametrize(
    ("signals", "state", "person"),
    [
        ([], IdentityState.UNKNOWN, None),
        ([_signal("cici", 0.3)], IdentityState.UNKNOWN, None),
        ([_signal("cici", 0.6)], IdentityState.PROBABLE, "cici"),
        ([_signal("cici", 0.6), _signal("cici", 0.6)], IdentityState.IDENTIFIED, "cici"),
        ([_signal("cici", 0.85), _signal("aris", 0.8)], IdentityState.CONFLICTING, None),
        ([_signal("aris", 0.6), _signal("cici", 0.9, Modality.VOICE)], IdentityState.IDENTIFIED, "cici"),
        ([_signal("cici", 0.9, Modality.FACE, consented=False)], IdentityState.UNKNOWN, None),
    ],
)
def test_signals_are_combined_without_forcing_an_answer(
    signals: list[IdentitySignal], state: IdentityState, person: Optional[str]
) -> None:
    fused = fuse_identity_signals(signals)
    assert (fused.state, fused.person) == (state, person)


def test_only_text_is_claimed_to_work() -> None:
    available = {k for k, v in IDENTITY_CAPABILITIES.items() if v is CapabilityStatus.AVAILABLE}
    assert available == {"text"}


def test_no_code_opens_a_camera_microphone_or_screen() -> None:
    repo = Path(__file__).resolve().parent.parent
    capture = (
        "QtMultimedia", "QAudioSource", "QCamera", "cv2", "sounddevice", "pyaudio",
        "ImageGrab", "grabWindow", "mss",
    )  # fmt: skip
    for folder in ("core", "desktop", "continual_learning", "rag"):
        for path in (repo / folder).rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            imports = [line for line in source.splitlines() if line.strip().startswith(("import ", "from "))]
            assert not [w for w in capture for line in imports if w in line.split()], path
            assert "grabWindow(" not in source and "QCamera(" not in source, path
