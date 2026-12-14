"""Evidence about who is talking, and how several pieces of it are combined (M5.6).

Text is the only source in use. The protocols at the bottom describe what a microphone,
a camera, or a screen reader would have to provide later. None of them is implemented:
nothing in CASSANDRA opens a microphone, a camera, or the screen.

Recognising a person is not the same as authorising them. Permissions are decided in
``continual_learning.user_profiles.SpeakerPermissions``, never here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Protocol, Sequence, runtime_checkable


class IdentityState(str, Enum):
    IDENTIFIED = "identified"
    PROBABLE = "probable"
    UNKNOWN = "unknown"
    CONFLICTING = "conflicting"


class Modality(str, Enum):
    TEXT = "text"
    VOICE = "voice"
    FACE = "face"


class IdentityEvidence(str, Enum):
    """What the current belief about the speaker rests on."""

    NONE = "none"
    LAUNCH = "launch"  # the app opens as its owner
    DEVICE_CONFIRMATION = "device_confirmation"  # the owner pressed their button
    CONFIRMED_IN_CHAT = "confirmed_in_chat"  # answered "iya" to "Ini Cici, ya?"
    SELF_INTRODUCTION = "self_introduction"  # "namaku Cici", "aku Cici"
    HANDOVER = "handover"  # someone else announced them
    NAME_ONLY = "name_only"  # an unfamiliar name in a short greeting


EVIDENCE_CONFIDENCE: dict[IdentityEvidence, float] = {
    IdentityEvidence.NONE: 0.0,
    IdentityEvidence.LAUNCH: 1.0,
    IdentityEvidence.DEVICE_CONFIRMATION: 0.95,
    IdentityEvidence.CONFIRMED_IN_CHAT: 0.9,
    IdentityEvidence.SELF_INTRODUCTION: 0.85,
    IdentityEvidence.HANDOVER: 0.6,
    IdentityEvidence.NAME_ONLY: 0.5,
}

IDENTIFIED_AT = 0.8
PROBABLE_AT = 0.5
CONFLICT_MARGIN = 0.25


@dataclass(frozen=True)
class IdentitySignal:
    """One hint that ``person`` is the one talking."""

    modality: Modality
    person: str  # comparable key: a profile id, or a lowercase name
    confidence: float
    consented: bool = True  # voice and face count only for people who enrolled


@dataclass(frozen=True)
class FusedIdentity:
    state: IdentityState
    person: Optional[str]
    confidence: float
    candidates: tuple[str, ...] = ()


def fuse_identity_signals(signals: Sequence[IdentitySignal]) -> FusedIdentity:
    """Combine signals without ever forcing a single answer.

    Independent signals for the same person strengthen each other. Two people with
    similar support are reported as a conflict, so the caller has to ask.
    """
    doubt: dict[str, float] = {}
    for signal in signals:
        if signal.modality is not Modality.TEXT and not signal.consented:
            continue
        confidence = max(0.0, min(1.0, float(signal.confidence)))
        doubt[signal.person] = doubt.get(signal.person, 1.0) * (1.0 - confidence)
    ranked = sorted(((1.0 - d, person) for person, d in doubt.items()), reverse=True)
    plausible = [(c, p) for c, p in ranked if c >= PROBABLE_AT]
    if not plausible:
        return FusedIdentity(IdentityState.UNKNOWN, None, ranked[0][0] if ranked else 0.0)
    best, person = plausible[0]
    if len(plausible) > 1 and best - plausible[1][0] < CONFLICT_MARGIN:
        return FusedIdentity(
            IdentityState.CONFLICTING, None, best, tuple(p for _, p in plausible)
        )
    state = IdentityState.IDENTIFIED if best >= IDENTIFIED_AT else IdentityState.PROBABLE
    return FusedIdentity(state, person, best, (person,))


# ----------------------------------------------------------------------
# Future sources: contracts only
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class CaptureStatus:
    """What a capture device is doing, so the window can always show it."""

    active: bool
    description: str


class CaptureSource(Protocol):
    """A microphone or camera. It may run only while its status is visible to the user."""

    @property
    def status(self) -> CaptureStatus: ...

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def read(self) -> bytes: ...


@runtime_checkable
class BiometricIdentifier(Protocol):
    """Local speaker or face recognition.

    Enrollment needs the person's consent, happens on this device, and can be removed by
    them or by the owner. ``identify`` returns no signal for somebody it does not know.
    """

    modality: Modality

    def enroll(self, person: str, samples: Sequence[bytes], *, consent: bool) -> None: ...

    def forget(self, person: str) -> None: ...

    def identify(self, sample: bytes) -> Optional[IdentitySignal]: ...


@dataclass(frozen=True)
class ScreenContext:
    """What is visible on screen.

    Deliberately not an ``IdentitySignal``: an open account or document says nothing
    about who is sitting in front of the device.
    """

    active_window: str
    visible_text: str = ""


class ScreenContextSource(Protocol):
    """Reads the screen only when the user asks for it."""

    def capture(self, *, requested_by_user: bool) -> Optional[ScreenContext]: ...


class CapabilityStatus(str, Enum):
    AVAILABLE = "available"
    NOT_IMPLEMENTED = "not_implemented"


IDENTITY_CAPABILITIES: dict[str, CapabilityStatus] = {
    "text": CapabilityStatus.AVAILABLE,
    "voice": CapabilityStatus.NOT_IMPLEMENTED,
    "camera": CapabilityStatus.NOT_IMPLEMENTED,
    "screen": CapabilityStatus.NOT_IMPLEMENTED,
}
