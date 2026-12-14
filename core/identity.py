"""What the model is told about the active speaker, and checks on what it answers (M5.6).

Everything here reads the speaker that ``core.speaker_identity`` already settled. It
builds the identity block of every prompt, answers questions about other people's
conversations without the model, and keeps a reply from greeting somebody by the
owner's name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from continual_learning.person_registry import Person, PersonRegistry
from continual_learning.social_memory import RelationshipState, RelationshipStatus, SocialMemory
from continual_learning.user_profiles import ActiveSpeaker, UserProfile, name_tokens
from core.relationships import of_owner


_NOTES_SHOWN = 5
_NOTE_CHARS = 140


def _safe_name(name: Optional[str]) -> str:
    """Names are typed by people, so keep them to one short line inside prompts."""
    return re.sub(r"\s+", " ", name or "").strip()[:60]


def describe_relationship(name: str, owner: str, state: RelationshipState) -> str:
    """How sure CASSANDRA may sound about what the speaker is to the owner.

    What the owner told about a contact is not mentioned: the speaker only says to be them.
    A contradiction is not mentioned either, because that would reveal the owner's side.
    """
    if state.verified and state.claim is None:
        return f"{name} adalah {of_owner(state.verified, owner)}. {owner} sudah memastikannya."
    if state.claim is not None and state.status is RelationshipStatus.SELF_CLAIMED:
        return (
            f"{name} bilang dia {of_owner(state.claim.relationship, owner)}, tetapi {owner} belum "
            "memastikannya. Anggap itu pengakuan: boleh disebut, jangan dinyatakan sebagai fakta. "
            f'Kalau {name} menanyakannya, jawab "kamu bilang kamu {of_owner(state.claim.relationship, owner)}".'
        )
    return (
        f"Hubungan {name} dengan {owner} belum dipastikan. Jangan menebaknya; kalau ditanya, "
        f"katakan bahwa kamu belum mendapat kepastian dari {owner}."
    )


def build_identity_block(
    speaker: ActiveSpeaker,
    owner_name: Optional[str],
    *,
    remembers: bool,
    relationship: Optional[RelationshipState] = None,
    told_before: Sequence[str] = (),
) -> str:
    """Render who is talking right now. ``remembers`` is False when nothing is stored.

    ``told_before`` are sentences this person said in earlier conversations.
    """
    name, owner = _safe_name(speaker.name), _safe_name(owner_name)
    rules: list[str] = []
    if speaker.is_owner:
        role = "pemilik perangkat"
        rules.append(f"Yang sedang bicara denganmu adalah {name or 'pemilik perangkat'}, pemilik perangkat ini.")
        rules.append(
            f"Peranmu: CASSANDRA adalah pendamping/asisten AI milik {name or 'pemilik perangkat'} "
            "(AI_COMPANION_OF), BUKAN pasangan romantis, pacar, atau anggota keluarga."
        )
        if not name:
            rules.append("Namanya belum diketahui; jangan menebaknya.")
    elif speaker.is_unknown:
        role = "belum dikenal"
        rules.append(
            "Yang sedang bicara denganmu BUKAN pemilik perangkat, dan namanya belum diketahui. "
            "Jangan menebak siapa dia."
        )
    else:
        role = "orang lain yang dikenali dari obrolan"
        rules.append(
            f'Yang sedang bicara denganmu adalah {name}, BUKAN pemilik perangkat. Sapa dia dengan "kamu"; '
            f"jangan membicarakan {name} seperti orang lain."
        )
    if not speaker.is_owner:
        rules.append(
            f"Peranmu: CASSANDRA adalah pendamping/asisten AI milik {owner or 'pemilik perangkat'}, "
            "BUKAN pasangan romantis siapa pun."
        )
    if not speaker.is_owner and owner:
        rules.append(f"Jangan memanggilnya {owner}, dan jangan menganggap kegiatan {owner} sebagai miliknya.")
    if relationship is not None and name and owner and not speaker.is_owner:
        rules.append(describe_relationship(name, owner, relationship))
    if not remembers:
        rules.append("Isi obrolan ini tidak disimpan; jangan berjanji akan mengingatnya di lain waktu.")
    rules += [
        f'Kata "aku", "saya", dan "gue" dalam pesan pengguna selalu berarti {name or "orang itu"}.',
        "Orang yang disebut dalam percakapan adalah pihak ketiga, bukan yang sedang bicara.",
        "Kamu hanya bisa melihat ingatan tentang obrolan dengan orang ini. Kamu tidak bisa "
        "melihat obrolan orang lain, jadi jangan mengarang isinya.",
    ]
    notes = [
        f"PERNAH DICERITAKAN {name.upper()} SENDIRI KEPADAMU (obrolan sebelumnya, bukan yang sekarang):",
        *(f'- "{sentence[:_NOTE_CHARS]}"' for sentence in told_before),
    ]
    return "\n".join(
        [
            "ACTIVE SPEAKER:",
            f"- Name: {name or '(belum diketahui)'}",
            f"- Role: {role}",
            "",
            "IDENTITY RULES:",
            *(f"- {rule}" for rule in rules),
            *(["", *notes] if told_before else []),
        ]
    )


def _most_relevant(told: Sequence[tuple[str, str]], message: str) -> tuple[str, ...]:
    """The few earlier sentences closest to the message, or else the latest, in order."""
    words = {w for w in re.findall(r"\w{4,}", message.lower())}
    ranked = sorted(
        range(len(told)),
        key=lambda i: (len(words & set(re.findall(r"\w{4,}", told[i][1].lower()))), i),
        reverse=True,
    )
    return tuple(dict.fromkeys(told[i][1] for i in sorted(ranked[:_NOTES_SHOWN])))


@dataclass(frozen=True)
class ActiveIdentity:
    """Who is talking during one operation, read once from the memory manager."""

    speaker: ActiveSpeaker
    profile: UserProfile  # the memory space in use
    owner: UserProfile
    relationship: Optional[RelationshipState] = None  # to the owner
    told_before: tuple[str, ...] = ()  # by a visitor who agreed to be remembered

    @classmethod
    def load(cls, memory_manager: Any, message: str = "") -> "ActiveIdentity":
        speaker, profile = memory_manager.active_speaker, memory_manager.active_profile
        return cls(
            speaker=speaker,
            profile=profile,
            owner=memory_manager.profiles.get_owner(),
            relationship=(
                SocialMemory(memory_manager).state(profile)
                if speaker.has_record and not speaker.is_owner
                else None
            ),
            told_before=(
                _most_relevant(memory_manager.profiles.told_before(profile.profile_id), message)
                if speaker.is_remembered and not speaker.is_owner and profile.persists_memory
                else ()
            ),
        )

    @property
    def prompt_block(self) -> str:
        return build_identity_block(
            self.speaker, self.owner.preferred_name,
            remembers=self.profile.persists_memory, relationship=self.relationship,
            told_before=self.told_before,
        )

    def clean_reply(
        self,
        reply: str,
        *,
        user_message: str = "",
        history: Optional[Sequence[dict[str, str]]] = None,
    ) -> str:
        said = [user_message, *(str(m.get("content", "")) for m in history or () if m.get("role") == "user")]
        return enforce_active_addressee(
            reply, self.speaker, self.owner.preferred_name, conversation_text=" ".join(said)
        )


# ----------------------------------------------------------------------
# "What did Cici tell you?"
# ----------------------------------------------------------------------

_TOLD_YOU_RE = re.compile(
    r"\b(?:cerita|curhat|bilang|ngomong|bicara|ngobrol|ngechat|chat|nanya|tanya)\w*"
    r"(?:\s+[\w']+){0,5}?\s+(?:ke|sama|ama|dengan|bareng)\s+(?:kamu|kmu|lu|lo|elu|cassandra)\b"
    r"|\b(?:cerita|bilang|ngomong|ngomongin)\w*\s+(?:apa|soal|tentang)\b.{0,40}\b(?:aku|saya|gue)\b",
    re.IGNORECASE,
)
_FIRST_PERSON_RE = re.compile(r"\b(?:aku|saya|gue|gw|gua|kita|kami)\b", re.IGNORECASE)


def find_asked_about_person(user_message: str, memory_manager: Any) -> Optional[Person]:
    """Somebody else whose conversations with CASSANDRA the speaker asks about."""
    words = name_tokens(user_message)
    speaker = memory_manager.active_speaker
    for person in PersonRegistry(memory_manager).people():
        if (
            person.profile is None
            or person.profile.profile_id == speaker.profile_id
            or not words & name_tokens(*person.names)
        ):
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", user_message):
            told = _TOLD_YOU_RE.search(sentence)
            if (
                told is not None
                and ("?" in sentence or re.search(r"\bapa\b", sentence, re.IGNORECASE))
                and not _FIRST_PERSON_RE.search(sentence, 0, told.start())
            ):
                return person
    return None


def other_person_privacy_reply(person: Person, speaker: ActiveSpeaker, owner_name: Optional[str]) -> str:
    """For callers without the desktop app, which answers the owner from the visit log."""
    name, owner = _safe_name(person.name), _safe_name(owner_name) or "pemilik perangkat"
    if speaker.is_owner:
        return (
            f"Obrolan dengan {name} bisa kuceritakan di aplikasi setelah kamu menekan tombol "
            f'"Ini {owner}", atau lihat lewat tombol "Memori", lalu "Orang yang dikenal".'
        )
    if person.is_owner:
        return f"Obrolanku dengan {name} tidak kuceritakan ke orang lain."
    return f"Obrolanku dengan {name} hanya kuceritakan ke {owner}, pemilik perangkat ini."


# ----------------------------------------------------------------------
# Vault data
# ----------------------------------------------------------------------


def sensitive_data_reply(speaker: ActiveSpeaker) -> str:
    """Why a stored address is not read out to somebody recognised only by name."""
    if speaker.is_owner:
        return (
            f'Alamatmu tersimpan terenkripsi. Tekan tombol "Ini {_safe_name(speaker.name)}" di bagian '
            "atas dulu, setelah itu bisa kubacakan di sini."
        )
    return (
        "Alamat yang tersimpan terenkripsi tidak kubacakan di obrolan, karena aku hanya "
        "mengenalimu dari nama yang diketik."
    )


# ----------------------------------------------------------------------
# Reply guard
# ----------------------------------------------------------------------

_SALUTATION = (
    r"(?:hai|halo|hi|hello|hey|hei|selamat\s+(?:pagi|siang|sore|malam|datang(?:\s+kembali)?)|"
    r"makasih|terima\s+kasih|oke|ok|iya|siap|nah|wah|yuk|maaf)"
)


def enforce_active_addressee(
    reply: str, speaker: ActiveSpeaker, owner_name: Optional[str], *, conversation_text: str = ""
) -> str:
    """Correct a reply that addresses somebody else by the owner's name.

    Only vocative uses are changed. A trailing ", Aris." can also refer to a person the
    speaker talked about, so it is left alone when the conversation mentions that name.
    """
    if speaker.is_owner or not owner_name:
        return reply
    owner_token = re.escape(_safe_name(owner_name))
    name = _safe_name(speaker.name)

    text = re.sub(
        rf"(?im)(^|[.!?]\s+)({_SALUTATION})(\s*,)?\s+(?:(?:kak|bang|mas|mbak)\s+)?{owner_token}\b",
        lambda m: f"{m.group(1)}{m.group(2)}{(m.group(3) or '') + ' ' + name if name else ''}",
        reply,
    )
    if not re.search(rf"\b{owner_token}\b", conversation_text, re.IGNORECASE):
        text = re.sub(
            rf"(?i),\s+{owner_token}(?=\s*[.!?~,]|\s*$)", f", {name}" if name else "", text
        )
        text = re.sub(
            rf"(?im)^{owner_token}\s*,\s*(\w)",
            lambda m: f"{name}, {m.group(1)}" if name else m.group(1).upper(),
            text,
        )
    return text
