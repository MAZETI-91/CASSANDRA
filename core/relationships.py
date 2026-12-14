"""Reads statements about who somebody is to the owner (M5.6.2).

Two readers, because the two sides speak differently: ``read_claim`` for somebody who
talks about themself ("aku pacarnya Aris"), and ``read_owner_statement`` for the owner
who talks about somebody else ("Cici itu pacarku", "kami cuma teman"). Both prefer
finding nothing over guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence

# Longer phrases first: "teman kampus" is not just "teman"
_WORDS: tuple[tuple[str, str], ...] = (
    (r"mantan(?:\s+(?:pacar|istri|suami))?", "ex_partner"),
    (r"(?:teman|temen)\s+(?:kuliah|kampus|sekelas|kelas|sekolah|seangkatan|sejurusan)", "classmate"),
    (r"(?:teman|temen|rekan)\s+(?:kerja|kantor|sekantor|setim)|rekan|atasan|bos", "colleague"),
    (r"pacar|kekasih|tunangan|istri|suami|pasangan|calon\s+(?:istri|suami)", "partner"),
    (r"sahabat|bestie", "best_friend"),
    (r"teman|temen|kawan", "friend"),
    (r"ibu|mama|mamah|bunda|umi", "mother"),
    (r"ayah|bapak|papa|abi", "father"),
    (r"orang\s*tua|ortu", "parent"),
    (r"kakak|abang|adik|adek|saudara|saudari|kembaran", "sibling"),
    (r"keluarga|sepupu|om|tante|paman|bibi|nenek|kakek|keponakan|ponakan|anak|menantu|mertua|ipar", "family"),
    (r"dosen|guru", "lecturer"),
    (r"mentor|pembimbing", "mentor"),
    (r"kenalan|tetangga", "acquaintance"),
)
RELATION_WORDS = "|".join(pattern for pattern, _ in _WORDS)

# "Aris itu kakakku" makes the speaker the other half of the pair
_INVERSE = {
    "mother": "family", "father": "family", "parent": "family",
    "lecturer": "other", "mentor": "other",
}

_SECOND_PERSON = {
    "partner": "pacarmu", "ex_partner": "mantanmu", "mother": "ibumu", "father": "ayahmu",
    "parent": "orang tuamu", "sibling": "saudaramu", "family": "keluargamu",
    "best_friend": "sahabatmu", "friend": "temanmu", "classmate": "teman kampusmu",
    "colleague": "rekan kerjamu", "lecturer": "dosenmu", "mentor": "mentormu",
    "acquaintance": "kenalanmu", "other": "orang yang kamu kenal",
}
_THIRD_PERSON = {
    "partner": "pacar", "ex_partner": "mantan", "mother": "ibu", "father": "ayah",
    "parent": "orang tua", "sibling": "saudara", "family": "keluarga", "best_friend": "sahabat",
    "friend": "teman", "classmate": "teman kampus", "colleague": "rekan kerja",
    "lecturer": "dosen", "mentor": "mentor", "acquaintance": "kenalan", "other": "kenalan",
}


def yours(relationship: Optional[str]) -> str:
    """"partner" as the owner hears it: "pacarmu"."""
    return _SECOND_PERSON.get(relationship or "", "orang yang kamu kenal")


def of_owner(relationship: Optional[str], owner: str) -> str:
    """"partner" as anybody else hears it: "pacar Aris"."""
    return f"{_THIRD_PERSON.get(relationship or '', 'kenalan')} {owner}"


def relation_type(words: str) -> Optional[str]:
    cleaned = re.sub(r"\s+", " ", words.strip().lower())
    return next((kind for pattern, kind in _WORDS if re.fullmatch(pattern, cleaned)), None)


_ME = r"(?:aku|saya|gue|gw|gua)"
_FILLER = r"(?:(?:ini|itu|tuh|adalah|emang|memang|sebenarnya|sebenernya|kan|tu|sih|ya|udah|sudah|masih|baru|dulu)\s+)*"
_NOT = r"(?:bukan|nggak|gak|ga|tidak|belum)"
_UNREAL_RE = re.compile(
    r"\b(?:kalau|kalo|seandainya|andai|andaikan|misalnya|pura-pura|seolah|seakan|semoga|pengen|pengin|"
    r"ingin|mau\s+jadi|katanya|kata\s+\w+|dibilang|dikira|disangka|dianggap|bilang|calon\s+pacar)\b",
    re.IGNORECASE,
)
_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]*")


def _statements(text: str) -> list[str]:
    """Sentences that state something, without questions and what-ifs."""
    return [
        s.strip()
        for s in _SENTENCE_RE.findall(re.sub(r"[\"“”][^\"“”]*[\"“”]", " ", text))
        if not s.rstrip().endswith("?") and not _UNREAL_RE.search(s)
    ]


def _any_of(names: Sequence[str]) -> str:
    return "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) or r"(?!)"


# ----------------------------------------------------------------------
# Somebody about themself
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class RelationshipClaim:
    relationship: str
    denied: bool = False  # "aku bukan pacarnya Aris"
    statement: str = ""


def read_claim(text: str, *, owner_names: Sequence[str]) -> Optional[RelationshipClaim]:
    """What somebody says they are to the owner, when they name the owner."""
    owner = rf"(?:si\s+|kak\s+|mas\s+|bang\s+|mbak\s+)?(?:{_any_of(owner_names)})\b"
    if not owner_names:
        return None
    patterns = (
        # "aku (Cici,) pacarnya Aris", "aku dan Cici" must not match
        rf"\b{_ME}\s+(?:(?!(?:dan|sama|sayang|suka)\b)[\w'\-]+(?:\s+[\w'\-]+){{0,3}}?\s*,\s*|(?-i:[A-Z][\w'\-]+)\s+)?"
        rf"{_FILLER}(?P<not>{_NOT}\s+)?{_FILLER}(?P<rel>{RELATION_WORDS})(?:nya|\s+dari)?\s+{owner}",
        rf"^\s*(?P<not>{_NOT}\s+)?(?P<rel>{RELATION_WORDS})nya\s+{owner}\s*(?:$|[.,!])",
    )
    inverse = (
        rf"\b{owner}\s+{_FILLER}(?P<not>{_NOT}\s+)?(?P<rel>{RELATION_WORDS})(?:ku|\s+{_ME})\b",
    )
    together = (
        rf"\b{_ME}\s+(?:sama|dan|dengan|ama)\s+{owner}\s+{_FILLER}(?P<not>{_NOT}\s+)?{_FILLER}"
        r"(?P<verb>pacaran|tunangan|nikah|menikah|sahabatan|temenan|temanan|berteman|putus|"
        r"sekantor|sekelas|sekampus|saudaraan|bersaudara)\b",
    )
    for sentence in _statements(text):
        for pattern in patterns:
            match = re.search(pattern, sentence, re.IGNORECASE)
            if match is not None and (kind := relation_type(match.group("rel"))):
                return RelationshipClaim(kind, bool(match.group("not")), sentence)
        for pattern in inverse:
            match = re.search(pattern, sentence, re.IGNORECASE)
            if match is not None and (kind := relation_type(match.group("rel"))):
                return RelationshipClaim(_INVERSE.get(kind, kind), bool(match.group("not")), sentence)
        for pattern in together:
            match = re.search(pattern, sentence, re.IGNORECASE)
            if match is not None:
                return RelationshipClaim(
                    _TOGETHER[match.group("verb").lower()], bool(match.group("not")), sentence
                )
    return None


_TOGETHER = {
    "pacaran": "partner", "tunangan": "partner", "nikah": "partner", "menikah": "partner",
    "sahabatan": "best_friend", "temenan": "friend", "temanan": "friend", "berteman": "friend",
    "teman": "friend", "temen": "friend", "putus": "ex_partner", "sekantor": "colleague",
    "sekelas": "classmate", "sekampus": "classmate", "saudaraan": "sibling", "bersaudara": "sibling",
    "sahabat": "best_friend", "saudara": "sibling", "kenalan": "acquaintance",
}


# ----------------------------------------------------------------------
# The owner about somebody else
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class OwnerStatement:
    """``relationship`` holds now. ``denied`` does not, and did before when ``ended``."""

    relationship: Optional[str] = None
    denied: Optional[str] = None
    ended: bool = False


_MINE = rf"(?P<rel>{RELATION_WORDS})(?:ku|\s+{_ME})\b"
_NO_LONGER_RE = re.compile(
    rf"\b(?:{_NOT}|udah\s+nggak|udah\s+bukan|sudah\s+bukan|sudah\s+tidak)\s+(?:jadi\s+)?{_MINE}(?P<lagi>\s+lagi)?",
    re.IGNORECASE,
)
_FORMERLY_RE = re.compile(r"\b(?:lagi|udah|sudah|dulu|dulunya|sekarang)\b", re.IGNORECASE)
_BROKE_UP_RE = re.compile(
    rf"\b(?:udah|sudah|baru|barusan|kemarin|akhirnya)?\s*(?:putus|{_NOT}\s+pacaran\s+lagi|cerai)\b",
    re.IGNORECASE,
)
_WE_ARE_RE = re.compile(
    rf"\b(?:kami|kita|{_ME}\s+(?:sama|dan|dengan)\s+(?:dia|[\w'\-]+))\s+"
    r"(?:(?:sekarang|memang|emang|itu|ini|udah|sudah|hanya|cuma|cuman|sekadar|sekedar|masih|lagi|tinggal)\s+)*"
    r"(?P<verb>pacaran|tunangan|menikah|nikah|sahabatan|temenan|temanan|berteman|teman|temen|sahabat|"
    r"sekantor|sekelas|sekampus|saudaraan|bersaudara|saudara|kenalan)\b(?:\s+(?P<more>kuliah|kampus|kerja|kantor|sekelas))?",
    re.IGNORECASE,
)
_ONLY_RE = re.compile(
    rf"\b(?:hanya|cuma|cuman|sekadar|sekedar)\s+(?P<rel>{RELATION_WORDS})(?:an)?(?:ku|\s+{_ME})?(?:\s+(?:biasa|aja|saja|kok))*(?=\s*(?:$|[,.!]))",
    re.IGNORECASE,
)


def read_owner_statement(
    text: str, *, names: Sequence[str], subject_is_clear: bool = False
) -> Optional[OwnerStatement]:
    """What the owner says about the person called ``names``.

    ``subject_is_clear`` allows "dia" and "kami", for a conversation that is already about
    this person.
    """
    subject = rf"(?:(?:si|yang\s+namanya)\s+)?(?:{_any_of(names)})\b"
    if subject_is_clear:
        subject = rf"(?:{subject}|dia\b|doi\b|ia\b|orangnya\b|itu\b|memang\b|emang\b|^\s*)"
    named = re.search(rf"\b(?:{_any_of(names)})\b", text, re.IGNORECASE) is not None
    if not named and not subject_is_clear:
        return None

    relationship: Optional[str] = None
    denied: Optional[str] = None
    ended = False
    for sentence in _statements(text):
        for clause in re.split(r"[,;]|\b(?:tapi|tetapi|melainkan|soalnya|karena)\b", sentence):
            gone = _NO_LONGER_RE.search(clause)
            if gone is not None:
                denied = relation_type(gone.group("rel"))
                ended = bool(gone.group("lagi") or _FORMERLY_RE.search(clause))
                continue
            if _BROKE_UP_RE.search(clause):
                denied, ended = "partner", True
                continue
            is_mine = re.search(
                rf"{subject}\s*{_FILLER}(?:(?:sekarang|jadi|hanya|cuma|cuman)\s+)*{_MINE}",
                clause, re.IGNORECASE,
            )
            i_am = re.search(
                rf"\b{_ME}\s+{_FILLER}(?P<rel>{RELATION_WORDS})(?:nya)?\s+(?:{_any_of(names)})\b",
                clause, re.IGNORECASE,
            )
            only = _ONLY_RE.search(clause) if named or subject_is_clear else None
            we = _WE_ARE_RE.search(clause)
            if is_mine is not None:
                relationship = relation_type(is_mine.group("rel")) or relationship
            elif i_am is not None:
                kind = relation_type(i_am.group("rel")) or ""
                relationship = _INVERSE.get(kind, kind) or relationship
            elif we is not None:
                more = we.group("more")
                combined = relation_type(f"teman {more}") if more else None
                relationship = combined or _TOGETHER[we.group("verb").lower()]
            elif only is not None:
                relationship = relation_type(only.group("rel")) or relationship
    if relationship is None and denied is None:
        return None
    if denied is not None and relationship == denied:
        denied = None  # "bukan teman, tapi teman kuliah" read twice as the same word
    return OwnerStatement(relationship, denied, ended)
