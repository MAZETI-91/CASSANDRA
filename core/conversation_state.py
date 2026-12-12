"""Lightweight Conversational Context & Semantic Role Intelligence (M5.3.6).

Maintains grounded working-memory facts for the ACTIVE conversation session
separately from persistent SQLite personal memory:
- Tracks who did what, who experienced what, plans, chronology, and unknowns
  across USER, THIRD_PARTY_PERSON(s), and KNOWN INTERACTIONS.
- Resolves Indonesian pronouns & aliases ('aku', 'akunya', 'dia', 'dianya',
  'pacarku', 'orang itu', canonical names, nicknames) with subject continuity
  and explicit ambiguity detection (never guesses when multiple people match).
- Gives explicit user corrections highest context priority, immediately
  superseding contradictory earlier interpretations.
- Generates a compact grounded CURRENT CONVERSATION CONTEXT card for Qwen3.5
  only when relevant working facts exist.

ZERO hardcoded person names or specific user scenarios.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Optional, Sequence

from continual_learning.user_profiles import name_tokens
from core.attribution import (
    Basis,
    Stance,
    StatementManner,
    find_named_subject,
    read_manner,
    remark_parts,
)

_WS_RE = re.compile(r"\s+")

# Explicit topic-reset markers that clear transient working state between unrelated topics
_TOPIC_RESET_RE = re.compile(
    r"\b(?:ganti\s+topik|bahas\s+(?:yang\s+)?lain(?:\s+aja|\s+dulu|\s+deh)?|"
    r"lupakan\s+(?:yang\s+)?tadi|topik\s+baru|beda\s+topik|ngomong[\s-]ngomong|"
    r"btw\b|by\s+the\s+way|change\s+(?:the\s+)?topic)\b",
    re.IGNORECASE,
)

# Queries asking to recap/reconstruct the active conversation
_RECAP_QUERY_RE = re.compile(
    r"\b(?:tadi\s+(?:kita\s+)?(?:bahas|ngobrol(?:in)?|cerita)\s+apa|"
    r"apa\s+yang\s+(?:tadi|barusan|sebelumnya)\s+(?:kita\s+)?(?:bahas|aku\s+cerita(?:in|kan)?)|"
    r"coba\s+(?:ulang(?:i)?|ringkas|rangkum)\s+(?:tadi|cerita|situasi(?:nya)?)|"
    r"jadi\s+(?:gimana|bagaimana)\s+(?:tadi|situasi(?:nya)?|cerita(?:nya)?)|"
    r"ingat\s+(?:nggak|gak|ga|tidak)?\s*(?:tadi|apa\s+yang\s+barusan)|"
    r"what\s+did\s+we\s+(?:talk|discuss)\s+about)\b",
    re.IGNORECASE,
)

# First-person Indonesian & English markers
_FIRST_PERSON_SUBJECT_RE = re.compile(
    r"\b(?:aku(?:nya)?|saya(?:nya)?|gue(?:nya)?|gw|diriku|i(?:'m|\s+am)?)\b",
    re.IGNORECASE,
)

# Third-person singular pronoun markers
_THIRD_PERSON_PRONOUN_RE = re.compile(
    r"\b(?:dia(?:nya)?|beliau|orang\s+itu|orangnya|si\s+dia|doi|orang\s+yang\s+sama|he|she)\b",
    re.IGNORECASE,
)

# Possessive third-person destination/target markers ("kerumahnya", "ke rumahnya", "menemuinya", "sama dia")
_THIRD_PERSON_ENCLITIC_RE = re.compile(
    r"\b(?:ke\s*rumahnya|rumahnya|kosannya|kostnya|kantornya|kampusnya|tempatnya|"
    r"menemuinya|menjenguknya|jenguk\s+dia|ketemu\s+dia|temuin\s+dia|sama\s+dia|dengan\s+dia|"
    r"hubungi\s+dia|chat\s+dia|telepon\s+dia|nelpon\s+dia)\b",
    re.IGNORECASE,
)

# Relationship-label subject references
_REL_LABEL_PATTERNS: tuple[tuple[re.Pattern[str], tuple[str, ...], str], ...] = (
    (re.compile(r"\b(?:mantan(?:\s+pacar)?(?:ku|saya)?)\b", re.IGNORECASE), ("ex_partner",), "mantan pasangan"),
    (re.compile(r"\b(?:pacar(?:ku|saya)?|pasangan(?:ku|saya)?|cewekku|cowokku)\b", re.IGNORECASE), ("partner",), "pasangan"),
    (re.compile(r"\b(?:ibu(?:ku|saya)?|mama(?:ku|saya)?|bunda(?:ku)?)\b", re.IGNORECASE), ("mother", "parent"), "ibu"),
    (re.compile(r"\b(?:ayah(?:ku|saya)?|bapak(?:ku|saya)?|papa(?:ku|saya)?)\b", re.IGNORECASE), ("father", "parent"), "ayah"),
    (re.compile(r"\b(?:kakak(?:ku|saya)?|adik(?:ku|saya)?|adek(?:ku)?)\b", re.IGNORECASE), ("sibling",), "saudara"),
    (re.compile(r"\b(?:sahabat(?:ku|saya)?)\b", re.IGNORECASE), ("best_friend", "friend"), "sahabat"),
    (re.compile(r"\b(?:rekan\s+kerja(?:ku|saya)?|teman\s+(?:kerja|kantor)(?:ku|saya)?)\b", re.IGNORECASE), ("colleague",), "rekan kerja"),
    (re.compile(r"\b(?:teman\s+(?:kampus|kuliah|sekelas)(?:ku|saya)?)\b", re.IGNORECASE), ("classmate",), "teman kampus"),
    (re.compile(r"\b(?:teman(?:ku|saya)?|temen(?:ku|gue)?)\b", re.IGNORECASE), ("friend", "best_friend", "classmate"), "teman"),
    (re.compile(r"\b(?:dosen(?:ku|saya)?)\b", re.IGNORECASE), ("lecturer",), "dosen"),
)

# --- Contrastive Attribution Correction Patterns (Section 6: Highest Priority) ---

# Pattern 1: "Bukan <SubjA> yang <Pred>, tapi/melainkan <SubjB>"
_CORR_BUKAN_A_TAPI_B_RE = re.compile(
    r"\bbukan\s+(?P<subj_a>[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,24}(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,18})?)\s+yang\s+"
    r"(?P<pred>[^,.!?\n]{2,80}?)\s*,?\s*(?:tapi|tetapi|melainkan|namun)\s+"
    r"(?P<subj_b>[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,24}(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,18})?)\b",
    re.IGNORECASE,
)

# Pattern 2: "<SubjB> yang <Pred>, bukan <SubjA>" or "Yang <Pred> itu <SubjB>, bukan <SubjA>"
_CORR_B_YANG_BUKAN_A_RE = re.compile(
    r"\b(?P<subj_b>[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,24})\s+yang\s+"
    r"(?P<pred>[^,.!?\n]{2,80}?)\s*,\s*bukan\s+"
    r"(?P<subj_a>[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,24})\b",
    re.IGNORECASE,
)

_CORR_YANG_PRED_B_BUKAN_A_RE = re.compile(
    r"\byang\s+(?P<pred>[^,.!?\n]{2,60}?)\s+(?:itu\s+|adalah\s+)?(?P<subj_b>[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,24})"
    r"\s*,\s*bukan\s+(?P<subj_a>[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,24})\b",
    re.IGNORECASE,
)

# Pattern 3: Dual contrastive statement: "<SubjA> yang <PredA>, <SubjB> yang <PredB>"
# e.g., "Cici yang sakit, aku yang sibuk magang."
_DUAL_YANG_CONTRAST_RE = re.compile(
    r"\b(?P<subj_a>[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,24})\s+yang\s+(?:lagi\s+|sedang\s+)?(?P<pred_a>[^,.!?\n]{2,70}?)"
    r"\s*(?:,|;\s*|\s+(?:sedangkan|sementara|kalau|kalo)\s+)\s*"
    r"(?P<subj_b>[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,24})\s+yang\s+(?:lagi\s+|sedang\s+)?(?P<pred_b>[^.!?\n]{2,80})",
    re.IGNORECASE,
)

# Pattern 4: Chronology / time correction: "Bukan kemarin, tapi tadi pagi ..." / "Bukan minggu lalu, baru hari ini ..."
_CHRONOLOGY_CORRECTION_RE = re.compile(
    r"\bbukan\s+(?P<old_time>kemarin(?:\s+malam|\s+sore)?|minggu\s+lalu|bulan\s+lalu|tadi\s+pagi|semalam|lama|sudah\s+lama)"
    r"\s*,?\s*(?:tapi|tetapi|melainkan|sebenarnya)?\s*(?:baru\s+)?"
    r"(?P<new_time>hari\s+ini|tadi\s+pagi|tadi\s+siang|tadi\s+sore|tadi\s+malam|barusan|baru\s+saja|kemarin|semalam|minggu\s+ini)([^.!?\n]{0,100})",
    re.IGNORECASE,
)

# --- Semantic Predicate Classifiers (General Indonesian + English) ---

_HEALTH_PRED_RE = re.compile(
    r"\b(?:(?:lagi|sedang|masih|agak|baru)\s+)?(?P<val>(?:sakit|demam|flu|meriang|masuk\s+angin|"
    r"(?:kurang|nggak|gak|ga|tidak)\s+enak\s+badan|dirawat|masuk\s+(?:rs|rumah\s+sakit)|"
    r"drop|tifus|batuk|pilek|migrain|pusing\s+berat|sick|unwell|ill)[^,.!?;]{0,45})",
    re.IGNORECASE,
)

_ACTIVITY_PRED_RE = re.compile(
    r"\b(?P<val>(?:sibuk\s+[^,.!?;]{2,65}|"
    r"(?:lagi|sedang)\s+(?:sibuk|magang|kerja|bekerja|kuliah|nugas|mengerjakan|ngerjain|skripsi|"
    r"rapat|meeting|lembur|belajar|mengurus|ngurus|jaga|latihan|persiapan|proyek)[^,.!?;]{0,55}|"
    r"ada\s+(?:magang|kerjaan|pekerjaan|rapat|meeting|ujian|presentasi|kelas|proyek|deadline|tugas)[^,.!?;]{0,50}|"
    r"busy\s+with\s+[^,.!?;]{2,55}))",
    re.IGNORECASE,
)

# "lagi ngerjain proyek apa" asks for the activity instead of telling it
_ASKED_VALUE_RE = re.compile(r"\b(?:apa|apaan|siapa|mana|berapa)\b", re.IGNORECASE)

_EMOTION_PRED_RE = re.compile(
    r"\b(?:(?:lagi|sedang|masih|agak|terlihat|jadi)\s+)?(?P<val>(?:marah|ngambek|kesal|kesel|"
    r"sedih|kecewa|cemas|khawatir|takut|bingung|capek|cape|lelah|stres|stress|bete|tersinggung|"
    r"senang|bahagia|lega|tenang|angry|upset|mad|sad|disappointed|anxious)(?:\s+(?:sama|dengan|ke|karena)\s+[^,.!?;]{2,40})?)",
    re.IGNORECASE,
)

_RECIPROCAL_DISAGREEMENT_RE = re.compile(
    r"\b(?:(?:sekarang\s+|lagi\s+|sedang\s+|masih\s+)?(?:marahan|berantem|bertengkar|cekcok|"
    r"selisih\s+paham|salah\s+paham|diem-dieman|diam-dieman|konflik)|"
    # A problem or a chill is only a quarrel when it is between people
    r"(?:ada\s+masalah|dingin)\s+(?:sama|dengan|ama|ke)\s+(?:dia|aku|saya|gue|beliau|pacar\w*|mantan\w*|teman\w*|"
    r"sahabat\w*|ibu\w*|mama\w*|ayah\w*|papa\w*|orang\s*tua\w*|adik\w*|kakak\w*|dosen\w*|bos\w*|(?-i:[A-Z][a-z]+))|"
    r"(?:kita|kami|hubungan\w*|sikapnya)\s+(?:\w+\s+){0,2}(?:ada\s+masalah|dingin)|"
    r"having\s+a\s+(?:disagreement|argument|fight))\b",
    re.IGNORECASE,
)

_RECIPROCAL_RESOLVED_RE = re.compile(
    r"\b(?:(?:sudah|udah)\s+(?:baikan|berdamai|akrab\s+lagi|clear|selesai\s+masalahnya|nggak\s+marahan\s+lagi|tidak\s+marahan\s+lagi))\b",
    re.IGNORECASE,
)

_USER_PLAN_RE = re.compile(
    r"\b(?:(?P<time>nanti(?:\s+(?:malam|sore|siang))?|besok|malam\s+ini|sore\s+ini|sebentar\s+lagi|habis\s+ini|pulang\s+(?:kerja|kampus|magang))\s+)?"
    r"(?:aku|saya|gue|gw)\s+(?:mau|ingin|akan|rencana(?:nya)?|berencana|bakal|pengen)\s+"
    r"(?P<action>[^.!?\n]{3,85})",
    re.IGNORECASE,
)

# Clause boundary splitter (splits multi-subject clauses safely without splitting 'Bima dan Raka')
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.!?;]+|,\s*|\s+\b(?:tapi|tetapi|sedangkan|sementara|namun|padahal)\b\s+|"
    r"\s+\bdan\s+(?=(?:aku(?:nya)?|saya(?:nya)?|gue(?:nya)?|gw|dia(?:nya)?)\b))",
    re.IGNORECASE,
)

_RELATIONSHIP_ROLE_MAP: dict[str, str] = {
    "partner": "PARTNER",
    "ex_partner": "EX_PARTNER",
    "mother": "MOTHER",
    "father": "FATHER",
    "parent": "PARENT",
    "sibling": "SIBLING",
    "family": "FAMILY",
    "best_friend": "BEST_FRIEND",
    "friend": "FRIEND",
    "classmate": "CLASSMATE",
    "colleague": "COLLEAGUE",
    "lecturer": "LECTURER",
    "mentor": "MENTOR",
    "acquaintance": "PERSON",
    "other": "PERSON",
}


def _clean(text: Optional[str], max_len: int = 160) -> str:
    cleaned = _WS_RE.sub(" ", (text or "").strip()).strip(" ,;:-")
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,;:-") + "…"
    return cleaned


def _norm(text: Optional[str]) -> str:
    return _WS_RE.sub(" ", (text or "").strip().lower())


def _normalize_predicate_for_entity(
    pred_text: str,
    *,
    subject_is_user: bool,
    target_ref: Optional[str] = None,
) -> str:
    """Rewrite ambiguous pronouns inside a predicate cleanly for unambiguous attribution."""
    out = _clean(pred_text, max_len=140)
    if not out:
        return out
    if subject_is_user:
        if target_ref:
            out = re.sub(r"\bke\s*rumahnya\b", f"ke rumah {target_ref}", out, flags=re.IGNORECASE)
            out = re.sub(r"\brumahnya\b", f"rumah {target_ref}", out, flags=re.IGNORECASE)
            out = re.sub(r"\bkosannya\b", f"kosan {target_ref}", out, flags=re.IGNORECASE)
            out = re.sub(r"\bmenemuinya\b", f"menemui {target_ref}", out, flags=re.IGNORECASE)
            out = re.sub(r"\bmenjenguknya\b", f"menjenguk {target_ref}", out, flags=re.IGNORECASE)
            out = re.sub(r"\bsama\s+dia\b", f"sama {target_ref}", out, flags=re.IGNORECASE)
            out = re.sub(r"\bdengan\s+dia\b", f"dengan {target_ref}", out, flags=re.IGNORECASE)
            out = re.sub(r"\bke\s+dia\b", f"ke {target_ref}", out, flags=re.IGNORECASE)
    else:
        # Third-party predicate: replace 'sama aku'/'ke aku' -> 'with user'
        out = re.sub(r"\b(?:sama|dengan|ke)\s+(?:aku|saya|gue|gw)\b", "dengan pengguna", out, flags=re.IGNORECASE)
    return _clean(out, max_len=140)


def _classify_predicate_attribute(pred_text: str) -> str:
    """Map a natural predicate phrase into a semantic attribute bucket."""
    low = (pred_text or "").lower()
    if _HEALTH_PRED_RE.search(low):
        return "health_context"
    if _EMOTION_PRED_RE.search(low):
        return "current_emotional_state"
    if _ACTIVITY_PRED_RE.search(low):
        return "current_activity"
    return "general_fact"


_PLAIN_MANNER = StatementManner(Stance.FACT, Basis.FIRSTHAND, None, None)


@dataclass
class SemanticFact:
    """Grounded entity-attribute fact for the active conversation session."""

    attribute: str
    value: str
    polarity: str = "affirmed"  # 'affirmed' | 'negated'
    temporal: str = "current"   # 'current' | 'past' | 'planned' | 'unspecified'
    source: str = "explicit_user_statement"
    confidence: float = 1.0
    turn_index: int = 0
    status: str = "active"      # 'active' | 'superseded'
    superseded_by_turn: Optional[int] = None
    manner: StatementManner = _PLAIN_MANNER

    @property
    def remark(self) -> str:
        """When it happened and how sure the speaker sounded, for example "kemarin, dugaan"."""
        manner = self.manner
        parts = [manner.about_time] if manner.about_time and manner.about_time not in self.value else []
        return ", ".join(parts + remark_parts(manner.stance, manner.basis, manner.heard_from))

    def to_dict(self) -> dict[str, Any]:
        return {
            "stance": self.manner.stance.value,
            "basis": self.manner.basis.value,
            "heard_from": self.manner.heard_from,
            "about_time": self.manner.about_time,
            "attribute": self.attribute,
            "value": self.value,
            "polarity": self.polarity,
            "temporal": self.temporal,
            "source": self.source,
            "confidence": self.confidence,
            "turn_index": self.turn_index,
            "status": self.status,
            "superseded_by_turn": self.superseded_by_turn,
        }


@dataclass
class ParticipantState:
    """Working-memory representation of a conversation participant (USER or THIRD-PARTY)."""

    entity_id: str
    role: str
    canonical_name: Optional[str] = None
    preferred_reference: Optional[str] = None
    aliases: list[str] = field(default_factory=list)
    facts: list[SemanticFact] = field(default_factory=list)

    @property
    def display_ref(self) -> str:
        if self.entity_id == "user":
            return "USER"
        return self.preferred_reference or self.canonical_name or self.entity_id

    def active_facts(self) -> list[SemanticFact]:
        return [f for f in self.facts if f.status == "active"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "role": self.role,
            "canonical_name": self.canonical_name,
            "preferred_reference": self.preferred_reference,
            "aliases": list(self.aliases),
            "facts": [f.to_dict() for f in self.facts],
        }


@dataclass
class InteractionFact:
    """Working-memory fact involving two or more participants (e.g., disagreement)."""

    participants: tuple[str, ...]
    description: str
    temporal: str = "current"
    source: str = "explicit_user_statement"
    turn_index: int = 0
    status: str = "active"

    def to_dict(self) -> dict[str, Any]:
        return {
            "participants": list(self.participants),
            "description": self.description,
            "temporal": self.temporal,
            "source": self.source,
            "turn_index": self.turn_index,
            "status": self.status,
        }


class ConversationStateTracker:
    """Tracks working semantic roles, entity attributions, plans, and user corrections.

    Strictly separates active working conversation state from persistent SQLite
    personal memory. Never writes transient states directly to SQLite.
    """

    def __init__(self) -> None:
        self._participants: dict[str, ParticipantState] = {}
        self._user_plans: list[dict[str, Any]] = []
        self._interactions: list[InteractionFact] = []
        self._unknowns: list[str] = []
        self._active_third_party_id: Optional[str] = None
        self._recent_third_party_ids: list[str] = []
        self._turn_count: int = 0
        self._last_correction_note: Optional[str] = None
        self._ambiguous_pronoun_hint: Optional[str] = None
        self._chronology_notes: list[SemanticFact] = []
        self._active_speaker: Optional[str] = None
        self._manner = _PLAIN_MANNER
        self.reset()

    def reset(self) -> None:
        """Clear transient working state (e.g., on unrelated topic shift or new session)."""
        self._participants = {
            "user": ParticipantState(entity_id="user", role="user"),
        }
        self._user_plans = []
        self._interactions = []
        self._unknowns = []
        self._active_third_party_id = None
        self._recent_third_party_ids = []
        self._turn_count = 0
        self._last_correction_note = None
        self._ambiguous_pronoun_hint = None
        self._chronology_notes = []

    @property
    def active_third_party_id(self) -> Optional[str]:
        return self._active_third_party_id

    @property
    def ambiguous_pronoun_hint(self) -> Optional[str]:
        return self._ambiguous_pronoun_hint

    @property
    def last_correction_note(self) -> Optional[str]:
        return self._last_correction_note

    def has_grounded_state(self) -> bool:
        user_p = self._participants.get("user")
        has_user_facts = bool(user_p and user_p.active_facts())
        has_other_facts = any(
            p.active_facts() for eid, p in self._participants.items() if eid != "user"
        )
        return bool(
            has_user_facts
            or has_other_facts
            or self._user_plans
            or any(i.status == "active" for i in self._interactions)
            or any(c.status == "active" for c in self._chronology_notes)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "participants": [p.to_dict() for p in self._participants.values()],
            "user_plan": [pl["description"] for pl in self._user_plans if pl.get("status") == "active"],
            "interactions": [i.to_dict() for i in self._interactions if i.status == "active"],
            "chronology": [c.to_dict() for c in self._chronology_notes if c.status == "active"],
            "unknowns": list(self._unknowns),
            "active_third_party_id": self._active_third_party_id,
            "last_correction_note": self._last_correction_note,
            "ambiguous_pronoun_hint": self._ambiguous_pronoun_hint,
            "turn_count": self._turn_count,
        }

    # ------------------------------------------------------------------
    # Participant registration & fact mutation helpers
    # ------------------------------------------------------------------

    def _ensure_person_participant(self, person: Any) -> ParticipantState:
        pid = str(getattr(person, "person_id"))
        if pid not in self._participants:
            rel = str(getattr(person, "relationship_to_user", "other") or "other")
            role = f"user_{rel}" if rel != "other" else "third_party"
            self._participants[pid] = ParticipantState(
                entity_id=pid,
                role=role,
                canonical_name=getattr(person, "canonical_name", None),
                preferred_reference=getattr(person, "preferred_reference", None)
                or getattr(person, "canonical_name", None),
                aliases=list(getattr(person, "aliases", ()) or ()),
            )
        else:
            p = self._participants[pid]
            p.canonical_name = getattr(person, "canonical_name", p.canonical_name)
            p.preferred_reference = (
                getattr(person, "preferred_reference", None)
                or getattr(person, "canonical_name", p.preferred_reference)
            )
            p.aliases = list(getattr(person, "aliases", p.aliases) or ())
        return self._participants[pid]

    def _register_active_third_party(self, entity_id: str) -> None:
        if entity_id == "user":
            return
        self._active_third_party_id = entity_id
        if entity_id in self._recent_third_party_ids:
            self._recent_third_party_ids.remove(entity_id)
        self._recent_third_party_ids.append(entity_id)

    def _upsert_fact(
        self,
        entity_id: str,
        *,
        attribute: str,
        value: str,
        polarity: str = "affirmed",
        temporal: str = "current",
        source: str = "explicit_user_statement",
        confidence: float = 1.0,
        supersede_same_attribute: bool = False,
    ) -> None:
        part = self._participants.get(entity_id)
        if part is None:
            return
        clean_val = _clean(value, max_len=140)
        if not clean_val:
            return
        norm_val = _norm(clean_val)

        for existing in part.facts:
            if existing.status != "active":
                continue
            if existing.attribute == attribute:
                ex_norm = _norm(existing.value)
                if existing.polarity == polarity and (ex_norm == norm_val or norm_val in ex_norm):
                    # Preserve richer existing wording when user restates a shorter equivalent
                    existing.confidence = max(existing.confidence, confidence)
                    existing.source = source
                    existing.turn_index = self._turn_count
                    return
                # Contradictory polarity or explicit correction supersedes old value
                if (
                    supersede_same_attribute
                    or source == "explicit_user_correction"
                    or (existing.polarity != polarity and (ex_norm in norm_val or norm_val in ex_norm))
                ):
                    existing.status = "superseded"
                    existing.superseded_by_turn = self._turn_count

        part.facts.append(
            SemanticFact(
                attribute=attribute,
                value=clean_val,
                polarity=polarity,
                temporal=temporal,
                source=source,
                confidence=confidence,
                turn_index=self._turn_count,
                status="active",
                manner=_PLAIN_MANNER if source == "persistent_memory" else self._manner,
            )
        )

    def _supersede_attribute(self, entity_id: str, attribute: str, value_hint: Optional[str] = None) -> None:
        part = self._participants.get(entity_id)
        if part is None:
            return
        hint_norm = _norm(value_hint) if value_hint else ""
        for f in part.facts:
            if f.status != "active":
                continue
            if f.attribute == attribute:
                if not hint_norm or hint_norm in _norm(f.value) or _norm(f.value) in hint_norm:
                    f.status = "superseded"
                    f.superseded_by_turn = self._turn_count

    def _add_unknown(self, note: str) -> None:
        clean_note = _clean(note, max_len=120)
        if clean_note and _norm(clean_note) not in {_norm(u) for u in self._unknowns}:
            self._unknowns.append(clean_note)

    def _resolve_unknown(self, keyword: str) -> None:
        kw = keyword.lower()
        self._unknowns = [u for u in self._unknowns if kw not in u.lower()]

    # ------------------------------------------------------------------
    # Subject resolution (User vs Known Person vs Pronoun vs Ambiguous)
    # ------------------------------------------------------------------

    def _resolve_subject_token(
        self,
        token: str,
        *,
        known_people: Sequence[Any],
        default_third_party: Optional[str] = None,
    ) -> tuple[Optional[str], bool]:
        """Resolve a subject phrase to (entity_id, is_ambiguous).

        Returns ('user', False) for first-person references, a canonical person_id
        for unambiguous third-party references, or (None, True) when multiple people
        are plausible for a pronoun.
        """
        raw = _clean(token, max_len=60)
        if not raw:
            return None, False

        # 1. First-person speaker ("aku", "akunya", "saya", "gue")
        if _FIRST_PERSON_SUBJECT_RE.search(raw):
            return "user", False

        # 2. Direct canonical name, preferred_reference, or alias match
        direct_matches: list[Any] = []
        for p in known_people:
            all_nms = getattr(p, "all_names", (getattr(p, "canonical_name", ""),))
            for nm in all_nms:
                nm_c = str(nm or "").strip()
                if len(nm_c) >= 2 and re.search(rf"(?<!\w){re.escape(nm_c)}(?!\w)", raw, re.IGNORECASE):
                    if p not in direct_matches:
                        direct_matches.append(p)
                    break
        if len(direct_matches) == 1:
            part = self._ensure_person_participant(direct_matches[0])
            self._register_active_third_party(part.entity_id)
            return part.entity_id, False
        if len(direct_matches) > 1:
            labels = " atau ".join(getattr(p, "display_label", p.canonical_name) for p in direct_matches[:3])
            self._ambiguous_pronoun_hint = (
                f"Nama '{raw}' cocok dengan lebih dari satu orang ({labels}). "
                "Tanyakan klarifikasi singkat siapa yang dimaksud."
            )
            return None, True

        # 3. Relationship phrase ("pacarku", "temanku", "ibuku", ...)
        for pat, rel_targets, _lbl in _REL_LABEL_PATTERNS:
            if pat.search(raw):
                rel_matches = [
                    p for p in known_people if getattr(p, "relationship_to_user", "") in rel_targets
                ]
                if len(rel_matches) == 1:
                    part = self._ensure_person_participant(rel_matches[0])
                    self._register_active_third_party(part.entity_id)
                    return part.entity_id, False
                if len(rel_matches) > 1:
                    labels = " atau ".join(getattr(p, "display_label", p.canonical_name) for p in rel_matches[:3])
                    self._ambiguous_pronoun_hint = (
                        f"Ada beberapa orang dengan peran tersebut ({labels}). "
                        "Tanyakan klarifikasi singkat siapa yang dimaksud."
                    )
                    return None, True

        # 4. Third-person singular pronoun ("dia", "dianya", "orang itu", "beliau")
        if _THIRD_PERSON_PRONOUN_RE.search(raw):
            # Prefer unambiguous single active subject in current conversation
            if default_third_party and default_third_party != "user":
                return default_third_party, False
            if len(self._recent_third_party_ids) == 1:
                return self._recent_third_party_ids[0], False
            if len(self._recent_third_party_ids) >= 2:
                # Multiple third-party people active in the same conversation -> ambiguous!
                cands = [self._participants[eid].display_ref for eid in self._recent_third_party_ids[-3:] if eid in self._participants]
                self._ambiguous_pronoun_hint = (
                    f"Kata ganti '{raw}' bisa merujuk ke {' atau '.join(cands)}. "
                    "Tanyakan klarifikasi singkat siapa yang kamu maksud."
                )
                return None, True
            if len(known_people) == 1:
                part = self._ensure_person_participant(known_people[0])
                self._register_active_third_party(part.entity_id)
                return part.entity_id, False
            if len(known_people) > 1:
                labels = " atau ".join(getattr(p, "display_label", p.canonical_name) for p in known_people[:3])
                self._ambiguous_pronoun_hint = (
                    f"Kata ganti '{raw}' belum jelas merujuk ke siapa ({labels}). "
                    "Tanyakan klarifikasi singkat tanpa menebak."
                )
                return None, True

        # 5. Unregistered capitalized single proper name in the current conversation
        cap_match = re.fullmatch(r"[A-Z][a-zA-Z'\-]{1,22}(?: [A-Z][a-zA-Z'\-]{1,22})?", raw)
        if cap_match and raw.lower() not in {
            "aku", "saya", "gue", "kamu", "dia", "mereka", "kita", "kami",
            "bukan", "tapi", "tetapi", "sekarang", "kemarin", "nanti", "besok",
            "ya", "kan", "karena", "soal", "yang", "cassandra",
        }:
            eid = f"session_person_{_norm(raw)}"
            if eid not in self._participants:
                self._participants[eid] = ParticipantState(
                    entity_id=eid,
                    role="third_party",
                    canonical_name=raw,
                    preferred_reference=raw,
                    aliases=[],
                )
            self._register_active_third_party(eid)
            return eid, False

        return None, False

    def _find_people_mentioned_in_text(
        self, text: str, known_people: Sequence[Any]
    ) -> list[ParticipantState]:
        found: list[ParticipantState] = []
        seen: set[str] = set()
        for p in known_people:
            for nm in getattr(p, "all_names", (getattr(p, "canonical_name", ""),)):
                nm_c = str(nm or "").strip()
                if len(nm_c) >= 2 and re.search(rf"(?<!\w){re.escape(nm_c)}(?!\w)", text, re.IGNORECASE):
                    part = self._ensure_person_participant(p)
                    if part.entity_id not in seen:
                        seen.add(part.entity_id)
                        found.append(part)
                    break
        for pat, rel_targets, _lbl in _REL_LABEL_PATTERNS:
            if pat.search(text):
                rel_matches = [
                    p for p in known_people if getattr(p, "relationship_to_user", "") in rel_targets
                ]
                if len(rel_matches) == 1:
                    part = self._ensure_person_participant(rel_matches[0])
                    if part.entity_id not in seen:
                        seen.add(part.entity_id)
                        found.append(part)
        return found

    # ------------------------------------------------------------------
    # Per-turn ingestion & full-history synchronization
    # ------------------------------------------------------------------

    def hydrate_from_persistent_memory(
        self,
        *,
        resolved_people: Sequence[Any] = (),
        retrieved_episodes: Sequence[Any] = (),
    ) -> None:
        """Hydrate relevant persistent people/episodes into working context cleanly."""
        for p in resolved_people:
            part = self._ensure_person_participant(p)
            if len(resolved_people) == 1:
                self._register_active_third_party(part.entity_id)
        for ep in retrieved_episodes[:1]:
            summary = _clean(getattr(ep, "summary", ""), max_len=160)
            p_ids = tuple(getattr(ep, "people_ids", ()) or ())
            if summary and p_ids:
                for pid in p_ids:
                    if pid in self._participants:
                        self._upsert_fact(
                            pid,
                            attribute="memory_context",
                            value=summary,
                            temporal="past",
                            source="persistent_memory",
                            confidence=0.85,
                        )

    def sync_from_conversation(
        self,
        *,
        history: Optional[Sequence[dict[str, str]]],
        current_user_message: str,
        known_people: Sequence[Any] = (),
        resolved_people: Sequence[Any] = (),
        retrieved_episodes: Sequence[Any] = (),
        active_speaker: Optional[str] = None,
    ) -> dict[str, Any]:
        """Reconstruct deterministic working state from active session history + current turn.

        ``active_speaker`` is who is talking now; the USER participant is always them.
        """
        self.reset()
        self._active_speaker = active_speaker
        # Hydrate resolved persistent entities first so canonical names & aliases are available
        for p in resolved_people:
            self._ensure_person_participant(p)

        user_turns: list[str] = []
        if history:
            for msg in history:
                if isinstance(msg, dict) and str(msg.get("role", "")).lower() == "user":
                    content = str(msg.get("content", "") or "").strip()
                    if content:
                        user_turns.append(content)
        current_clean = (current_user_message or "").strip()
        if current_clean and (not user_turns or user_turns[-1] != current_clean):
            user_turns.append(current_clean)

        # If starting a fresh session with persistent memories and no in-session facts yet
        if len(user_turns) <= 1 and retrieved_episodes:
            self.hydrate_from_persistent_memory(
                resolved_people=resolved_people,
                retrieved_episodes=retrieved_episodes,
            )

        for turn_text in user_turns:
            self.process_user_turn(turn_text, known_people=known_people)

        return self.to_dict()

    def process_user_turn(
        self,
        user_message: str,
        *,
        known_people: Sequence[Any] = (),
    ) -> dict[str, Any]:
        """Ingest one user turn, updating entities, semantic roles, plans, and corrections."""
        text = (user_message or "").strip()
        if not text:
            return self.to_dict()

        self._turn_count += 1
        self._last_correction_note = None
        self._ambiguous_pronoun_hint = None
        turn_manner = self._manner = read_manner(text)

        # Explicit topic reset clears transient working state cleanly (never touches SQLite!)
        if _TOPIC_RESET_RE.search(text):
            self.reset()
            self._turn_count = 1
            return self.to_dict()

        # Recap question does not overwrite facts — preserve state for reconstruction!
        if _RECAP_QUERY_RE.search(text):
            return self.to_dict()

        # Register any explicitly named known people mentioned in this turn
        mentioned_people = self._find_people_mentioned_in_text(text, known_people)
        turn_default_third_party: Optional[str] = None
        if len(mentioned_people) == 1:
            turn_default_third_party = mentioned_people[0].entity_id
            self._register_active_third_party(turn_default_third_party)
        elif len(mentioned_people) >= 2:
            for mp in mentioned_people:
                self._register_active_third_party(mp.entity_id)
            turn_default_third_party = None  # Multiple people mentioned -> 'dia' requires care!
        elif len(self._recent_third_party_ids) == 1:
            turn_default_third_party = self._recent_third_party_ids[0]

        # ------------------------------------------------------------------
        # Priority 1: Explicit Chronology Corrections
        # ------------------------------------------------------------------
        m_chrono = _CHRONOLOGY_CORRECTION_RE.search(text)
        if m_chrono:
            old_t = _clean(m_chrono.group("old_time"), max_len=40)
            new_t = _clean(m_chrono.group("new_time"), max_len=40)
            tail = _clean(m_chrono.group(3), max_len=80)
            for cf in self._chronology_notes:
                if cf.status == "active":
                    cf.status = "superseded"
                    cf.superseded_by_turn = self._turn_count
            note_val = f"Terjadi {new_t} (bukan {old_t})" + (f": {tail}" if tail else "")
            self._chronology_notes.append(
                SemanticFact(
                    attribute="chronology",
                    value=note_val,
                    polarity="affirmed",
                    temporal="past",
                    source="explicit_user_correction",
                    confidence=1.0,
                    turn_index=self._turn_count,
                )
            )
            self._last_correction_note = f"Koreksi kronologi: {note_val}"

        # ------------------------------------------------------------------
        # Priority 2: Contrastive Attribution Corrections ("Bukan aku yang marah, tapi dia.")
        # ------------------------------------------------------------------
        correction_handled = False
        for corr_pat in (_CORR_BUKAN_A_TAPI_B_RE, _CORR_B_YANG_BUKAN_A_RE, _CORR_YANG_PRED_B_BUKAN_A_RE):
            cm = corr_pat.search(text)
            if cm:
                subj_a_raw = cm.group("subj_a")
                subj_b_raw = cm.group("subj_b")
                pred_raw = _clean(cm.group("pred"), max_len=80)
                eid_a, amb_a = self._resolve_subject_token(
                    subj_a_raw,
                    known_people=known_people,
                    default_third_party=turn_default_third_party,
                )
                eid_b, amb_b = self._resolve_subject_token(
                    subj_b_raw,
                    known_people=known_people,
                    default_third_party=turn_default_third_party,
                )
                if eid_a and eid_b and eid_a != eid_b and not amb_a and not amb_b:
                    attr = _classify_predicate_attribute(pred_raw)
                    # Supersede old wrong attribution on subj_a & record explicit negation
                    self._supersede_attribute(eid_a, attr, pred_raw)
                    self._upsert_fact(
                        eid_a,
                        attribute=attr,
                        value=f"bukan yang {pred_raw}",
                        polarity="negated",
                        source="explicit_user_correction",
                        confidence=1.0,
                        supersede_same_attribute=False,
                    )
                    # Assert corrected attribution on subj_b with highest priority
                    norm_pred_b = _normalize_predicate_for_entity(
                        pred_raw,
                        subject_is_user=(eid_b == "user"),
                        target_ref=self._participants[eid_a].display_ref if eid_a != "user" else None,
                    )
                    if eid_b != "user" and attr == "current_emotional_state" and "marah" in pred_raw.lower():
                        norm_pred_b = "sedang marah (bukan pengguna yang marah)"
                        self._resolve_unknown("siapa yang marah")
                        ref_b = self._participants[eid_b].display_ref
                        self._add_unknown(f"Alasan {ref_b} marah")
                    self._upsert_fact(
                        eid_b,
                        attribute=attr,
                        value=norm_pred_b,
                        polarity="affirmed",
                        source="explicit_user_correction",
                        confidence=1.0,
                        supersede_same_attribute=True,
                    )
                    ref_a = self._participants[eid_a].display_ref
                    ref_b = self._participants[eid_b].display_ref
                    self._last_correction_note = (
                        f"Koreksi pengguna diterima: {ref_b} yang {pred_raw}, bukan {ref_a}."
                    )
                    correction_handled = True
                    break

        # ------------------------------------------------------------------
        # Priority 3: Dual Contrastive Restatement ("Cici yang sakit, aku yang sibuk magang.")
        # ------------------------------------------------------------------
        if not correction_handled:
            dm = _DUAL_YANG_CONTRAST_RE.search(text)
            if dm:
                eid_a, amb_a = self._resolve_subject_token(
                    dm.group("subj_a"),
                    known_people=known_people,
                    default_third_party=turn_default_third_party,
                )
                eid_b, amb_b = self._resolve_subject_token(
                    dm.group("subj_b"),
                    known_people=known_people,
                    default_third_party=turn_default_third_party,
                )
                pred_a = _clean(dm.group("pred_a"), max_len=80)
                pred_b = _clean(dm.group("pred_b"), max_len=80)
                if eid_a and not amb_a and pred_a:
                    attr_a = _classify_predicate_attribute(pred_a)
                    # Clear any swapped attribution on the other participant
                    if eid_b and eid_b != eid_a:
                        self._supersede_attribute(eid_b, attr_a, pred_a)
                    self._upsert_fact(
                        eid_a,
                        attribute=attr_a,
                        value=_normalize_predicate_for_entity(pred_a, subject_is_user=(eid_a == "user")),
                        source="explicit_user_correction",
                        confidence=1.0,
                        supersede_same_attribute=True,
                    )
                if eid_b and not amb_b and pred_b:
                    attr_b = _classify_predicate_attribute(pred_b)
                    if eid_a and eid_a != eid_b:
                        self._supersede_attribute(eid_a, attr_b, pred_b)
                    self._upsert_fact(
                        eid_b,
                        attribute=attr_b,
                        value=_normalize_predicate_for_entity(pred_b, subject_is_user=(eid_b == "user")),
                        source="explicit_user_correction",
                        confidence=1.0,
                        supersede_same_attribute=True,
                    )
                if eid_a or eid_b:
                    correction_handled = True

        # ------------------------------------------------------------------
        # Priority 4: Standard Clause-Level Semantic Role Extraction
        # ------------------------------------------------------------------
        if not correction_handled:
            clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if len(c.strip()) >= 3]
            for clause in clauses:
                manner = read_manner(clause)
                self._manner = replace(manner, about_time=manner.about_time or turn_manner.about_time)
                self._extract_clause_roles(
                    clause,
                    known_people=known_people,
                    default_third_party=turn_default_third_party,
                )

        # Always check for user plans & mutual interactions even when a clause had other facts
        self._extract_user_plan(text, default_third_party=turn_default_third_party)
        self._extract_interaction_state(text, default_third_party=turn_default_third_party)

        return self.to_dict()

    def _extract_clause_roles(
        self,
        clause: str,
        *,
        known_people: Sequence[Any],
        default_third_party: Optional[str],
    ) -> None:
        # Skip reciprocal disagreement clauses here (handled explicitly by _extract_interaction_state
        # so 'lagi marahan' NEVER gets misattributed as USER.angry!)
        if _RECIPROCAL_DISAGREEMENT_RE.search(clause) or _RECIPROCAL_RESOLVED_RE.search(clause):
            return
        # Skip pure user-plan clauses (handled by _extract_user_plan)
        if _USER_PLAN_RE.search(clause):
            return

        # Determine the grammatical subject of this clause (avoid guessing!)
        clause_people = self._find_people_mentioned_in_text(clause, known_people)
        has_first_person = bool(_FIRST_PERSON_SUBJECT_RE.search(clause))
        has_pronoun = bool(_THIRD_PERSON_PRONOUN_RE.search(clause))

        # A name CASSANDRA has not stored yet is still a subject: "Cici marah sama aku"
        new_name = None if clause_people else find_named_subject(clause)

        subject_eid: Optional[str] = None
        if new_name is not None:
            if name_tokens(new_name) & name_tokens(self._active_speaker):
                subject_eid = "user"
            else:
                subject_eid, _ = self._resolve_subject_token(new_name, known_people=())
        elif len(clause_people) == 1 and not has_first_person:
            subject_eid = clause_people[0].entity_id
            self._register_active_third_party(subject_eid)
        elif has_first_person and not clause_people and not has_pronoun:
            subject_eid = "user"
        elif has_first_person and clause_people:
            # Determine which entity appears earlier as clause subject ("Cici yang sakit" vs "akunya sibuk")
            fp_m = _FIRST_PERSON_SUBJECT_RE.search(clause)
            fp_pos = fp_m.start() if fp_m else 999
            p_pos = 999
            for nm in clause_people[0].aliases + [clause_people[0].canonical_name or ""]:
                if nm:
                    pm = re.search(rf"(?<!\w){re.escape(nm)}(?!\w)", clause, re.IGNORECASE)
                    if pm and pm.start() < p_pos:
                        p_pos = pm.start()
            subject_eid = "user" if fp_pos < p_pos else clause_people[0].entity_id
        elif has_pronoun and not has_first_person:
            pm = _THIRD_PERSON_PRONOUN_RE.search(clause)
            resolved_eid, is_ambig = self._resolve_subject_token(
                pm.group(0) if pm else "dia",
                known_people=known_people,
                default_third_party=default_third_party,
            )
            if not is_ambig:
                subject_eid = resolved_eid
        elif has_first_person and has_pronoun:
            fp_m = _FIRST_PERSON_SUBJECT_RE.search(clause)
            pr_m = _THIRD_PERSON_PRONOUN_RE.search(clause)
            if fp_m and pr_m and fp_m.start() < pr_m.start():
                subject_eid = "user"
            elif pr_m:
                resolved_eid, is_ambig = self._resolve_subject_token(
                    pr_m.group(0),
                    known_people=known_people,
                    default_third_party=default_third_party,
                )
                if not is_ambig:
                    subject_eid = resolved_eid

        if subject_eid is None:
            return

        # Extract predicate attributes cleanly onto the resolved subject
        negated = bool(re.search(r"\b(?:bukan|tidak|nggak|gak|ga|tak)\b", clause, re.IGNORECASE))
        target_ref = (
            self._participants[default_third_party].display_ref
            if (subject_eid == "user" and default_third_party and default_third_party in self._participants)
            else None
        )

        hm = _HEALTH_PRED_RE.search(clause)
        if hm:
            val = _normalize_predicate_for_entity(
                hm.group("val"), subject_is_user=(subject_eid == "user"), target_ref=target_ref
            )
            self._upsert_fact(
                subject_eid,
                attribute="health_context",
                value=val,
                polarity="negated" if negated else "affirmed",
                source="explicit_user_statement",
                confidence=1.0,
            )

        am = _ACTIVITY_PRED_RE.search(clause)
        if am and not _ASKED_VALUE_RE.search(am.group("val")):
            val = _normalize_predicate_for_entity(
                am.group("val"), subject_is_user=(subject_eid == "user"), target_ref=target_ref
            )
            self._upsert_fact(
                subject_eid,
                attribute="current_activity",
                value=val,
                polarity="negated" if negated else "affirmed",
                source="explicit_user_statement",
                confidence=1.0,
            )

        em = _EMOTION_PRED_RE.search(clause)
        if em and not hm:
            val = _normalize_predicate_for_entity(
                em.group("val"), subject_is_user=(subject_eid == "user"), target_ref=target_ref
            )
            self._upsert_fact(
                subject_eid,
                attribute="current_emotional_state",
                value=val,
                polarity="negated" if negated else "affirmed",
                source="explicit_user_statement",
                confidence=1.0,
            )

    def _extract_user_plan(self, text: str, *, default_third_party: Optional[str]) -> None:
        m = _USER_PLAN_RE.search(text)
        if not m:
            return
        time_part = _clean(m.group("time"), max_len=30)
        action_raw = _clean(m.group("action"), max_len=90)
        if not action_raw:
            return
        target_ref = (
            self._participants[default_third_party].display_ref
            if (default_third_party and default_third_party in self._participants)
            else None
        )
        # Check ambiguity if enclitic '-nya' used with multiple active third parties
        if _THIRD_PERSON_ENCLITIC_RE.search(action_raw) and not target_ref and len(self._recent_third_party_ids) >= 2:
            cands = [self._participants[eid].display_ref for eid in self._recent_third_party_ids[-3:] if eid in self._participants]
            self._ambiguous_pronoun_hint = (
                f"Rencana '{action_raw}' belum jelas merujuk ke {' atau '.join(cands)}."
            )
        norm_action = _normalize_predicate_for_entity(
            action_raw, subject_is_user=True, target_ref=target_ref
        )
        desc = f"{norm_action} ({time_part})" if time_part else norm_action
        if _norm(desc) not in {_norm(pl["description"]) for pl in self._user_plans if pl.get("status") == "active"}:
            self._user_plans.append(
                {
                    "description": desc,
                    "temporal": "planned",
                    "source": "explicit_user_statement",
                    "turn_index": self._turn_count,
                    "status": "active",
                }
            )
            if target_ref and any(k in norm_action.lower() for k in ("rumah", "ketemu", "temui", "jenguk")):
                self._add_unknown(f"Apa yang akan terjadi saat kunjungan/pertemuan dengan {target_ref}")

    def _extract_interaction_state(self, text: str, *, default_third_party: Optional[str]) -> None:
        target_id = default_third_party or self._active_third_party_id
        target_ref = (
            self._participants[target_id].display_ref
            if (target_id and target_id in self._participants)
            else "pihak terkait"
        )
        if _RECIPROCAL_RESOLVED_RE.search(text):
            for inter in self._interactions:
                if inter.status == "active":
                    inter.status = "superseded"
            self._interactions.append(
                InteractionFact(
                    participants=("user", target_id) if target_id else ("user",),
                    description=f"Pengguna dan {target_ref} sudah berdamai / baikan (sesuai pernyataan terbaru pengguna).",
                    temporal="current",
                    source="explicit_user_statement",
                    turn_index=self._turn_count,
                    status="active",
                )
            )
            self._resolve_unknown("siapa yang marah")
            return

        if _RECIPROCAL_DISAGREEMENT_RE.search(text):
            desc = (
                f"Pengguna dan {target_ref} sedang mengalami perselisihan/marahan "
                "(JANGAN langsung mengasumsikan pengguna yang marah kecuali dinyatakan eksplisit)."
            )
            if not any(i.status == "active" and "marahan" in i.description.lower() for i in self._interactions):
                self._interactions.append(
                    InteractionFact(
                        participants=("user", target_id) if target_id else ("user",),
                        description=desc,
                        temporal="current",
                        source="explicit_user_statement",
                        turn_index=self._turn_count,
                        status="active",
                    )
                )
            # Track explicit unknowns until clarified by user
            has_angry_clarified = any(
                f.attribute == "current_emotional_state" and "marah" in f.value.lower() and f.status == "active"
                for p in self._participants.values()
                for f in p.facts
            )
            if not has_angry_clarified:
                self._add_unknown("Siapa yang marah dan penyebab perselisihan belum dijelaskan")
            else:
                self._add_unknown(f"Penyebab {target_ref} marah belum dijelaskan")

    # ------------------------------------------------------------------
    # Compact Grounded Context Card Builder (Section 7)
    # ------------------------------------------------------------------

    def build_context_card(self) -> str:
        """Build a compact grounded CURRENT CONVERSATION CONTEXT card for Qwen3.5.

        Returns empty string when no active working facts exist (never bloats irrelevant turns).
        """
        if not self.has_grounded_state():
            return ""

        lines: list[str] = ["CURRENT CONVERSATION CONTEXT"]

        # 1. USER facts & plans
        user_part = self._participants.get("user")
        user_bullets: list[str] = []
        if user_part:
            for f in user_part.active_facts():
                prefix = "BUKAN " if (f.polarity == "negated" and not f.value.lower().startswith("bukan")) else ""
                corr_tag = " [koreksi pengguna]" if f.source == "explicit_user_correction" else ""
                remark = f" ({f.remark})" if f.remark else ""
                user_bullets.append(f"- {prefix}{f.value}{remark}{corr_tag}.")
        for pl in self._user_plans:
            if pl.get("status") == "active":
                user_bullets.append(f"- Rencana pengguna: {pl['description']}.")
        if user_bullets:
            lines.append("USER:")
            if self._active_speaker:
                lines.append(f"- Pembicara aktif: {self._active_speaker}.")
            lines.extend(user_bullets[:5])

        # 2. THIRD-PARTY participants
        preferred_refs: list[str] = []
        for eid, part in self._participants.items():
            if eid == "user":
                continue
            active_f = part.active_facts()
            if not active_f and eid != self._active_third_party_id:
                continue
            role_label = _RELATIONSHIP_ROLE_MAP.get(
                part.role.replace("user_", ""), "THIRD_PARTY_PERSON"
            )
            lines.append(f"{role_label}:")
            if part.canonical_name:
                lines.append(f"- Canonical name: {part.canonical_name}.")
            if part.preferred_reference:
                lines.append(f"- Preferred alias: {part.preferred_reference}.")
                preferred_refs.append(part.preferred_reference)
            elif part.canonical_name:
                preferred_refs.append(part.canonical_name)
            for f in active_f[:4]:
                prefix = "BUKAN " if (f.polarity == "negated" and not f.value.lower().startswith("bukan")) else ""
                src_note = (
                    " (diklarifikasi pengguna)"
                    if f.source == "explicit_user_correction"
                    else f" (menurut pengguna{'; ' + f.remark if f.remark else ''})"
                )
                lines.append(f"- {prefix}{f.value}{src_note}.")

        # 3. KNOWN INTERACTION
        active_inter = [i for i in self._interactions if i.status == "active"]
        if active_inter:
            lines.append("KNOWN INTERACTION:")
            for inter in active_inter[-2:]:
                lines.append(f"- {inter.description}")

        # 4. CHRONOLOGY (when explicitly corrected)
        active_chrono = [c for c in self._chronology_notes if c.status == "active"]
        if active_chrono:
            lines.append("CHRONOLOGY:")
            for c in active_chrono[-2:]:
                lines.append(f"- {c.value}.")

        # 5. UNKNOWN
        if self._unknowns:
            lines.append("UNKNOWN:")
            for u in self._unknowns[:3]:
                lines.append(f"- {u}.")

        # 6. Grounding instructions (crisp Indonesian + exact headers for Qwen3.5 adherence)
        lines.append("INSTRUCTIONS:")
        lines.append("- Pertahankan subjek persis (USER vs PIHAK KETIGA vs ASSISTANT); jangan tertukar.")
        if preferred_refs:
            lines.append(
                f"- BATAS ASISTEN: Kamu CASSANDRA (AI), BUKAN {preferred_refs[0]}; "
                "jangan mengaku berada di lokasi fisik atau menunggu/bertemu fisik."
            )
            lines.append(f"- Panggil pihak ketiga secara natural dengan \"{preferred_refs[0]}\" dan kata ganti tunggal \"dia\".")
        lines.append('- Do NOT claim assistant experiences (jangan pernah bilang "aku juga lelah/sibuk/magang/sakit").')
        lines.append("- JANGAN mengarang penyebab, motif (seperti iri/stres/butuh waktu sendiri), atau perasaan yang ada di daftar UNKNOWN.")
        if self._last_correction_note:
            lines.append(f"- TERIMA KOREKSI PENGGUNA LANGSUNG: {self._last_correction_note} Akui singkat tanpa berdebat atau menebak alasan.")
        else:
            lines.append("- Jika pengguna mengoreksi fakta, akui singkat dan lanjutkan sesuai fakta terbaru.")

        return "\n".join(lines)
