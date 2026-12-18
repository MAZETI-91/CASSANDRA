"""Deterministic Personal Fact & Identity Resolver for CASSANDRA (M4.2.1).

Answers direct factual questions about the user's stored local memories,
assistant identity questions ("siapa namamu?"), combined identity questions
("namaku siapa dan siapa namamu?"), and identity corrections ("nama saya bukan
namamu") deterministically from verified, active, non-expired SQLite records.

Guarantees:
- Reads ONLY active, non-expired memories from ``MemoryManager``.
- Re-validates values through ``MemoryPolicy`` (never bypasses privacy gates).
- Maintains a strict boundary: ``assistant.identity = CASSANDRA`` vs
  ``user.identity = verified profile.name``.
- Never fabricates missing facts; responds honestly when a fact is unknown.
- Never guesses when conflicting active records exist; asks user to clarify.
- Leaves complex personal advice/reflective questions and ordinary conversation
  untouched for standard retrieval-augmented LLM inference.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from continual_learning.memory.memory_manager import (
    MemoryItem,
    MemoryManager,
    parse_iso_utc,
)
from continual_learning.memory.memory_policy import (
    MemoryCategory,
    MemoryPolicy,
    MemoryStatus,
)
from core.birth_dates import (
    calculate_age_years,
    calculate_birth_date_schedule,
    extract_inline_birth_date_from_text,
    format_birth_date_id,
)
from core.deliberate_response import decompose_user_intent

logger = logging.getLogger(__name__)

ASSISTANT_NAME = "CASSANDRA"


class PersonalFactIntent(str, Enum):
    """Structured intents mapped directly to canonical local SQLite memory keys."""

    IDENTITY_CORRECTION = "identity_correction"
    COMBINED_IDENTITY_LOOKUP = "combined_identity_lookup"
    ASSISTANT_IDENTITY_LOOKUP = "assistant_identity_lookup"
    FULL_NAME_LOOKUP = "full_name_lookup"
    PREFERRED_NAME_LOOKUP = "preferred_name_lookup"
    PERSONAL_NAME_LOOKUP = "personal_name_lookup"
    BIRTH_DATE_LOOKUP = "birth_date_lookup"
    AGE_CALCULATION = "age_calculation"
    NEXT_BIRTHDAY_LOOKUP = "next_birthday_lookup"
    SENSITIVE_ADDRESS_LOOKUP = "sensitive_address_lookup"
    PERSONAL_IDENTITY_SUMMARY = "personal_identity_summary"
    EDUCATION_INSTITUTION_LOOKUP = "education_institution_lookup"
    EDUCATION_MAJOR_LOOKUP = "education_major_lookup"
    WORK_ROLE_LOOKUP = "work_role_lookup"
    LOCATION_LOOKUP = "location_lookup"
    PROJECT_LOOKUP = "project_lookup"
    PREFERENCE_LOOKUP = "preference_lookup"


INTENT_TO_MEMORY_KEYS: dict[PersonalFactIntent, tuple[str, ...]] = {
    PersonalFactIntent.IDENTITY_CORRECTION: ("profile.name",),
    PersonalFactIntent.COMBINED_IDENTITY_LOOKUP: ("profile.name",),
    PersonalFactIntent.ASSISTANT_IDENTITY_LOOKUP: (),
    PersonalFactIntent.FULL_NAME_LOOKUP: ("profile.full_name", "profile.name"),
    PersonalFactIntent.PREFERRED_NAME_LOOKUP: ("profile.preferred_name", "profile.name"),
    PersonalFactIntent.PERSONAL_NAME_LOOKUP: ("profile.preferred_name", "profile.name"),
    PersonalFactIntent.BIRTH_DATE_LOOKUP: ("profile.birth_date", "profile.birthday"),
    PersonalFactIntent.AGE_CALCULATION: ("profile.birth_date",),
    PersonalFactIntent.NEXT_BIRTHDAY_LOOKUP: ("profile.birth_date", "profile.birthday"),
    PersonalFactIntent.SENSITIVE_ADDRESS_LOOKUP: ("sensitive.home_address",),
    PersonalFactIntent.PERSONAL_IDENTITY_SUMMARY: (
        "profile.name",
        "profile.location",
        "education.major",
        "education.institution",
        "education.current_semester",
        "education.current",
        "experience.internship.program",
        "experience.internship.role",
        "experience.internship.responsibilities",
        "work.role",
    ),
    PersonalFactIntent.EDUCATION_INSTITUTION_LOOKUP: (
        "education.institution",
        "education.current",
    ),
    PersonalFactIntent.EDUCATION_MAJOR_LOOKUP: (
        "education.major",
        "education.current",
    ),
    PersonalFactIntent.WORK_ROLE_LOOKUP: ("work.role",),
    PersonalFactIntent.LOCATION_LOOKUP: ("profile.location",),
    PersonalFactIntent.PROJECT_LOOKUP: ("project.*",),
    PersonalFactIntent.PREFERENCE_LOOKUP: ("preference.*",),
}


@dataclass(frozen=True)
class PersonalFactResolution:
    """Outcome of attempting deterministic personal fact resolution."""

    matched: bool
    intent: Optional[PersonalFactIntent] = None
    target_keys: tuple[str, ...] = ()
    resolved_values: tuple[str, ...] = ()
    memory_ids: tuple[str, ...] = ()
    response_text: str = ""
    status: str = "not_matched"  # 'not_matched', 'resolved', 'unknown', 'ambiguous_conflict'


# --- Identity correction & combined/assistant identity patterns ---

_IDENTITY_CORRECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:nama(?:ku|\s+(?:saya|aku)))\s+(?:bukan(?:lah)?\s+(?:nama(?:mu|\s+kamu)|cassandra)"
        r"|(?:ber)?beda\s+dengan\s+nama(?:mu|\s+kamu))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:itu\s+nama(?:mu|\s+kamu)\s*,?\s*bukan\s+nama(?:ku|\s+(?:saya|aku))"
        r"|bukan\s+cassandra\s*,?\s*(?:itu\s+)?nama(?:mu|\s+kamu)"
        r"|my\s+name\s+is\s+not\s+(?:your\s+name|cassandra)"
        r"|my\s+name\s+is\s+different\s+from\s+yours)\b",
        re.IGNORECASE,
    ),
)

_COMBINED_IDENTITY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:(?:siapa\s+)?nama(?:ku|\s+(?:saya|aku))(?:\s+siapa)?)\b.*\b(?:(?:siapa\s+)?nama(?:mu|\s+kamu)(?:\s+siapa)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:(?:siapa\s+)?nama(?:mu|\s+kamu)(?:\s+siapa)?)\b.*\b(?:(?:siapa\s+)?nama(?:ku|\s+(?:saya|aku))(?:\s+siapa)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:what(?:'s|\s+is)\s+my\s+name)\b.*\b(?:what(?:'s|\s+is)\s+your\s+name)\b",
        re.IGNORECASE,
    ),
)

_ASSISTANT_IDENTITY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:(?:tolong|coba|boleh)\s+)?(?:sebut(?:in|kan)?\s+)?"
        r"(?:siapa\s+nama(?:mu|\s+kamu)|nama(?:mu|\s+kamu)\s+siapa"
        r"|siapa\s+kamu|kamu\s+siapa"
        r"|what(?:'s|\s+is)\s+your\s+name|who\s+are\s+you)\s*[?!.]*\s*$",
        re.IGNORECASE,
    ),
)

# --- Direct user personal fact patterns (allow natural conversational preambles) ---

_FULL_NAME_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:sebut(?:in|kan)?\s+(?:siapa\s+|apa\s+)?nama\s+(?:lengkap|panjang|resmi)(?:ku|\s+(?:saya|aku))"
        r"|(?:siapa|apa)\s+(?:ya\s+)?nama\s+(?:lengkap|panjang|resmi)(?:ku|\s+(?:saya|aku))"
        r"|nama\s+(?:lengkap|panjang|resmi)(?:ku|\s+(?:saya|aku))\s+(?:siapa|apa)"
        r"|(?:kamu\s+)?(?:masih\s+)?(?:ingat|inget|tahu|tau)\s+(?:nggak\s+|gak\s+|ga\s+|tidak\s+)?(?:siapa\s+|apa\s+)?nama\s+(?:lengkap|panjang|resmi)(?:ku|\s+(?:saya|aku))"
        r"|what(?:'s|\s+is)\s+my\s+full\s+name)\b",
        re.IGNORECASE,
    ),
)

_PREFERRED_NAME_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:nama\s+panggilan(?:ku|\s+(?:saya|aku))\s+(?:siapa|apa)"
        r"|(?:siapa|apa)\s+nama\s+panggilan(?:ku|\s+(?:saya|aku))"
        r"|sebut(?:in|kan)?\s+nama\s+panggilan(?:ku|\s+(?:saya|aku))"
        r"|kamu\s+(?:harus|biasa|sebaiknya)?\s*(?:mang?gil|panggil)\s+(?:aku|saya)\s+(?:apa|siapa)"
        r"|what\s+should\s+you\s+call\s+me)\b",
        re.IGNORECASE,
    ),
)

_BIRTH_DATE_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:(?:berapa|kapan|apa)\s+(?:ya\s+)?(?:tanggal|tgl\.?)\s+lahir(?:ku|\s+(?:saya|aku))"
        r"|(?:tanggal|tgl\.?)\s+lahir(?:ku|\s+(?:saya|aku))\s+(?:berapa|kapan|apa)"
        r"|sebut(?:in|kan)?\s+(?:tanggal|tgl\.?)\s+lahir(?:ku|\s+(?:saya|aku))"
        r"|(?:kamu\s+)?(?:masih\s+)?(?:ingat|inget|tahu|tau)\s+(?:nggak\s+|gak\s+|ga\s+|tidak\s+)?(?:tanggal|tgl\.?)\s+lahir(?:ku|\s+(?:saya|aku))"
        r"|kapan\s+(?:aku|saya)\s+lahir"
        r"|(?:aku|saya)\s+lahir\s+(?:tanggal|tgl\.?)\s+berapa"
        r"|(?:kapan|tanggal\s+berapa)\s+(?:ulang\s*tahun|ultah)(?:ku|\s+(?:saya|aku))"
        r"|(?:ulang\s*tahun|ultah)(?:ku|\s+(?:saya|aku))\s+(?:kapan|tanggal\s+berapa)"
        r"|when\s+was\s+i\s+born|what(?:'s|\s+is)\s+my\s+(?:date\s+of\s+birth|birth\s*date|birthday)|when\s+is\s+my\s+birthday)\b",
        re.IGNORECASE,
    ),
)

_AGE_CALCULATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:berapa\s+(?:ya\s+)?(?:umur|usia)(?:ku|\s+(?:saya|aku))(?:\s+(?:sekarang|saat\s+ini))?"
        r"|(?:umur|usia)(?:ku|\s+(?:saya|aku))(?:\s+(?:sekarang|saat\s+ini))?\s+berapa"
        r"|(?:sekarang|saat\s+ini)\s+(?:aku|saya)\s+(?:umur|usia)\s+berapa"
        r"|(?:aku|saya)\s+(?:sekarang|saat\s+ini)?\s*(?:umur|usia)\s+berapa"
        r"|how\s+old\s+am\s+i)\b",
        re.IGNORECASE,
    ),
)

_NEXT_BIRTHDAY_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:kapan\s+(?:ulang\s*tahun|ultah)(?:ku|\s+(?:saya|aku))?\s+(?:berikutnya|selanjutnya|yang\s+akan\s+datang)"
        r"|(?:ulang\s*tahun|ultah)(?:ku|\s+(?:saya|aku))?\s+(?:berikutnya|selanjutnya)\s*(?:kapan|tanggal\s+berapa)?"
        r"|when\s+is\s+my\s+next\s+birthday)\b",
        re.IGNORECASE,
    ),
)

_SENSITIVE_ADDRESS_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:(?:apa|di\s*mana)\s+alamat(?:\s+rumah)?(?:ku|\s+(?:saya|aku))(?:\s+yang\s+(?:pernah\s+)?(?:ku|aku|saya)\s*simpan)?"
        r"|alamat(?:\s+rumah)?(?:ku|\s+(?:saya|aku))(?:\s+yang\s+(?:ku|aku|saya)?\s*simpan)?\s+(?:apa|di\s*mana)"
        r"|sebut(?:in|kan)?\s+alamat(?:\s+rumah)?(?:ku|\s+(?:saya|aku))?(?:\s+yang\s+(?:pernah\s+)?(?:ku|aku|saya)?\s*simpan)?"
        r"|kamu\s+(?:masih\s+)?(?:ingat|simpan|tahu)\s+alamat(?:\s+rumah)?(?:ku|\s+(?:saya|aku))"
        r"|what(?:'s|\s+is)\s+my\s+(?:saved\s+|home\s+)?address)\b",
        re.IGNORECASE,
    ),
)

_NAME_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "sebutin namaku", "coba sebutin namaku", "Test pengetahuanmu dulu nih, coba sebutin namaku."
    re.compile(
        r"\b(?:sebut(?:in|kan)?|katakan|bilang)\s+(?:siapa\s+)?nama(?:ku|\s+(?:saya|aku))\b",
        re.IGNORECASE,
    ),
    # "siapa namaku?", "siapa nama saya?", "nama saya siapa?", "kamu ingat namaku?"
    re.compile(
        r"\b(?:siapa\s+nama(?:ku|\s+(?:saya|aku))"
        r"|nama(?:ku|\s+(?:saya|aku))\s+siapa"
        r"|(?:kamu\s+)?(?:masih\s+)?(?:ingat|tahu|tau)\s+(?:siapa\s+)?nama(?:ku|\s+(?:saya|aku))"
        r"|what(?:'s|\s+is)\s+my\s+name"
        r"|do\s+you\s+(?:know|remember)\s+my\s+name"
        r"|tell\s+me\s+my\s+name|say\s+my\s+name)\b",
        re.IGNORECASE,
    ),
)

_IDENTITY_SUMMARY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:siapa\s+(?:aku|saya)(?:\s+ini)?|aku\s+(?:ini\s+)?siapa"
        r"|who\s+am\s+i"
        r"|apa\s+(?:saja\s+)?yang\s+kamu\s+(?:tahu|ingat|simpan)\s+tentang(?:ku|\s+(?:aku|saya))"
        r"|what\s+do\s+you\s+(?:know|remember)\s+about\s+me)\s*[?!.]*\s*$",
        re.IGNORECASE,
    ),
)

_INSTITUTION_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:(?:aku|saya)\s+(?:kuliah|studi|belajar)\s+di\s*mana"
        r"|di\s*mana\s+(?:aku|saya)\s+kuliah"
        r"|sebut(?:in|kan)?\s+(?:nama\s+)?(?:kampus|universitas|univ|institusi)(?:ku|\s+(?:saya|aku))"
        r"|(?:nama\s+)?(?:kampus|universitas|univ|institusi)(?:ku|\s+(?:saya|aku))\s+(?:apa|di\s*mana)"
        r"|(?:apa|di\s*mana)\s+(?:nama\s+)?(?:kampus|universitas|univ)(?:ku|\s+(?:saya|aku))"
        r"|where\s+do\s+i\s+study"
        r"|what\s+(?:university|college|school)\s+do\s+i\s+(?:attend|go\s+to))\b",
        re.IGNORECASE,
    ),
)

_MAJOR_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:(?:aku|saya)\s+(?:kuliah\s+|mengambil\s+|ambil\s+)?(?:program\s+studi|jurusan|prodi)\s+apa"
        r"|(?:program\s+studi|jurusan|prodi)(?:\s+kuliah)?(?:ku|\s+(?:saya|aku))\s+apa"
        r"|apa\s+(?:program\s+studi|jurusan|prodi)(?:\s+kuliah)?(?:ku|\s+(?:saya|aku))"
        r"|sebut(?:in|kan)?\s+(?:program\s+studi|jurusan|prodi)(?:ku|\s+(?:saya|aku))"
        r"|what(?:'s|\s+is)\s+my\s+major"
        r"|what\s+am\s+i\s+(?:studying|majoring\s+in))\b",
        re.IGNORECASE,
    ),
)

_WORK_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:tolong\s+|coba\s+)?(?:sebut(?:in|kan)?\s+)?"
        r"(?:(?:aku|saya)\s+(?:bekerja|kerja)\s+(?:sebagai\s+)?apa"
        r"|(?:pekerjaan|profesi)(?:ku|\s+(?:saya|aku))\s+apa"
        r"|apa\s+(?:pekerjaan|profesi)(?:ku|\s+(?:saya|aku))"
        r"|what(?:'s|\s+is)\s+my\s+job"
        r"|what\s+do\s+i\s+do\s+for\s+(?:work|a\s+living))\s*[?!.]*\s*$",
        re.IGNORECASE,
    ),
)

_LOCATION_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:(?:aku|saya)\s+tinggal\s+di\s*mana"
        r"|di\s*mana\s+(?:aku|saya)\s+tinggal"
        r"|domisili(?:ku|\s+(?:saya|aku))\s+di\s*mana"
        r"|where\s+do\s+i\s+live)\s*[?!.]*\s*$",
        re.IGNORECASE,
    ),
)

_PROJECT_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:(?:apa\s+)?proyek\s+(?:apa\s+)?yang\s+(?:sedang\s+|lagi\s+)?(?:aku|saya)\s+kerjakan"
        r"|(?:aku|saya)\s+(?:sedang|lagi)\s+(?:mengerjakan|bikin|bangun)\s+proyek\s+apa"
        r"|apa\s+proyek(?:ku|\s+(?:saya|aku))"
        r"|sebut(?:in|kan)?\s+proyek(?:ku|\s+(?:saya|aku))"
        r"|what\s+projects?\s+am\s+i\s+working\s+on)\b",
        re.IGNORECASE,
    ),
)

_PREFERENCE_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:tolong\s+|coba\s+)?(?:sebut(?:in|kan)?\s+)?"
        r"(?:apa\s+(?:saja\s+)?preferensi(?:\s+komunikasi)?(?:ku|\s+(?:saya|aku))"
        r"|preferensi(?:\s+komunikasi)?(?:ku|\s+(?:saya|aku))\s+apa(?:\s+saja)?"
        r"|gaya\s+(?:jawaban|komunikasi)\s+apa\s+yang\s+(?:aku|saya)\s+(?:suka|minta)"
        r"|what\s+(?:communication\s+)?preferences?\s+have\s+i\s+stated)\s*[?!.]*\s*$",
        re.IGNORECASE,
    ),
)

# Advice/reflective cues that indicate a complex conversational question (should go to LLM + RAG)
_COMPLEX_ADVICE_CUE_RE = re.compile(
    r"\b(?:menurutmu|bagaimana\s+cara|gimana\s+cara|langkah\s+kecil|saran(?:mu)?|tips|strategi"
    r"|bantu\s+aku\s+(?:mengatur|merencanakan|memilih)|how\s+should\s+i|any\s+advice)\b",
    re.IGNORECASE,
)

_LEGACY_EDU_SPLIT_RE = re.compile(
    r"^\s*(?:(?:program\s+studi|jurusan|prodi)\s+)?(.+?)\s+(?:di|at)\s+([A-Za-z0-9][A-Za-z0-9\s.\-&']{1,60})\s*$",
    re.IGNORECASE,
)


def parse_legacy_education_value(value: str) -> tuple[Optional[str], Optional[str]]:
    """Safely parse legacy combined ``education.current`` values like 'teknik informatika di UDINUS'."""
    cleaned = (value or "").strip()
    if not cleaned:
        return None, None
    m = _LEGACY_EDU_SPLIT_RE.match(cleaned)
    if m:
        major_raw = m.group(1).strip(" ,.-")
        inst_raw = m.group(2).strip(" ,.-")
        if major_raw and inst_raw:
            return major_raw, inst_raw
    return None, None


class PersonalFactResolver:
    """Deterministically resolves direct personal fact, identity, and correction queries."""

    def __init__(
        self,
        manager: MemoryManager,
        policy: Optional[MemoryPolicy] = None,
    ) -> None:
        self._manager = manager
        self._policy = policy or manager.policy

    @staticmethod
    def detect_intent(user_message: str) -> Optional[PersonalFactIntent]:
        """Classify whether a user message is a direct personal fact/identity/correction query."""
        text = (user_message or "").strip()
        if not text or len(text) > 200:
            return None

        # Complex advice/reflection questions belong to retrieval-augmented LLM generation
        if _COMPLEX_ADVICE_CUE_RE.search(text):
            return None

        # Multi-intent queries (e.g. "Siapa nama lengkapku, aku kuliah di mana, dan semester berapa?")
        # or inline DOB calculation prompts MUST NOT be hijacked into a partial single-slot reply!
        decomp = decompose_user_intent(text)
        if decomp.is_multi_intent or extract_inline_birth_date_from_text(text) is not None:
            return None

        # Check highest-specificity identity intents first
        for intent, patterns in (
            (PersonalFactIntent.IDENTITY_CORRECTION, _IDENTITY_CORRECTION_PATTERNS),
            (PersonalFactIntent.COMBINED_IDENTITY_LOOKUP, _COMBINED_IDENTITY_PATTERNS),
            (PersonalFactIntent.ASSISTANT_IDENTITY_LOOKUP, _ASSISTANT_IDENTITY_PATTERNS),
            (PersonalFactIntent.FULL_NAME_LOOKUP, _FULL_NAME_LOOKUP_PATTERNS),
            (PersonalFactIntent.PREFERRED_NAME_LOOKUP, _PREFERRED_NAME_LOOKUP_PATTERNS),
            (PersonalFactIntent.NEXT_BIRTHDAY_LOOKUP, _NEXT_BIRTHDAY_LOOKUP_PATTERNS),
            (PersonalFactIntent.BIRTH_DATE_LOOKUP, _BIRTH_DATE_LOOKUP_PATTERNS),
            (PersonalFactIntent.AGE_CALCULATION, _AGE_CALCULATION_PATTERNS),
            (PersonalFactIntent.SENSITIVE_ADDRESS_LOOKUP, _SENSITIVE_ADDRESS_LOOKUP_PATTERNS),
            (PersonalFactIntent.PERSONAL_NAME_LOOKUP, _NAME_LOOKUP_PATTERNS),
            (PersonalFactIntent.PERSONAL_IDENTITY_SUMMARY, _IDENTITY_SUMMARY_PATTERNS),
            (PersonalFactIntent.EDUCATION_INSTITUTION_LOOKUP, _INSTITUTION_LOOKUP_PATTERNS),
            (PersonalFactIntent.EDUCATION_MAJOR_LOOKUP, _MAJOR_LOOKUP_PATTERNS),
            (PersonalFactIntent.WORK_ROLE_LOOKUP, _WORK_LOOKUP_PATTERNS),
            (PersonalFactIntent.LOCATION_LOOKUP, _LOCATION_LOOKUP_PATTERNS),
            (PersonalFactIntent.PROJECT_LOOKUP, _PROJECT_LOOKUP_PATTERNS),
            (PersonalFactIntent.PREFERENCE_LOOKUP, _PREFERENCE_LOOKUP_PATTERNS),
        ):
            if any(pat.search(text) for pat in patterns):
                return intent
        return None

    def _get_verified_active_items(
        self,
        *,
        now_dt: datetime,
        category: Optional[str] = None,
        memory_key: Optional[str] = None,
    ) -> list[MemoryItem]:
        """Return ONLY active, non-expired, MemoryPolicy-compliant items."""
        items = self._manager.list_memories(
            category=category,
            status=MemoryStatus.ACTIVE.value,
            include_expired_sweep=True,
            now_utc=now_dt,
            limit=100,
        )
        verified: list[MemoryItem] = []
        for item in items:
            if memory_key is not None and item.memory_key != memory_key:
                continue
            if item.status != MemoryStatus.ACTIVE.value:
                continue
            if item.expires_at:
                exp_dt = parse_iso_utc(item.expires_at)
                if exp_dt is not None and exp_dt <= now_dt:
                    continue
            if self._policy.contains_sensitive_or_prohibited_content(
                f"{item.memory_key}: {item.memory_value}"
            ) is not None:
                continue
            if self._policy.is_temporary_emotion_only(item.memory_value, item.category):
                continue
            verified.append(item)
        return verified

    @staticmethod
    def _detect_conflict(items: list[MemoryItem]) -> Optional[list[str]]:
        """Return distinct values if multiple conflicting active records exist for one key."""
        seen: dict[str, str] = {}
        for item in items:
            norm = re.sub(r"\s+", " ", item.memory_value.strip()).lower()
            if norm not in seen:
                seen[norm] = item.memory_value.strip()
        if len(seen) > 1:
            return list(seen.values())
        return None

    def _record_access(
        self, memory_ids: tuple[str, ...], request_id: Optional[str]
    ) -> None:
        if not memory_ids:
            return
        try:
            self._manager.record_memory_access(
                memory_ids,
                request_id=request_id,
                access_type="personal_fact_lookup",
                scores={mid: 1.0 for mid in memory_ids},
            )
        except Exception as exc:
            logger.warning("Failed to record personal fact access log: %s", exc)

    def _name_from_profile(
        self, intent: PersonalFactIntent, target_keys: tuple[str, ...], template: str
    ) -> Optional[PersonalFactResolution]:
        """Answer with the selected profile's own name when no memory holds it yet."""
        name = self._manager.active_profile.preferred_name
        if not name:
            return None
        return PersonalFactResolution(
            matched=True,
            intent=intent,
            target_keys=target_keys,
            resolved_values=(name,),
            response_text=template.format(name=name),
            status="resolved",
        )

    def resolve(
        self,
        user_message: str,
        *,
        request_id: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> PersonalFactResolution:
        """Resolve a direct personal fact/identity/correction query deterministically."""
        intent = self.detect_intent(user_message)
        if intent is None:
            return PersonalFactResolution(matched=False)

        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        target_keys = INTENT_TO_MEMORY_KEYS[intent]

        # 0A. Assistant identity lookup ("siapa namamu?")
        if intent == PersonalFactIntent.ASSISTANT_IDENTITY_LOOKUP:
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=(),
                resolved_values=(ASSISTANT_NAME,),
                memory_ids=(),
                response_text=f"Namaku {ASSISTANT_NAME}.",
                status="resolved",
            )

        # 0B. Identity correction ("Nama saya bukan namamu." / "Namaku bukan Cassandra.")
        if intent == PersonalFactIntent.IDENTITY_CORRECTION:
            items = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.PROFILE.value,
                memory_key="profile.name",
            )
            if not items:
                from_profile = self._name_from_profile(
                    intent, target_keys, "Betul, kamu {name} dan aku CASSANDRA. Maaf tadi tertukar."
                )
                if from_profile is not None:
                    return from_profile
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    response_text=(
                        f"Betul, maaf. Namaku {ASSISTANT_NAME}, sedangkan namamu "
                        "belum kuketahui. Siapa namamu?"
                    ),
                    status="unknown",
                )
            conflict = self._detect_conflict(items)
            if conflict is not None:
                joined = " atau ".join(f'"{v}"' for v in conflict[:3])
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    resolved_values=tuple(conflict),
                    memory_ids=tuple(i.memory_id for i in items),
                    response_text=(
                        f"Betul, aku {ASSISTANT_NAME}. Di memori lokal ada lebih dari "
                        f"satu catatan namamu ({joined}). Nama mana yang benar?"
                    ),
                    status="ambiguous_conflict",
                )
            name = items[0].memory_value.strip()
            mids = (items[0].memory_id,)
            self._record_access(mids, request_id)
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                resolved_values=(name, ASSISTANT_NAME),
                memory_ids=mids,
                response_text=f"Betul, kamu {name} dan aku {ASSISTANT_NAME}. Maaf tadi tertukar.",
                status="resolved",
            )

        # 0C. Combined user + assistant identity ("Namaku siapa dan siapa namamu?")
        if intent == PersonalFactIntent.COMBINED_IDENTITY_LOOKUP:
            items = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.PROFILE.value,
                memory_key="profile.name",
            )
            if not items:
                from_profile = self._name_from_profile(
                    intent, target_keys, "Namamu {name}, sedangkan namaku CASSANDRA."
                )
                if from_profile is not None:
                    return from_profile
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    resolved_values=(ASSISTANT_NAME,),
                    response_text=(
                        f"Namaku {ASSISTANT_NAME}, sedangkan namamu belum kuketahui "
                        "di memori lokal."
                    ),
                    status="unknown",
                )
            conflict = self._detect_conflict(items)
            if conflict is not None:
                joined = " atau ".join(f'"{v}"' for v in conflict[:3])
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    resolved_values=tuple(conflict),
                    memory_ids=tuple(i.memory_id for i in items),
                    response_text=(
                        f"Namaku {ASSISTANT_NAME}. Untuk namamu, ada lebih dari satu "
                        f"catatan di memori lokal ({joined}). Mana yang benar?"
                    ),
                    status="ambiguous_conflict",
                )
            name = items[0].memory_value.strip()
            mids = (items[0].memory_id,)
            self._record_access(mids, request_id)
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                resolved_values=(name, ASSISTANT_NAME),
                memory_ids=mids,
                response_text=f"Namamu {name}, sedangkan namaku {ASSISTANT_NAME}.",
                status="resolved",
            )

        # 1A. Full legal name lookup ("siapa nama lengkapku?")
        if intent == PersonalFactIntent.FULL_NAME_LOOKUP:
            full_items = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.PROFILE.value,
                memory_key="profile.full_name",
            )
            if full_items:
                val = full_items[0].memory_value.strip()
                mids = (full_items[0].memory_id,)
                self._record_access(mids, request_id)
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    resolved_values=(val,),
                    memory_ids=mids,
                    response_text=f"Nama lengkapmu yang tersimpan adalah {val}.",
                    status="resolved",
                )
            # Fall back ONLY if profile.name has a multi-word name
            legacy = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.PROFILE.value,
                memory_key="profile.name",
            )
            if legacy and len(legacy[0].memory_value.strip().split()) >= 2:
                val = legacy[0].memory_value.strip()
                mids = (legacy[0].memory_id,)
                self._record_access(mids, request_id)
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    resolved_values=(val,),
                    memory_ids=mids,
                    response_text=f"Nama lengkapmu yang tersimpan adalah {val}.",
                    status="resolved",
                )
            # Fall back to active_profile.full_name when populated
            prof_full = (getattr(self._manager.active_profile, "full_name", None) or "").strip()
            if prof_full and len(prof_full.split()) >= 2:
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    resolved_values=(prof_full,),
                    memory_ids=(),
                    response_text=f"Nama lengkapmu yang tersimpan adalah {prof_full}.",
                    status="resolved",
                )
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                response_text="Aku belum menyimpan nama lengkapmu di memori lokal saat ini.",
                status="unknown",
            )

        # 1B. Preferred calling name lookup ("nama panggilanku siapa?" / "kamu harus manggil aku apa?")
        if intent == PersonalFactIntent.PREFERRED_NAME_LOOKUP:
            pref_items = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.PROFILE.value,
                memory_key="profile.preferred_name",
            )
            if not pref_items:
                pref_items = self._get_verified_active_items(
                    now_dt=now_dt,
                    category=MemoryCategory.PROFILE.value,
                    memory_key="profile.name",
                )
            if not pref_items:
                from_profile = self._name_from_profile(
                    intent, target_keys, "Nama panggilanmu {name}."
                )
                if from_profile is not None:
                    return from_profile
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    response_text="Aku belum menyimpan nama panggilanmu di memori lokal saat ini.",
                    status="unknown",
                )
            val = pref_items[0].memory_value.strip()
            mids = (pref_items[0].memory_id,)
            self._record_access(mids, request_id)
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                resolved_values=(val,),
                memory_ids=mids,
                response_text=f"Nama panggilanmu {val}.",
                status="resolved",
            )

        # 1B2. Birth date / birthday lookup ("Berapa tanggal lahirku?", "Kapan aku lahir?", "Kapan ulang tahunku?")
        if intent == PersonalFactIntent.BIRTH_DATE_LOOKUP:
            dob_items = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.PROFILE.value,
                memory_key="profile.birth_date",
            )
            if dob_items:
                iso_val = dob_items[0].memory_value.strip()
                disp = format_birth_date_id(iso_val)
                mids = (dob_items[0].memory_id,)
                self._record_access(mids, request_id)
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=("profile.birth_date",),
                    resolved_values=(iso_val,),
                    memory_ids=mids,
                    response_text=f"Tanggal lahirmu adalah {disp}.",
                    status="resolved",
                )
            bday_items = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.PROFILE.value,
                memory_key="profile.birthday",
            )
            if bday_items:
                iso_val = bday_items[0].memory_value.strip()
                disp = format_birth_date_id(iso_val)
                mids = (bday_items[0].memory_id,)
                self._record_access(mids, request_id)
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=("profile.birthday",),
                    resolved_values=(iso_val,),
                    memory_ids=mids,
                    response_text=f"Ulang tahunmu yang tersimpan adalah {disp} (tahun lahir belum tersimpan).",
                    status="resolved",
                )
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                response_text="Aku belum menyimpan tanggal lahirmu di memori lokal saat ini.",
                status="unknown",
            )

        # 1B3. Dynamic age calculation from canonical profile.birth_date + active runtime date (NEVER stale static age)
        if intent == PersonalFactIntent.AGE_CALCULATION:
            dob_items = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.PROFILE.value,
                memory_key="profile.birth_date",
            )
            if dob_items:
                iso_val = dob_items[0].memory_value.strip()
                age_years = calculate_age_years(iso_val, on_date=now_dt.date())
                if age_years is not None:
                    disp = format_birth_date_id(iso_val)
                    mids = (dob_items[0].memory_id,)
                    self._record_access(mids, request_id)
                    return PersonalFactResolution(
                        matched=True,
                        intent=intent,
                        target_keys=("profile.birth_date",),
                        resolved_values=(iso_val, str(age_years)),
                        memory_ids=mids,
                        response_text=f"Berdasarkan tanggal lahirmu ({disp}), umurmu saat ini {age_years} tahun.",
                        status="resolved",
                    )
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=("profile.birth_date",),
                response_text="Aku belum menyimpan tanggal lahir lengkapmu (dengan tahun), jadi belum bisa menghitung umurmu secara pasti.",
                status="unknown",
            )

        # 1B4. Deterministic next-birthday calculation (single-slot: "Kapan ulang tahunku berikutnya?")
        if intent == PersonalFactIntent.NEXT_BIRTHDAY_LOOKUP:
            dob_items = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.PROFILE.value,
                memory_key="profile.birth_date",
            ) or self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.PROFILE.value,
                memory_key="profile.birthday",
            )
            if dob_items:
                iso_val = dob_items[0].memory_value.strip()
                sched = calculate_birth_date_schedule(iso_val, on_date=now_dt.date())
                if sched is not None and sched.next_birthday_display_id:
                    mids = (dob_items[0].memory_id,)
                    self._record_access(mids, request_id)
                    age_clause = (
                        f" (saat itu kamu akan berusia {sched.age_at_next_birthday} tahun)"
                        if sched.age_at_next_birthday is not None
                        else ""
                    )
                    return PersonalFactResolution(
                        matched=True,
                        intent=intent,
                        target_keys=(dob_items[0].memory_key,),
                        resolved_values=(iso_val, sched.next_birthday_iso or ""),
                        memory_ids=mids,
                        response_text=(
                            f"Ulang tahunmu berikutnya jatuh pada {sched.next_birthday_display_id}{age_clause}."
                        ),
                        status="resolved",
                    )
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                response_text="Aku belum menyimpan tanggal lahirmu di memori lokal, jadi belum bisa menghitung ulang tahun berikutnya.",
                status="unknown",
            )

        # 1C. Explicitly saved sensitive home address lookup (DPAPI decrypt on direct demand ONLY)
        if intent == PersonalFactIntent.SENSITIVE_ADDRESS_LOOKUP:
            try:
                sens = self._manager.longitudinal.get_active_sensitive_value("home_address")
            except Exception as exc:
                logger.warning("Sensitive address lookup unavailable: %s", exc)
                sens = None
            if sens is None:
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    response_text=(
                        "Aku belum menyimpan alamat rumahmu di memori lokal. "
                        "Kalau kamu mau aku menyimpannya secara terenkripsi di perangkat ini, "
                        "cukup bilang secara langsung."
                    ),
                    status="unknown",
                )
            label, plaintext_addr = sens
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                resolved_values=(plaintext_addr,),
                memory_ids=(),
                response_text=f"{label} yang tersimpan secara terenkripsi di memori lokal adalah {plaintext_addr}.",
                status="resolved",
            )

        # 1. Name lookup (prefers profile.preferred_name over legacy profile.name)
        if intent == PersonalFactIntent.PERSONAL_NAME_LOOKUP:
            items = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.PROFILE.value,
                memory_key="profile.preferred_name",
            )
            if not items:
                items = self._get_verified_active_items(
                    now_dt=now_dt,
                    category=MemoryCategory.PROFILE.value,
                    memory_key="profile.name",
                )
            if not items:
                items = self._get_verified_active_items(
                    now_dt=now_dt,
                    category=MemoryCategory.PROFILE.value,
                    memory_key="profile.full_name",
                )
            if not items:
                from_profile = self._name_from_profile(
                    intent, target_keys, "Namamu {name}."
                )
                if from_profile is not None:
                    return from_profile
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    response_text="Aku belum menyimpan namamu di memori lokal saat ini.",
                    status="unknown",
                )
            conflict = self._detect_conflict(items)
            if conflict is not None:
                joined = " atau ".join(f'"{v}"' for v in conflict[:3])
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    resolved_values=tuple(conflict),
                    memory_ids=tuple(i.memory_id for i in items),
                    response_text=(
                        f"Ada lebih dari satu catatan nama di memori lokal ({joined}). "
                        "Nama mana yang ingin kamu gunakan?"
                    ),
                    status="ambiguous_conflict",
                )
            name = items[0].memory_value.strip()
            mids = (items[0].memory_id,)
            self._record_access(mids, request_id)
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                resolved_values=(name,),
                memory_ids=mids,
                response_text=f"Namamu {name}.",
                status="resolved",
            )

        # 2. Education institution lookup (supports direct key + legacy education.current)
        if intent == PersonalFactIntent.EDUCATION_INSTITUTION_LOOKUP:
            items = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.EDUCATION.value,
                memory_key="education.institution",
            )
            if items:
                conflict = self._detect_conflict(items)
                if conflict is not None:
                    joined = " atau ".join(f'"{v}"' for v in conflict[:3])
                    return PersonalFactResolution(
                        matched=True,
                        intent=intent,
                        target_keys=target_keys,
                        resolved_values=tuple(conflict),
                        memory_ids=tuple(i.memory_id for i in items),
                        response_text=(
                            f"Ada beberapa catatan kampus yang berbeda di memori lokal ({joined}). "
                            "Mana yang paling sesuai saat ini?"
                        ),
                        status="ambiguous_conflict",
                    )
                inst = items[0].memory_value.strip()
                mids = (items[0].memory_id,)
                self._record_access(mids, request_id)
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    resolved_values=(inst,),
                    memory_ids=mids,
                    response_text=f"Kamu kuliah di {inst}.",
                    status="resolved",
                )

            legacy = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.EDUCATION.value,
                memory_key="education.current",
            )
            for item in legacy:
                _maj, inst = parse_legacy_education_value(item.memory_value)
                if inst:
                    mids = (item.memory_id,)
                    self._record_access(mids, request_id)
                    return PersonalFactResolution(
                        matched=True,
                        intent=intent,
                        target_keys=target_keys,
                        resolved_values=(inst,),
                        memory_ids=mids,
                        response_text=f"Kamu kuliah di {inst}.",
                        status="resolved",
                    )

            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                response_text="Aku belum menyimpan informasi kampus atau tempat kuliahmu di memori lokal.",
                status="unknown",
            )

        # 3. Education major lookup (supports direct key + legacy education.current)
        if intent == PersonalFactIntent.EDUCATION_MAJOR_LOOKUP:
            items = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.EDUCATION.value,
                memory_key="education.major",
            )
            if items:
                conflict = self._detect_conflict(items)
                if conflict is not None:
                    joined = " atau ".join(f'"{v}"' for v in conflict[:3])
                    return PersonalFactResolution(
                        matched=True,
                        intent=intent,
                        target_keys=target_keys,
                        resolved_values=tuple(conflict),
                        memory_ids=tuple(i.memory_id for i in items),
                        response_text=(
                            f"Ada beberapa catatan program studi yang berbeda di memori lokal ({joined}). "
                            "Mana yang benar saat ini?"
                        ),
                        status="ambiguous_conflict",
                    )
                major = items[0].memory_value.strip()
                mids = (items[0].memory_id,)
                self._record_access(mids, request_id)
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    resolved_values=(major,),
                    memory_ids=mids,
                    response_text=f"Kamu mengambil program studi {major}.",
                    status="resolved",
                )

            legacy = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.EDUCATION.value,
                memory_key="education.current",
            )
            for item in legacy:
                maj, _inst = parse_legacy_education_value(item.memory_value)
                if maj:
                    mids = (item.memory_id,)
                    self._record_access(mids, request_id)
                    return PersonalFactResolution(
                        matched=True,
                        intent=intent,
                        target_keys=target_keys,
                        resolved_values=(maj,),
                        memory_ids=mids,
                        response_text=f"Kamu mengambil program studi {maj}.",
                        status="resolved",
                    )

            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                response_text="Aku belum menyimpan informasi program studi atau jurusanmu di memori lokal.",
                status="unknown",
            )

        # 4. Work role lookup
        if intent == PersonalFactIntent.WORK_ROLE_LOOKUP:
            items = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.WORK.value,
                memory_key="work.role",
            )
            if not items:
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    response_text="Aku belum menyimpan informasi pekerjaanmu di memori lokal.",
                    status="unknown",
                )
            conflict = self._detect_conflict(items)
            if conflict is not None:
                joined = " atau ".join(f'"{v}"' for v in conflict[:3])
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    resolved_values=tuple(conflict),
                    memory_ids=tuple(i.memory_id for i in items),
                    response_text=f"Ada beberapa catatan pekerjaan di memori lokal ({joined}). Mana yang aktif saat ini?",
                    status="ambiguous_conflict",
                )
            role = items[0].memory_value.strip()
            mids = (items[0].memory_id,)
            self._record_access(mids, request_id)
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                resolved_values=(role,),
                memory_ids=mids,
                response_text=f"Berdasarkan memori lokal, pekerjaanmu adalah {role}.",
                status="resolved",
            )

        # 5. Location lookup
        if intent == PersonalFactIntent.LOCATION_LOOKUP:
            items = self._get_verified_active_items(
                now_dt=now_dt,
                category=MemoryCategory.PROFILE.value,
                memory_key="profile.location",
            )
            if not items:
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    response_text="Aku belum menyimpan informasi tempat tinggalmu di memori lokal.",
                    status="unknown",
                )
            loc = items[0].memory_value.strip()
            mids = (items[0].memory_id,)
            self._record_access(mids, request_id)
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                resolved_values=(loc,),
                memory_ids=mids,
                response_text=f"Berdasarkan memori lokal, kamu tinggal di {loc}.",
                status="resolved",
            )

        # 6. Active projects lookup
        if intent == PersonalFactIntent.PROJECT_LOOKUP:
            items = self._get_verified_active_items(
                now_dt=now_dt, category=MemoryCategory.PROJECT.value
            )
            if not items:
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    response_text="Aku belum menyimpan catatan proyek yang sedang kamu kerjakan di memori lokal.",
                    status="unknown",
                )
            vals = tuple(i.memory_value.strip() for i in items[:4])
            mids = tuple(i.memory_id for i in items[:4])
            self._record_access(mids, request_id)
            if len(vals) == 1:
                text = f"Proyek yang tercatat sedang kamu kerjakan adalah {vals[0]}."
            else:
                listed = "; ".join(vals)
                text = f"Proyek yang tercatat di memori lokal: {listed}."
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                resolved_values=vals,
                memory_ids=mids,
                response_text=text,
                status="resolved",
            )

        # 7. Communication preferences lookup
        if intent == PersonalFactIntent.PREFERENCE_LOOKUP:
            items = self._get_verified_active_items(
                now_dt=now_dt, category=MemoryCategory.PREFERENCE.value
            )
            if not items:
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    response_text="Aku belum menyimpan preferensi komunikasi khusus di memori lokal.",
                    status="unknown",
                )
            vals = tuple(i.memory_value.strip() for i in items[:4])
            mids = tuple(i.memory_id for i in items[:4])
            self._record_access(mids, request_id)
            listed = "; ".join(vals)
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                resolved_values=vals,
                memory_ids=mids,
                response_text=f"Preferensi komunikasi yang tersimpan di memori lokal: {listed}.",
                status="resolved",
            )

        # 8. Identity summary ("siapa aku?" / "who am i?")
        if intent == PersonalFactIntent.PERSONAL_IDENTITY_SUMMARY:
            all_active = self._get_verified_active_items(now_dt=now_dt)
            by_key: dict[str, list[MemoryItem]] = {}
            for item in all_active:
                by_key.setdefault(item.memory_key, []).append(item)

            parts: list[str] = []
            used_ids: list[str] = []
            used_vals: list[str] = []

            if "profile.name" in by_key:
                conflict = self._detect_conflict(by_key["profile.name"])
                if conflict is not None:
                    joined = " atau ".join(f'"{v}"' for v in conflict[:3])
                    return PersonalFactResolution(
                        matched=True,
                        intent=intent,
                        target_keys=target_keys,
                        resolved_values=tuple(conflict),
                        memory_ids=tuple(i.memory_id for i in by_key["profile.name"]),
                        response_text=(
                            f"Ada lebih dari satu catatan nama di memori lokal ({joined}). "
                            "Nama mana yang benar?"
                        ),
                        status="ambiguous_conflict",
                    )
                item = by_key["profile.name"][0]
                parts.append(f"namamu {item.memory_value.strip()}")
                used_ids.append(item.memory_id)
                used_vals.append(item.memory_value.strip())
            elif self._manager.active_profile.preferred_name:
                used_vals.append(self._manager.active_profile.preferred_name)
                parts.append(f"namamu {used_vals[0]}")

            major_val: Optional[str] = None
            inst_val: Optional[str] = None
            if "education.major" in by_key:
                item = by_key["education.major"][0]
                major_val = item.memory_value.strip()
                used_ids.append(item.memory_id)
                used_vals.append(major_val)
            if "education.institution" in by_key:
                item = by_key["education.institution"][0]
                inst_val = item.memory_value.strip()
                used_ids.append(item.memory_id)
                used_vals.append(inst_val)
            if major_val is None and inst_val is None and "education.current" in by_key:
                item = by_key["education.current"][0]
                parts.append(f"kuliah {item.memory_value.strip()}")
                used_ids.append(item.memory_id)
                used_vals.append(item.memory_value.strip())
            elif major_val and inst_val:
                parts.append(f"mahasiswa program studi {major_val} di {inst_val}")
            elif major_val:
                parts.append(f"program studi {major_val}")
            elif inst_val:
                parts.append(f"kuliah di {inst_val}")

            if "education.current_semester" in by_key:
                item = by_key["education.current_semester"][0]
                parts.append(f"saat ini di {item.memory_value.strip()}")
                used_ids.append(item.memory_id)
                used_vals.append(item.memory_value.strip())

            if "experience.internship.program" in by_key:
                item = by_key["experience.internship.program"][0]
                prog_val = item.memory_value.strip()
                prog_desc = (
                    f"{prog_val} ({item.detail})"
                    if item.detail and item.detail.lower() not in prog_val.lower()
                    else prog_val
                )
                parts.append(f"mengikuti program magang {prog_desc}")
                used_ids.append(item.memory_id)
                used_vals.append(prog_val)

            if "experience.internship.role" in by_key:
                item = by_key["experience.internship.role"][0]
                parts.append(f"berperan sebagai {item.memory_value.strip()}")
                used_ids.append(item.memory_id)
                used_vals.append(item.memory_value.strip())

            if "experience.internship.responsibilities" in by_key:
                item = by_key["experience.internship.responsibilities"][0]
                parts.append(f"dengan tanggung jawab {item.memory_value.strip()}")
                used_ids.append(item.memory_id)
                used_vals.append(item.memory_value.strip())

            if "work.role" in by_key:
                item = by_key["work.role"][0]
                parts.append(f"bekerja sebagai {item.memory_value.strip()}")
                used_ids.append(item.memory_id)
                used_vals.append(item.memory_value.strip())

            if "profile.location" in by_key:
                item = by_key["profile.location"][0]
                parts.append(f"tinggal di {item.memory_value.strip()}")
                used_ids.append(item.memory_id)
                used_vals.append(item.memory_value.strip())

            if not parts:
                return PersonalFactResolution(
                    matched=True,
                    intent=intent,
                    target_keys=target_keys,
                    response_text="Aku belum menyimpan informasi identitas pribadimu di memori lokal.",
                    status="unknown",
                )

            mids_tuple = tuple(dict.fromkeys(used_ids))
            self._record_access(mids_tuple, request_id)
            summary = ", ".join(parts)
            return PersonalFactResolution(
                matched=True,
                intent=intent,
                target_keys=target_keys,
                resolved_values=tuple(used_vals),
                memory_ids=mids_tuple,
                response_text=f"Berdasarkan memori lokal yang tersimpan: {summary}.",
                status="resolved",
            )

        return PersonalFactResolution(matched=False)
