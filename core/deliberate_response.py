"""Deliberate Response, Multi-Intent Decomposition & Bounded Completeness Validation for CASSANDRA.

Extends CASSANDRA's existing Adaptive Conversation Intelligence (ACI) without replacing it:
- Three explicit response-depth policies:
  * ``QUICK``: greetings, brief acknowledgments, single straightforward factual lookups.
  * ``DELIBERATE``: multi-part questions, multi-fact retrieval, deterministic date/age
    calculations, coding/debugging tasks, comparisons, multi-tool turns.
  * ``DEEP``: complex research, multi-step planning, detailed technical analysis,
    hybrid Personal Memory + External Web (Exa) synthesis.
- Typed multi-intent decomposition producing ``required_answer_slots`` prior to retrieval.
- Deterministic date/age/next-birthday computation via ``core.birth_dates`` (never stores
  derived age as a static memory fact).
- Bounded ``AnswerCompletenessValidator`` checking structured requirements (not superficial
  response length) and triggering at most ONE controlled revision (``MAX_REVISIONS = 1``).
- Strict non-leakage guard: hidden thought channels are never exposed or persisted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Any, Mapping, Optional, Sequence

from core.birth_dates import (
    BirthDateSchedule,
    calculate_birth_date_schedule,
    extract_inline_birth_date_from_text,
    format_birth_date_id,
    get_local_current_date,
)

MAX_PLANNING_ITERATIONS = 2
MAX_COMPLETENESS_REVISIONS = 1

_HIDDEN_THOUGHT_LEAK_RE = re.compile(
    r"<\|channel>thought|<channel\|>|<think>|</think>|<\|think\|>",
    re.IGNORECASE,
)


class ResponseDepthTier(str, Enum):
    """Three deliberate processing tiers layered cleanly over CASSANDRA's ACI."""

    QUICK = "QUICK"
    DELIBERATE = "DELIBERATE"
    DEEP = "DEEP"


@dataclass(frozen=True)
class AnswerSlot:
    """One typed required answer component decomposed from the user's request."""

    slot_id: str
    label_id: str
    domain: str  # personal_memory | person_memory | date_calculation | coding | analysis | external_research | hybrid_synthesis | conversational
    required_memory_keys: tuple[str, ...] = ()
    subject: str = "DEVICE_OWNER"  # DEVICE_OWNER | THIRD_PARTY_PERSON | GENERAL | HYBRID
    deterministic_value: Optional[str] = None
    expected_markers: tuple[str, ...] = ()
    required: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "label_id": self.label_id,
            "domain": self.domain,
            "required_memory_keys": list(self.required_memory_keys),
            "subject": self.subject,
            "has_deterministic_value": self.deterministic_value is not None,
            "required": self.required,
        }


@dataclass(frozen=True)
class IntentDecomposition:
    """Structured multi-intent plan produced once before retrieval & generation."""

    user_message: str
    depth_tier: ResponseDepthTier
    required_slots: tuple[AnswerSlot, ...]
    needs_personal_retrieval: bool
    needs_date_calculation: bool
    needs_external_research: bool
    needs_coding_analysis: bool
    is_hybrid_personal_external: bool
    is_brief_social_or_ack: bool
    inline_birth_date_iso: Optional[str] = None
    planning_steps: tuple[str, ...] = ()
    reason: str = ""

    @property
    def intent_count(self) -> int:
        return max(1, len(self.required_slots)) if self.required_slots else 1

    @property
    def is_multi_intent(self) -> bool:
        return len(self.required_slots) >= 2

    @property
    def requested_memory_keys(self) -> tuple[str, ...]:
        seen: list[str] = []
        for s in self.required_slots:
            for k in s.required_memory_keys:
                if k and k not in seen:
                    seen.append(k)
        return tuple(seen)

    def to_dict(self) -> dict[str, Any]:
        return {
            "depth_tier": self.depth_tier.value,
            "detected_intent_count": self.intent_count,
            "is_multi_intent": self.is_multi_intent,
            "required_answer_slots": [s.to_dict() for s in self.required_slots],
            "needs_personal_retrieval": self.needs_personal_retrieval,
            "needs_date_calculation": self.needs_date_calculation,
            "needs_external_research": self.needs_external_research,
            "needs_coding_analysis": self.needs_coding_analysis,
            "is_hybrid_personal_external": self.is_hybrid_personal_external,
            "planning_steps": list(self.planning_steps),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SlotCheckOutcome:
    """Validation outcome for one required answer slot."""

    slot_id: str
    label_id: str
    covered: bool
    detail: str = ""


@dataclass(frozen=True)
class PerspectiveContext:
    """Actual speaker and subject identity context for perspective consistency validation.

    Used by ``check_perspective_consistency()`` and ``validate_answer_completeness()``
    so perspective checks follow grounded speaker/subject roles rather than simplistic
    global pronoun replacement.
    """

    assistant_name: str = "CASSANDRA"
    speaker_role: str = "owner"  # owner | known_person | guest | unknown
    speaker_name: str = ""
    speaker_aliases: tuple[str, ...] = ()
    owner_name: str = ""
    owner_full_name: str = ""
    owner_fact_values: tuple[str, ...] = ()
    third_party_names: tuple[str, ...] = ()
    third_party_fact_values: tuple[str, ...] = ()
    subject_scope: str = ""  # DEVICE_OWNER | THIRD_PARTY_PERSON | BOTH | GENERAL | ""
    user_message: str = ""


@dataclass(frozen=True)
class PerspectiveViolation:
    """One concrete speaker/subject perspective error detected in a draft reply."""

    code: str
    detail: str
    excerpt: str = ""


@dataclass(frozen=True)
class PerspectiveCheckResult:
    """Outcome of speaker- and subject-aware perspective validation."""

    passed: bool
    violations: tuple[PerspectiveViolation, ...] = ()
    revision_instruction: str = ""

    @property
    def violation_messages(self) -> tuple[str, ...]:
        return tuple(f"{v.code}: {v.detail}" for v in self.violations)


@dataclass(frozen=True)
class CompletenessValidationResult:
    """Structured outcome of AnswerCompletenessValidator prior to final delivery."""

    passed: bool
    needs_revision: bool
    covered_slots: tuple[str, ...]
    missing_slots: tuple[str, ...]
    slot_outcomes: tuple[SlotCheckOutcome, ...]
    issues: tuple[str, ...]
    answered_with_question_only: bool = False
    has_thought_leakage: bool = False
    perspective_passed: bool = True
    perspective_violations: tuple[str, ...] = ()
    revision_instruction: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "needs_revision": self.needs_revision,
            "covered_slots": list(self.covered_slots),
            "missing_slots": list(self.missing_slots),
            "issues": list(self.issues),
            "answered_with_question_only": self.answered_with_question_only,
            "has_thought_leakage": self.has_thought_leakage,
            "perspective_passed": self.perspective_passed,
            "perspective_violations": list(self.perspective_violations),
        }


@dataclass(frozen=True)
class DeliberateTurnTelemetry:
    """Developer-safe per-turn deliberation telemetry (NEVER contains hidden thought traces)."""

    response_depth: str
    detected_intent_count: int
    required_answer_slots: tuple[str, ...]
    retrieval_operations: tuple[str, ...]
    tool_rounds: int
    validation_passed: bool
    validation_missing_slots: tuple[str, ...]
    revision_count: int
    total_preparation_time_ms: float
    thinking_enabled_for_turn: bool
    date_calculation_used: bool = False
    phases_executed: tuple[str, ...] = ()
    perspective_passed: bool = True
    perspective_violations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "response_depth": self.response_depth,
            "detected_intent_count": self.detected_intent_count,
            "required_answer_slots": list(self.required_answer_slots),
            "retrieval_operations": list(self.retrieval_operations),
            "tool_rounds": self.tool_rounds,
            "validation_result": "passed" if self.validation_passed else "incomplete",
            "validation_passed": self.validation_passed,
            "validation_missing_slots": list(self.validation_missing_slots),
            "revision_count": self.revision_count,
            "total_preparation_time_ms": round(float(self.total_preparation_time_ms), 2),
            "thinking_enabled_for_turn": self.thinking_enabled_for_turn,
            "date_calculation_used": self.date_calculation_used,
            "phases_executed": list(self.phases_executed),
            "perspective_passed": self.perspective_passed,
            "perspective_violations": list(self.perspective_violations),
        }


# ---------------------------------------------------------------------------
# Pattern Library for Multi-Intent Slot Decomposition
# ---------------------------------------------------------------------------

_BRIEF_SOCIAL_OR_ACK_RE = re.compile(
    r"^\s*(?:hai|halo|hello|hi|hey|hei|pagi|selamat\s+(?:pagi|siang|sore|malam)"
    r"|terima\s+kasih|makasih|makasi|thanks|thank\s+you|thx"
    r"|oke+|ok|sip|siap|mantap|keren|baik|paham|mengerti|good\s+night|selamat\s+tidur)"
    r"(?:[\s,!.]*(?:cassandra|cas|candra|ya|yah|banget|banyak|sekali|bro|kak|juga|deh|nih|dong))*[\s!?.~]*$",
    re.IGNORECASE,
)

# Personal owner memory slot cues
_SLOT_FULL_NAME_RE = re.compile(
    r"\b(?:nama\s+(?:lengkap|panjang|resmi)(?:ku|\s+(?:saya|aku))|my\s+full\s+name)\b",
    re.IGNORECASE,
)
_SLOT_PREF_NAME_RE = re.compile(
    r"\b(?:nama\s+panggilan(?:ku|\s+(?:saya|aku))|(?:siapa\s+)?nama(?:ku|\s+(?:saya|aku))\b(?!\s*(?:lengkap|panjang|resmi))|what(?:'s|\s+is)\s+my\s+name)\b",
    re.IGNORECASE,
)
_SLOT_UNIVERSITY_RE = re.compile(
    r"\b(?:(?:aku|saya)\s+(?:sekarang\s+)?(?:kuliah|studi|belajar)\s+di\s*mana"
    r"|di\s*mana\s+(?:aku|saya)\s+(?:sekarang\s+)?kuliah"
    r"|(?:nama\s+)?(?:kampus|universitas|univ|institusi)(?:ku|\s+(?:saya|aku))"
    r"|where\s+do\s+i\s+study)\b",
    re.IGNORECASE,
)
_SLOT_MAJOR_RE = re.compile(
    r"\b(?:(?:program\s+studi|prodi|jurusan)(?:\s+kuliah)?(?:ku|\s+(?:saya|aku))"
    r"|(?:aku|saya|gue)\s+(?:sekarang\s+)?(?:ambil|mengambil)\s+(?:program\s+studi|prodi|jurusan)\s+apa"
    r"|my\s+major)\b",
    re.IGNORECASE,
)
_SLOT_SEMESTER_RE = re.compile(
    r"\b(?:(?:sekarang\s+)?semester\s+berapa|semester(?:ku|\s+(?:saya|aku))\s+berapa|what\s+semester)\b",
    re.IGNORECASE,
)
_SLOT_INTERNSHIP_RE = re.compile(
    r"\b(?:(?:program\s+)?magang(?:ku|\s+(?:saya|aku))(?:\s+(?:apa|di\s*mana))?|internship(?:ku)?|peran(?:ku)?\s+di\s+magang)\b",
    re.IGNORECASE,
)
_SLOT_PROJECT_RE = re.compile(
    r"\b(?:proyek|projek|project)(?:ku|\s+(?:saya|aku)|(?:\s+yang\s+(?:sedang|lagi)\s+(?:aku|saya)\s+kerjakan))\b",
    re.IGNORECASE,
)
_SLOT_WORK_RE = re.compile(
    r"\b(?:(?:pekerjaan|profesi)(?:ku|\s+(?:saya|aku))|(?:aku|saya)\s+(?:bekerja|kerja)\s+(?:sebagai\s+)?apa|my\s+job)\b",
    re.IGNORECASE,
)
_SLOT_LOCATION_RE = re.compile(
    r"\b(?:(?:aku|saya)\s+tinggal\s+di\s*mana|di\s*mana\s+(?:aku|saya)\s+tinggal|domisili(?:ku|\s+(?:saya|aku))|where\s+do\s+i\s+live)\b",
    re.IGNORECASE,
)
_SLOT_HOBBIES_RE = re.compile(
    r"\b(?:hobi(?:ku|\s+(?:saya|aku))|my\s+hobb(?:y|ies))\b",
    re.IGNORECASE,
)

# Date-of-birth, age & next-birthday cues
_SLOT_BIRTH_DATE_RE = re.compile(
    r"\b(?:(?:aku|saya)\s+lahir\s+(?:di\s+)?(?:tanggal|tgl\.?)\s+berapa"
    r"|(?:berapa|kapan|apa)\s+(?:tanggal|tgl\.?)\s+lahir(?:ku|\s+(?:saya|aku))"
    r"|(?:tanggal|tgl\.?)\s+lahir(?:ku|\s+(?:saya|aku))\s+(?:berapa|kapan|apa)"
    r"|kapan\s+(?:aku|saya)\s+lahir"
    r"|when\s+was\s+i\s+born|my\s+(?:date\s+of\s+birth|birth\s*date))\b",
    re.IGNORECASE,
)
_SLOT_CURRENT_AGE_RE = re.compile(
    r"\b(?:berapa\s+(?:ya\s+)?(?:umur|usia)(?:ku|\s+(?:saya|aku))(?:\s+(?:sekarang|saat\s+ini))?"
    r"|(?:umur|usia)(?:ku|\s+(?:saya|aku))(?:\s+(?:sekarang|saat\s+ini))?\s+berapa"
    r"|(?:aku|saya)\s+(?:sekarang\s+)?(?:umur|usia)\s+berapa"
    r"|how\s+old\s+am\s+i)\b",
    re.IGNORECASE,
)
_SLOT_NEXT_BIRTHDAY_RE = re.compile(
    r"\b(?:kapan\s+(?:ulang\s*tahun|ultah)(?:ku|\s+(?:saya|aku))?\s*(?:berikutnya|selanjutnya|yang\s+akan\s+datang|nanti)"
    r"|(?:ulang\s*tahun|ultah)(?:ku|\s+(?:saya|aku))?\s+(?:berikutnya|selanjutnya)\s*(?:kapan|tanggal\s+berapa)?"
    r"|when\s+is\s+my\s+next\s+birthday|next\s+birthday)\b",
    re.IGNORECASE,
)

# Coding / debugging deliverable cues
_CODE_SIGNAL_RE = re.compile(
    r"(?:```|\bdef\s+\w+\s*\(|\bclass\s+\w+|\bfunction\s+\w+|\breturn\b|\bimport\s+\w+|\bconst\s+\w+|\bselect\s+.+\bfrom\b|\bbug\b|\berror\b|\bexception\b|\btraceback\b|\bpython\b|\btypescript\b|\brust\b|\bsql\b|\bpytest\b|\bunit\s+test\b)",
    re.IGNORECASE,
)
_SLOT_FIND_BUG_RE = re.compile(
    r"\b(?:temukan\s+bug|cari\s+bug|identifikasi\s+bug|apa\s+bug(?:nya)?|kesalahan(?:\s+pada)?\s+kode|find\s+(?:the\s+)?bug)\b",
    re.IGNORECASE,
)
_SLOT_ROOT_CAUSE_RE = re.compile(
    r"\b(?:jelas(?:in|kan)\s+(?:akar\s+)?penyebab(?:nya)?|penyebab(?:\s+utama)?(?:\s+masalah(?:nya|ini)?)?|akar\s+masalah(?:nya)?|kenapa\s+(?:error|gagal|salah|bisa\s+gagal)|explain\s+(?:the\s+)?(?:cause|why)|root\s+cause)\b",
    re.IGNORECASE,
)
_SLOT_SOLUTION_RE = re.compile(
    r"\b(?:beri(?:kan)?\s+solusi(?:nya)?|solusi(?:\s+praktis)?(?:nya)?|cara\s+mengatasi(?:nya)?|rekomendasi\s+perbaikan|provide\s+(?:a\s+)?solution)\b",
    re.IGNORECASE,
)
_SLOT_FIXED_CODE_RE = re.compile(
    r"\b(?:perbaiki(?:\s+kode(?:nya)?)?|benerin(?:\s+kode(?:nya)?)?|kode\s+(?:yang\s+benar|perbaikan)|fix\s+(?:it|the\s+(?:bug|code))|corrected\s+code)\b",
    re.IGNORECASE,
)
_SLOT_IMPL_EXAMPLE_RE = re.compile(
    r"\b(?:(?:buat(?:kan)?|beri(?:kan)?|tunjuk(?:kan)?)\s+(?:contoh\s+)?(?:singkat\s+)?(?:alur\s+)?implementasi(?:nya)?|contoh\s+(?:kode|implementasi|penggunaan)|implementation\s+example)\b",
    re.IGNORECASE,
)
_SLOT_TEST_EXAMPLE_RE = re.compile(
    r"\b(?:(?:beri(?:kan)?|buat(?:kan)?|tulis(?:kan)?)\s+(?:contoh\s+)?(?:unit\s+)?(?:test|pengujian|tes)(?:\s*case)?|contoh\s+(?:test|pengujian)|unit\s+test|test\s+example)\b",
    re.IGNORECASE,
)

# Hybrid Personal + External Research cues
_SLOT_PERSONAL_MEMORY_REF_RE = re.compile(
    r"\b(?:apa\s+yang\s+kamu\s+(?:ingat|tahu|tau|simpan)\s+(?:tentang|soal)|berdasarkan\s+(?:memori|yang\s+kamu\s+ingat)|dari\s+yang\s+kamu\s+ingat)\b",
    re.IGNORECASE,
)
_SLOT_EXTERNAL_RESEARCH_RE = re.compile(
    r"\b(?:cari(?:kan)?\s+(?:info(?:rmasi)?|berita|perkembangan|tren|riset|update|artikel)\s+(?:terbaru|terkini|sekarang)?"
    r"|perkembangan\s+(?:terbaru|terkini)"
    r"|riset\s+(?:terbaru|terkini)"
    r"|tren\s+(?:terbaru|terkini)"
    r"|search\s+(?:for\s+)?(?:the\s+)?latest|latest\s+developments)\b",
    re.IGNORECASE,
)
_SLOT_SYNTHESIS_REL_RE = re.compile(
    r"\b(?:jelas(?:in|kan)\s+(?:hubungan(?:nya)?|keterkaitan(?:nya)?|relevansi(?:nya)?|kaitannya)"
    r"|bagaimana\s+(?:hubungan(?:nya)?|keterkaitan(?:nya)?|relevansi(?:nya)?)"
    r"|kaitkan\s+dengan|hubungannya\s+dengan|explain\s+(?:how\s+it\s+relates|the\s+connection|the\s+relationship))\b",
    re.IGNORECASE,
)

# Deep analysis / planning / comparison cues
_COMPARISON_RE = re.compile(
    r"\b(?:banding(?:kan|in)|perbedaan(?:\s+antara)?|pro\s+dan\s+kontra|kelebihan\s+dan\s+kekurangan|trade[\s-]?off|compare)\b",
    re.IGNORECASE,
)
_PLANNING_RE = re.compile(
    r"\b(?:buat(?:kan|in)?\s+(?:rencana|roadmap|strategi|arsitektur|tahapan)|susun\s+(?:rencana|strategi|langkah|tahapan)|multi[\s-]?step\s+plan|rencana\s+implementasi)\b",
    re.IGNORECASE,
)
_DETAILED_ANALYSIS_RE = re.compile(
    r"\b(?:analisis\s+(?:mendalam|teknis|lengkap)|evaluasi\s+(?:mendalam|lengkap)|bedah\s+(?:arsitektur|masalah)|secara\s+(?:mendalam|komprehensif|detail|rinci)|deep\s+analysis)\b",
    re.IGNORECASE,
)


def decompose_user_intent(
    user_message: str,
    *,
    known_person_names: Sequence[str] = (),
    has_history: bool = False,
    reference_date: Optional[date] = None,
) -> IntentDecomposition:
    """Decompose a user turn into typed required answer slots and select QUICK/DELIBERATE/DEEP."""
    text = (user_message or "").strip()
    if not text:
        return IntentDecomposition(
            user_message=text,
            depth_tier=ResponseDepthTier.QUICK,
            required_slots=(),
            needs_personal_retrieval=False,
            needs_date_calculation=False,
            needs_external_research=False,
            needs_coding_analysis=False,
            is_hybrid_personal_external=False,
            is_brief_social_or_ack=True,
            reason="empty",
        )

    # 0. Fast path: pure greetings / thank-you / brief acknowledgments -> QUICK (no overthinking!)
    if _BRIEF_SOCIAL_OR_ACK_RE.match(text):
        return IntentDecomposition(
            user_message=text,
            depth_tier=ResponseDepthTier.QUICK,
            required_slots=(),
            needs_personal_retrieval=False,
            needs_date_calculation=False,
            needs_external_research=False,
            needs_coding_analysis=False,
            is_hybrid_personal_external=False,
            is_brief_social_or_ack=True,
            reason="brief_social_or_ack",
        )

    slots: list[AnswerSlot] = []
    seen_ids: set[str] = set()

    def _add(slot: AnswerSlot) -> None:
        if slot.slot_id not in seen_ids:
            seen_ids.add(slot.slot_id)
            slots.append(slot)

    # Detect inline DOB in the message (read-only helper for Test D style calculations)
    ref_d = reference_date or get_local_current_date()
    inline_dob = extract_inline_birth_date_from_text(text, reference_date=ref_d)
    inline_dob_iso = inline_dob.iso_value if inline_dob is not None else None

    # Check if query targets a known third-party person vs explicitly mentions the owner ("aku"/"-ku")
    mentions_person = False
    for nm in known_person_names:
        clean_nm = (nm or "").strip()
        if len(clean_nm) >= 2 and re.search(rf"\b{re.escape(clean_nm)}\b", text, re.IGNORECASE):
            mentions_person = True
            break

    has_owner_first_person = bool(
        re.search(
            r"\b(?:aku|saya|gue|gw|diriku|punyaku|milikku|my|i)\b"
            r"|(?:nama|lengkap|panjang|panggilan|kampus|universitas|univ|jurusan|prodi|semester|magang|pekerjaan|profesi|domisili|hobi|lahir|umur|usia|ultah|ulang\s*tahun|proyek|projek|project)ku\b",
            text,
            re.IGNORECASE,
        )
    )
    is_third_party_only_query = bool(mentions_person and not has_owner_first_person)

    # 1. Owner personal memory slots (STRICTLY skipped when asking about a third-party person alone)
    if not is_third_party_only_query:
        if _SLOT_FULL_NAME_RE.search(text):
            _add(AnswerSlot("owner_full_name", "Nama lengkap pemilik", "personal_memory", ("profile.full_name", "profile.name")))
        elif _SLOT_PREF_NAME_RE.search(text):
            _add(AnswerSlot("owner_preferred_name", "Nama pemilik", "personal_memory", ("profile.preferred_name", "profile.name")))

        if _SLOT_UNIVERSITY_RE.search(text):
            _add(AnswerSlot("owner_university", "Tempat kuliah / universitas", "personal_memory", ("education.institution", "education.current")))
        if _SLOT_MAJOR_RE.search(text):
            _add(AnswerSlot("owner_major", "Program studi / jurusan", "personal_memory", ("education.major", "education.current")))
        if _SLOT_SEMESTER_RE.search(text):
            _add(AnswerSlot("owner_semester", "Semester saat ini", "personal_memory", ("education.current_semester",)))
        if _SLOT_INTERNSHIP_RE.search(text):
            _add(
                AnswerSlot(
                    "owner_internship",
                    "Program & peran magang",
                    "personal_memory",
                    ("experience.internship.program", "experience.internship.role", "experience.internship.responsibilities"),
                )
            )
        if _SLOT_WORK_RE.search(text):
            _add(AnswerSlot("owner_work", "Pekerjaan / profesi", "personal_memory", ("work.role",)))
        if _SLOT_LOCATION_RE.search(text):
            _add(AnswerSlot("owner_location", "Domisili", "personal_memory", ("profile.location",)))
        if _SLOT_HOBBIES_RE.search(text):
            _add(AnswerSlot("owner_hobbies", "Hobi", "personal_memory", ("profile.hobbies",)))

        # 2. Deterministic date / birth-date / age / next-birthday slots (owner)
        if _SLOT_BIRTH_DATE_RE.search(text):
            _add(AnswerSlot("birth_date", "Tanggal lahir", "date_calculation", ("profile.birth_date", "profile.birthday")))
        if _SLOT_CURRENT_AGE_RE.search(text):
            _add(AnswerSlot("current_age", "Umur saat ini", "date_calculation", ("profile.birth_date",)))
        if _SLOT_NEXT_BIRTHDAY_RE.search(text):
            _add(AnswerSlot("next_birthday", "Tanggal ulang tahun berikutnya", "date_calculation", ("profile.birth_date", "profile.birthday")))

    # 3. Hybrid Personal + External Research slots
    has_ext_research = bool(_SLOT_EXTERNAL_RESEARCH_RE.search(text))
    has_personal_mem_ref = bool(_SLOT_PERSONAL_MEMORY_REF_RE.search(text) or _SLOT_PROJECT_RE.search(text))
    has_synthesis_rel = bool(_SLOT_SYNTHESIS_REL_RE.search(text))

    if has_personal_mem_ref and (has_ext_research or has_synthesis_rel):
        _add(
            AnswerSlot(
                "personal_topic_context",
                "Konteks topik/proyek personal dari memori",
                "personal_memory",
                (
                    "project.*",
                    "experience.internship.program",
                    "experience.internship.responsibilities",
                    "education.major",
                    "education.institution",
                ),
            )
        )
    elif _SLOT_PROJECT_RE.search(text):
        _add(
            AnswerSlot(
                "owner_project",
                "Proyek yang sedang dikerjakan",
                "personal_memory",
                ("project.*", "experience.internship.program", "experience.internship.responsibilities"),
            )
        )

    if has_ext_research:
        _add(
            AnswerSlot(
                "external_research",
                "Hasil riset / perkembangan terbaru dari sumber eksternal",
                "external_research",
                (),
                subject="GENERAL",
            )
        )
    if has_synthesis_rel and (has_ext_research or has_personal_mem_ref):
        _add(
            AnswerSlot(
                "synthesis_relationship",
                "Penjelasan hubungan/relevansi antara konteks personal dan temuan terbaru",
                "hybrid_synthesis",
                (),
                subject="HYBRID",
            )
        )

    # 4. Coding / Technical Analysis / Multi-Part Deliverable slots
    has_code_signal = bool(_CODE_SIGNAL_RE.search(text))
    if _SLOT_FIND_BUG_RE.search(text):
        _add(AnswerSlot("bug_identification", "Identifikasi bug pada kode", "coding", (), subject="GENERAL"))
    if _SLOT_ROOT_CAUSE_RE.search(text):
        _add(
            AnswerSlot(
                "root_cause",
                "Penjelasan penyebab masalah",
                "coding" if has_code_signal else "analysis",
                (),
                subject="GENERAL",
            )
        )
    if _SLOT_SOLUTION_RE.search(text):
        _add(AnswerSlot("solution", "Solusi yang direkomendasikan", "analysis", (), subject="GENERAL"))
    if _SLOT_FIXED_CODE_RE.search(text):
        _add(AnswerSlot("fixed_code", "Perbaikan kode", "coding", (), subject="GENERAL"))
    if _SLOT_IMPL_EXAMPLE_RE.search(text):
        _add(AnswerSlot("implementation_example", "Contoh implementasi", "coding" if has_code_signal else "analysis", (), subject="GENERAL"))
    if _SLOT_TEST_EXAMPLE_RE.search(text):
        _add(AnswerSlot("test_example", "Contoh pengujian / test case", "coding", (), subject="GENERAL"))

    if _COMPARISON_RE.search(text) and not any(s.domain in ("coding", "analysis") for s in slots):
        _add(AnswerSlot("comparison", "Perbandingan menyeluruh", "analysis", (), subject="GENERAL"))
    if _PLANNING_RE.search(text):
        _add(AnswerSlot("action_plan", "Rencana langkah terstruktur", "analysis", (), subject="GENERAL"))

    needs_personal = (
        mentions_person
        or any(s.domain == "personal_memory" for s in slots)
        or any(s.domain == "date_calculation" and inline_dob_iso is None for s in slots)
    )
    needs_date_calc = any(s.domain == "date_calculation" for s in slots)
    needs_coding = has_code_signal or any(s.domain == "coding" for s in slots)
    is_hybrid = bool(has_ext_research and has_personal_mem_ref)

    # 5. Select 3-tier response depth policy (QUICK | DELIBERATE | DEEP)
    planning_steps: list[str] = []
    if is_hybrid:
        depth = ResponseDepthTier.DEEP
        reason = "hybrid_personal_and_external_research"
        planning_steps = [
            "Ambil topik/proyek personal terverifikasi dari memori lokal.",
            "Lakukan pencarian eksternal (Exa) yang tersanitasi di bawah ToolPolicy.",
            "Pisahkan sumber personal vs eksternal dan sintesiskan hubungannya.",
        ]
    elif (
        (_PLANNING_RE.search(text) or _DETAILED_ANALYSIS_RE.search(text))
        and (len(slots) >= 2 or len(text.split()) >= 16)
    ) or (len(slots) >= 4 and needs_coding):
        depth = ResponseDepthTier.DEEP
        reason = "complex_coding_or_analysis_multi_slot"
        planning_steps = [f"Tuntaskan slot: {s.label_id}" for s in slots[:5]]
    elif (
        len(slots) >= 2
        or needs_date_calc
        or needs_coding
        or has_ext_research
        or bool(_COMPARISON_RE.search(text))
        or (bool(_PLANNING_RE.search(text)) and len(text.split()) >= 10)
    ):
        depth = ResponseDepthTier.DELIBERATE
        reason = (
            "multi_intent_slots"
            if len(slots) >= 2
            else ("date_calculation" if needs_date_calc else ("coding_or_analysis" if needs_coding else "external_or_comparison"))
        )
        planning_steps = [f"Pastikan terjawab: {s.label_id}" for s in slots[:5]]
    elif len(slots) == 1 and slots[0].domain in ("personal_memory", "person_memory") and not mentions_person:
        # Single straightforward owner factual lookup ("Siapa nama lengkapku?") -> QUICK!
        depth = ResponseDepthTier.QUICK
        reason = "single_direct_owner_fact"
    elif mentions_person and "?" in text and len(text.split()) >= 8:
        depth = ResponseDepthTier.DELIBERATE
        reason = "person_context_query"
    else:
        depth = ResponseDepthTier.QUICK
        reason = "simple_conversational_or_single_query"

    return IntentDecomposition(
        user_message=text,
        depth_tier=depth,
        required_slots=tuple(slots),
        needs_personal_retrieval=needs_personal,
        needs_date_calculation=needs_date_calc,
        needs_external_research=has_ext_research,
        needs_coding_analysis=needs_coding,
        is_hybrid_personal_external=is_hybrid,
        is_brief_social_or_ack=False,
        inline_birth_date_iso=inline_dob_iso,
        planning_steps=tuple(planning_steps[:MAX_PLANNING_ITERATIONS * 3]),
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Grounding Slots With Verified Facts & Deterministic Date Calculations
# ---------------------------------------------------------------------------

def enrich_slots_with_verified_grounding(
    decomposition: IntentDecomposition,
    *,
    memory_manager: Optional[Any] = None,
    reference_date: Optional[date] = None,
    allow_system_clock: bool = True,
) -> tuple[tuple[AnswerSlot, ...], Optional[BirthDateSchedule], str]:
    """Attach verified SQLite personal facts and deterministic date calculations to required slots.

    Strictly READ-ONLY: never writes, modifies, or creates any memory item.
    Returns ``(enriched_slots, birth_schedule, deterministic_grounding_block)``.
    """
    if not decomposition.required_slots:
        return (), None, ""

    active_facts: dict[str, str] = {}
    if memory_manager is not None and (
        decomposition.needs_personal_retrieval or decomposition.needs_date_calculation
    ):
        try:
            items = memory_manager.list_memories(status="active", limit=120)
            for it in items:
                k = str(getattr(it, "memory_key", "") or "").strip()
                v = str(getattr(it, "memory_value", "") or "").strip()
                if k and v and k not in active_facts:
                    active_facts[k] = v
            # Fallback to active profile preferred/full name if memory_items lacked it
            ap = getattr(memory_manager, "active_profile", None)
            if ap is not None:
                if "profile.full_name" not in active_facts and getattr(ap, "full_name", None):
                    fn = str(ap.full_name).strip()
                    if len(fn.split()) >= 2:
                        active_facts["profile.full_name"] = fn
                if "profile.preferred_name" not in active_facts and getattr(ap, "preferred_name", None):
                    pn = str(ap.preferred_name).strip()
                    if pn:
                        active_facts["profile.preferred_name"] = pn
        except Exception:
            pass

    # Compute deterministic birth schedule (prefer inline DOB when explicitly provided in current prompt,
    # otherwise fall back to verified SQLite profile.birth_date / profile.birthday)
    birth_schedule: Optional[BirthDateSchedule] = None
    if decomposition.needs_date_calculation:
        dob_source = (
            decomposition.inline_birth_date_iso
            or active_facts.get("profile.birth_date")
            or active_facts.get("profile.birthday")
        )
        if dob_source:
            birth_schedule = calculate_birth_date_schedule(
                dob_source,
                on_date=reference_date,
                allow_system_clock=allow_system_clock,
            )

    enriched: list[AnswerSlot] = []
    grounding_lines: list[str] = []

    for slot in decomposition.required_slots:
        det_val: Optional[str] = slot.deterministic_value
        markers: list[str] = list(slot.expected_markers)

        if slot.domain == "personal_memory":
            matched_vals: list[str] = []
            for req_k in slot.required_memory_keys:
                if req_k.endswith(".*"):
                    prefix = req_k[:-1]
                    for ak, av in active_facts.items():
                        if ak.startswith(prefix) and av not in matched_vals:
                            matched_vals.append(av)
                else:
                    val = active_facts.get(req_k)
                    if val and val not in matched_vals:
                        matched_vals.append(val)
                        # For full_name, avoid grabbing short nickname if full_name already matched
                        if slot.slot_id == "owner_full_name" and req_k == "profile.full_name":
                            break
                        if slot.slot_id in ("owner_university", "owner_major", "owner_semester", "owner_work", "owner_location"):
                            break
            if matched_vals:
                det_val = "; ".join(matched_vals[:3])
                for mv in matched_vals[:2]:
                    markers.append(mv)
                    # Add salient core token for multi-word institution names (e.g. "UDINUS" from "UDINUS Semarang")
                    first_tok = mv.split()[0] if mv.split() else ""
                    if slot.slot_id == "owner_university" and len(first_tok) >= 3:
                        markers.append(first_tok)
                    if slot.slot_id == "owner_semester":
                        m_num = re.search(r"\b(\d+)\b", mv)
                        if m_num:
                            markers.append(f"semester {m_num.group(1)}")
                grounding_lines.append(f"- {slot.label_id}: {det_val}")

        elif slot.domain == "date_calculation":
            if birth_schedule is not None:
                if slot.slot_id == "birth_date":
                    det_val = birth_schedule.birth_date_display_id
                    markers.append(birth_schedule.birth_date_display_id)
                    grounding_lines.append(
                        f"- Tanggal lahir terverifikasi: {birth_schedule.birth_date_display_id} ({birth_schedule.birth_date_iso})"
                    )
                elif slot.slot_id == "current_age":
                    if birth_schedule.date_unavailable_reason:
                        det_val = birth_schedule.date_unavailable_reason
                        markers.extend(["tanggal", "tidak tersedia"])
                        grounding_lines.append(f"- Umur saat ini: {birth_schedule.date_unavailable_reason}")
                    elif birth_schedule.age_years is not None:
                        det_val = f"{birth_schedule.age_years} tahun"
                        markers.append(str(birth_schedule.age_years))
                        grounding_lines.append(
                            f"- Umur saat ini (dihitung deterministik per {birth_schedule.current_date_display_id}): "
                            f"{birth_schedule.age_years} tahun"
                        )
                    else:
                        det_val = "Tahun lahir belum diketahui sehingga umur pasti belum dapat dihitung."
                        markers.append("tahun lahir")
                        grounding_lines.append(f"- Umur saat ini: {det_val}")
                elif slot.slot_id == "next_birthday":
                    if birth_schedule.date_unavailable_reason:
                        det_val = birth_schedule.date_unavailable_reason
                        markers.extend(["tanggal", "tidak tersedia"])
                        grounding_lines.append(f"- Ulang tahun berikutnya: {birth_schedule.date_unavailable_reason}")
                    elif birth_schedule.next_birthday_display_id:
                        age_next_note = (
                            f" (akan berusia {birth_schedule.age_at_next_birthday} tahun)"
                            if birth_schedule.age_at_next_birthday is not None
                            else ""
                        )
                        passed_note = (
                            "ulang tahun tahun ini sudah lewat"
                            if birth_schedule.birthday_has_passed_this_year
                            else (
                                "hari ini adalah hari ulang tahunnya"
                                if birth_schedule.is_birthday_today
                                else "ulang tahun tahun ini belum lewat"
                            )
                        )
                        det_val = f"{birth_schedule.next_birthday_display_id}{age_next_note}"
                        markers.append(birth_schedule.next_birthday_display_id)
                        grounding_lines.append(
                            f"- Ulang tahun berikutnya (dihitung deterministik per {birth_schedule.current_date_display_id}; "
                            f"{passed_note}): {birth_schedule.next_birthday_display_id}{age_next_note}"
                        )
            else:
                # No DOB available in DB or message — communicate honestly
                if slot.slot_id == "birth_date":
                    grounding_lines.append("- Tanggal lahir: belum tersimpan di memori lokal.")
                elif slot.slot_id == "current_age":
                    grounding_lines.append("- Umur saat ini: tidak bisa dihitung karena tanggal lahir lengkap belum tersedia.")
                elif slot.slot_id == "next_birthday":
                    grounding_lines.append("- Ulang tahun berikutnya: tidak bisa dihitung karena tanggal lahir belum tersedia.")

        enriched.append(
            AnswerSlot(
                slot_id=slot.slot_id,
                label_id=slot.label_id,
                domain=slot.domain,
                required_memory_keys=slot.required_memory_keys,
                subject=slot.subject,
                deterministic_value=det_val,
                expected_markers=tuple(dict.fromkeys(m for m in markers if m)),
                required=slot.required,
            )
        )

    block_parts: list[str] = []
    if grounding_lines:
        block_parts.append(
            "DATA TERVERIFIKASI & KALKULASI DETERMINISTIK MILIK PENGGUNA "
            "(WAJIB DIPAKAI PERSIS, JANGAN UBAH ANGKA/TANGGAL, dan gunakan sudut pandang 'kamu'/'-mu' "
            "untuk fakta pengguna, BUKAN 'aku'/'-ku'):\n"
            + "\n".join(dict.fromkeys(grounding_lines))
        )
    if len(enriched) >= 2 or decomposition.depth_tier in (ResponseDepthTier.DELIBERATE, ResponseDepthTier.DEEP):
        slot_checklist = "\n".join(f"  {idx}. {s.label_id}" for idx, s in enumerate(enriched, start=1))
        if slot_checklist:
            block_parts.append(
                f"DAFTAR KOMPONEN JAWABAN WAJIB (Mode: {decomposition.depth_tier.value}; "
                "SEMUA poin di bawah HARUS terjawab tuntas dalam satu respons koheren, "
                "JANGAN menjawab dengan pertanyaan balik saja):\n"
                + slot_checklist
            )
        if decomposition.is_hybrid_personal_external:
            block_parts.append(
                "ATURAN SINTESIS HYBRID (PERSONAL + EKSTERNAL): Pisahkan dengan jelas mana fakta "
                "dari memori personal pengguna dan mana informasi terbaru dari hasil pencarian web (Exa), "
                "lalu jelaskan hubungannya secara konkret."
            )

    return tuple(enriched), birth_schedule, "\n".join(block_parts)


# ---------------------------------------------------------------------------
# Bounded Answer Completeness Validator (Section 6)
# ---------------------------------------------------------------------------

_CODE_BLOCK_RE = re.compile(r"```[\s\S]+?```|\bdef\s+\w+\s*\(|\breturn\b", re.IGNORECASE)
_TEST_EVIDENCE_RE = re.compile(
    r"(?:\bassert\b|\bdef\s+test_|\bpytest\b|\bunittest\b|test\s*case|pengujian|contoh\s+test|print\s*\()",
    re.IGNORECASE,
)
_BUG_EVIDENCE_RE = re.compile(
    r"\b(?:bug|kesalahan|salah|masalah|keliru|zerodivisionerror|pembagi(?:an)?|len\(|nol|negatif|kosong|crash)\b",
    re.IGNORECASE,
)
_CAUSE_EVIDENCE_RE = re.compile(
    r"\b(?:penyebab|disebabkan|karena|akibat|alasan|terjadi\s+saat|leksikal|eksak|token|kata\s+kunci|pembagi)\b",
    re.IGNORECASE,
)
_SOLUTION_EVIDENCE_RE = re.compile(
    r"\b(?:solusi|cara\s+mengatasi|perbaikan|rekomendasi|gunakan|menggunakan|tambahkan|hybrid|embedding|vektor|semantik|sinonim)\b",
    re.IGNORECASE,
)
_IMPL_EVIDENCE_RE = re.compile(
    r"(?:```|\b1\.\s+|\b2\.\s+|->|→|\blangkah|\balur|\bimplementasi|\bcontoh|\bdef\s+)",
    re.IGNORECASE,
)
_RELATION_SYNTHESIS_RE = re.compile(
    r"\b(?:hubungannya|keterkaitan|relevan(?:si)?|berkaitan|terkait\s+dengan|bermanfaat\s+untuk|bisa\s+diterapkan|membantu\s+proyek|untuk\s+proyek|selaras)\b",
    re.IGNORECASE,
)
_QUESTION_DEFLECTION_RE = re.compile(
    r"\b(?:yang\s+mana\s+(?:dulu|yang\s+kamu\s+maksud)|mau\s+aku\s+(?:jawab|bahas)\s+yang\s+mana|bisa\s+perjelas\s+dulu)\b",
    re.IGNORECASE,
)


def _text_matches_any_marker(text_low: str, markers: Sequence[str]) -> bool:
    for m in markers:
        m_low = (m or "").strip().lower()
        if not m_low:
            continue
        if m_low in text_low:
            return True
        # Also allow Indonesian month / numeric normalized check
        tokens = [t for t in re.findall(r"[a-z0-9]+", m_low) if len(t) >= 2]
        if len(tokens) >= 2 and all(t in text_low for t in tokens):
            return True
    return False


# ---------------------------------------------------------------------------
# Speaker- & Subject-Aware Perspective Consistency Validation (ACI-POLISH-1)
# ---------------------------------------------------------------------------

_FENCED_CODE_STRIP_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_STRIP_RE = re.compile(r"`[^`\n]+`")
_REPORTED_QUOTE_STRIP_RE = re.compile(
    r"(?:(?:bilang|katamu|mengatakan|menulis|menyebut|sebut|pesan|kalimat|kutipan|frasa|contoh|misalnya|seperti)\s*:?\s*)"
    r'(?:"[^"\n]{1,220}"|“[^”\n]{1,220}”|\'[^\'\n]{1,180}\')',
    re.IGNORECASE,
)

# Clauses where CASSANDRA mistakenly uses 1st-person ("aku"/"-ku"/"saya") for biographical / user facts
_FP_USER_NAME_FIELD_RE = re.compile(
    r"\bnama\s+(?:lengkap|panjang|resmi|panggilan)(?:ku|\s+(?:saya|aku|gue))\b"
    r"(?:\s+(?:adalah|itu|yaitu))?\s*(?P<after>[A-Za-zÀ-ÖØ-öø-ÿ]+)?",
    re.IGNORECASE,
)
_FP_NAME_ASSIGN_RE = re.compile(
    r"\bnama(?:ku|\s+(?:saya|aku|gue))\s+(?:adalah\s+|itu\s+|yaitu\s+)?"
    r"(?P<val>[A-Za-zÀ-ÖØ-öø-ÿ]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ]+){0,3})",
    re.IGNORECASE,
)
_FP_IDENTITY_CLAIM_RE = re.compile(
    r"\b(?:aku|saya|gue)\s+(?:adalah|ialah)\s+"
    r"(?P<val>[A-Za-zÀ-ÖØ-öø-ÿ]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ]+){0,3})",
    re.IGNORECASE,
)
_FP_AGE_POSSESSIVE_RE = re.compile(
    r"\b(?:umur|usia)(?:ku|\s+(?:saya|aku|gue))\b",
    re.IGNORECASE,
)
_FP_AGE_STATEMENT_RE = re.compile(
    r"\b(?:aku|saya|gue)\s+(?:(?:sekarang|saat\s+ini|kini|masih|sudah|udah|akan|baru)\s+){0,2}"
    r"(?:berusia|berumur|umur|usia)\s+\d+",
    re.IGNORECASE,
)
_FP_BIRTH_POSSESSIVE_RE = re.compile(
    r"\b(?:(?:tanggal|tgl\.?)\s+lahir|(?:ulang\s*tahun|ultah))(?:ku|\s+(?:saya|aku|gue))\b",
    re.IGNORECASE,
)
_FP_BIRTH_STATEMENT_RE = re.compile(
    r"\b(?:aku|saya|gue)\s+(?:lahir|dilahirkan)\s+(?:di\s+|pada\s+|tanggal\s+|tgl\.?\s*)?"
    r"(?:\d{1,2}\b|januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember|tahun\s+\d{4})",
    re.IGNORECASE,
)
_FP_PERSONAL_ATTR_POSSESSIVE_RE = re.compile(
    r"\b(?:kampus|universitas|univ|jurusan|prodi|program\s+studi|semester|magang|pekerjaan|profesi|hobi|domisili|pacar|pasangan)"
    r"(?:ku|\s+(?:saya|aku|gue))\b",
    re.IGNORECASE,
)
_FP_PERSONAL_ATTR_STATEMENT_RE = re.compile(
    r"\b(?:aku|saya|gue)\s+(?:(?:sekarang|saat\s+ini|sedang|lagi|masih|juga)\s+){0,2}"
    r"(?:kuliah\s+di|berkuliah\s+di|ambil\s+(?:jurusan|prodi)|mengambil\s+(?:jurusan|prodi)"
    r"|berada\s+di\s+semester\s+\d+|semester\s+\d+|ikut\s+(?:program\s+)?magang|magang\s+di"
    r"|tinggal\s+di|berdomisili\s+di)\b",
    re.IGNORECASE,
)
_FP_ENGLISH_BIO_RE = re.compile(
    r"\b(?:my\s+(?:full\s+name|date\s+of\s+birth|birth\s*date|next\s+birthday|birthday|age|major|university)"
    r"|i\s+am\s+\d{1,2}\s+years?\s+old|i\s+was\s+born\s+on)\b",
    re.IGNORECASE,
)

# Second-person ("kamu"/"-mu") grammatical subject claiming biographical/education/work facts
_SP_FACT_SUBJECT_RE = re.compile(
    r"\b(?:(?:kamu|anda|lo|lu)\s+(?:(?:sekarang|saat\s+ini|sedang|lagi|masih|akan)\s+){0,2}"
    r"(?:kuliah\s+di|berkuliah\s+di|ambil\s+(?:jurusan|prodi)|mengambil\s+(?:jurusan|prodi)"
    r"|berada\s+di\s+semester\s+\d+|semester\s+\d+|ikut\s+(?:program\s+)?magang|magang\s+di"
    r"|tinggal\s+di|berdomisili\s+di|lahir\s+(?:di|pada|tanggal|tgl\.?)|berusia|berumur)"
    r"|(?:kampus|universitas|univ|jurusan|prodi|program\s+studi|semester|magang|pekerjaan|profesi|hobi|domisili"
    r"|(?:tanggal|tgl\.?)\s+lahir|(?:ulang\s*tahun|ultah)|umur|usia)(?:mu|\s+(?:kamu|anda)))\b",
    re.IGNORECASE,
)
_SP_NAME_SUBJECT_RE = re.compile(
    r"\bnama(?:\s+(?:lengkap|panjang|resmi|panggilan))?(?:mu|\s+(?:kamu|anda))\b",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+|\n+|\s*;\s*|\s*,\s*(?=(?:sedangkan|sementara|tapi|tetapi|namun|kalau|dan\s+(?:kamu|aku|dia))\b)",
    re.IGNORECASE,
)
_OWNER_RELATIONSHIP_BRIDGE_RE = re.compile(
    r"\b(?:pasangan|pacar|teman|temen|sahabat|kakak|adik|ibu|ayah|orang\s+tua|ortu|rekan|keluarga|saudara)(?:mu|\s+kamu)\b",
    re.IGNORECASE,
)
_CONTRAST_TO_OWNER_RE = re.compile(
    r"\b(?:sedangkan\s+(?:kamu|anda)|sementara\s+(?:kamu|anda)|berbeda\s+dengan\s+(?:kamu|anda)|bukan\s+(?:kamu|anda))\b",
    re.IGNORECASE,
)


def _strip_non_prose_for_perspective(text: str) -> str:
    """Remove code blocks, inline code, and explicitly reported user quotes before checking perspective."""
    cleaned = _FENCED_CODE_STRIP_RE.sub(" ", text or "")
    cleaned = _INLINE_CODE_STRIP_RE.sub(" ", cleaned)
    cleaned = _REPORTED_QUOTE_STRIP_RE.sub(" ", cleaned)
    return cleaned


def _contains_fact_token(clause_low: str, fact_val: str) -> bool:
    """Return True if a salient fact value appears in the clause."""
    fv = (fact_val or "").strip().lower()
    if len(fv) < 4:
        return False
    if re.search(rf"(?<!\w){re.escape(fv)}(?!\w)", clause_low):
        return True
    # Check meaningful multi-word values or acronyms (e.g. "UDINUS" from "UDINUS Semarang")
    parts = [p for p in re.findall(r"[a-z0-9]+", fv) if len(p) >= 4]
    if len(parts) == 1:
        return bool(re.search(rf"(?<!\w){re.escape(parts[0])}(?!\w)", clause_low))
    if len(parts) >= 2 and all(re.search(rf"(?<!\w){re.escape(p)}(?!\w)", clause_low) for p in parts[:2]):
        return True
    return False


def _normalize_exclusive_values(
    primary: Sequence[str],
    other: Sequence[str],
) -> tuple[str, ...]:
    """Return salient fact values in ``primary`` that do not overlap with ``other``."""
    other_low = " | ".join((v or "").strip().lower() for v in other if v)
    out: list[str] = []
    seen: set[str] = set()
    for raw_v in primary:
        v = (raw_v or "").strip()
        vl = v.lower()
        if len(vl) < 4 or vl in seen:
            continue
        if vl in other_low:
            continue
        # Skip overly generic words
        if vl in ("indonesia", "semarang", "jakarta", "bandung", "mahasiswa", "partner", "pacar", "teman"):
            continue
        seen.add(vl)
        out.append(v)
    return tuple(out)


def build_perspective_guidance(ctx: Optional[PerspectiveContext]) -> str:
    """Build a concise 1-2 line perspective anchor grounded in actual speaker & subject roles."""
    if ctx is None:
        return ""
    asst = (ctx.assistant_name or "CASSANDRA").strip() or "CASSANDRA"
    role = (ctx.speaker_role or "owner").strip().lower()
    owner_lbl = (ctx.owner_name or "pemilik perangkat").strip()
    speaker_lbl = (ctx.speaker_name or owner_lbl).strip()
    tp_names = [n.strip() for n in ctx.third_party_names if (n or "").strip()]

    if role == "owner":
        line = (
            f"PERSPEKTIF KATA GANTI: Kamu adalah {asst} ('aku'/'saya' HANYA untuk dirimu sendiri sebagai AI, "
            f"mis. 'Aku ingat...' atau 'Namaku {asst}'). Lawan bicaramu adalah {owner_lbl} — gunakan 'kamu'/'-mu' "
            f"untuk semua fakta milik {owner_lbl} (mis. 'Nama lengkapmu...', 'Kamu berusia...', 'Kamu kuliah di...'; "
            f"DILARANG menulis 'Nama lengkapku...', 'Aku berusia...', atau 'Aku kuliah di...')."
        )
        if tp_names:
            tp_lbl = "/".join(dict.fromkeys(tp_names[:3]))
            line += (
                f" Pihak ketiga ({tp_lbl}) disebut dengan namanya atau 'dia' (BUKAN 'kamu'/'aku'), "
                f"dan jangan campurkan fakta {owner_lbl} ke {tp_lbl}."
            )
        return line

    if role in ("known_person", "person"):
        line = (
            f"PERSPEKTIF KATA GANTI: Kamu adalah {asst} ('aku' HANYA untuk dirimu sendiri). "
            f"Lawan bicaramu saat ini adalah {speaker_lbl}, BUKAN pemilik perangkat ({owner_lbl}). "
            f"Gunakan 'kamu'/'-mu' HANYA untuk fakta milik {speaker_lbl}, JANGAN gunakan 'aku'/'-ku' untuk datanya, "
            f"dan JANGAN mengatribusikan fakta {owner_lbl} sebagai milik {speaker_lbl}."
        )
        return line

    return (
        f"PERSPEKTIF KATA GANTI: Kamu adalah {asst} ('aku' HANYA untuk dirimu sendiri). "
        f"Lawan bicaramu adalah tamu/pengguna yang belum dikenal — jangan gunakan 'aku'/'-ku' untuk fakta pribadi "
        f"pengguna dan JANGAN mengungkapkan atau mengatribusikan data pribadi pemilik perangkat ({owner_lbl}) ke tamu."
    )


def check_perspective_consistency(
    draft_text: str,
    ctx: Optional[PerspectiveContext],
) -> PerspectiveCheckResult:
    """Validate speaker/subject pronoun perspective without blind global pronoun rewriting.

    Preserves valid assistant first-person phrasing ("Aku CASSANDRA", "Namaku CASSANDRA",
    "Aku ingat kamu lahir...", "Aku bisa bantu...", "Menurutku...").
    Flags concrete perspective inversions for owner, known-person, guest, and third-party contexts.
    """
    if ctx is None:
        return PerspectiveCheckResult(passed=True)
    raw = (draft_text or "").strip()
    if not raw:
        return PerspectiveCheckResult(passed=True)

    prose = _strip_non_prose_for_perspective(raw)
    if not prose.strip():
        return PerspectiveCheckResult(passed=True)

    assistant_names_low = {
        (ctx.assistant_name or "cassandra").strip().lower(),
        "cassandra",
        "cas",
    }
    person_names_raw = [
        ctx.owner_name,
        ctx.owner_full_name,
        ctx.speaker_name,
        *ctx.speaker_aliases,
        *ctx.third_party_names,
    ]
    person_names_low = tuple(
        dict.fromkeys(
            n.strip().lower()
            for n in person_names_raw
            if (n or "").strip() and len(n.strip()) >= 2 and n.strip().lower() not in assistant_names_low
        )
    )
    speaker_names_low = tuple(
        dict.fromkeys(
            n.strip().lower()
            for n in (
                ctx.speaker_name,
                *ctx.speaker_aliases,
                *(
                    (ctx.owner_name, ctx.owner_full_name)
                    if (ctx.speaker_role or "owner").lower() == "owner"
                    else ()
                ),
            )
            if (n or "").strip()
        )
    )
    tp_names_low = tuple(
        dict.fromkeys(
            n.strip().lower()
            for n in ctx.third_party_names
            if (n or "").strip() and n.strip().lower() not in speaker_names_low
        )
    )

    exclusive_tp_vals = _normalize_exclusive_values(ctx.third_party_fact_values, ctx.owner_fact_values)
    owner_all_vals = tuple(
        v
        for v in (
            *ctx.owner_fact_values,
            *(
                (ctx.owner_full_name,)
                if ctx.owner_full_name and len(ctx.owner_full_name.split()) >= 2
                else ()
            ),
        )
        if v
    )
    exclusive_owner_vals = _normalize_exclusive_values(owner_all_vals, ctx.third_party_fact_values)

    role = (ctx.speaker_role or "owner").strip().lower()
    subj_scope = (ctx.subject_scope or "").strip().upper()
    violations: list[PerspectiveViolation] = []
    seen_codes: set[tuple[str, str]] = set()

    def _add_v(code: str, detail: str, excerpt: str) -> None:
        key = (code, detail)
        if key not in seen_codes:
            seen_codes.add(key)
            violations.append(PerspectiveViolation(code=code, detail=detail, excerpt=excerpt[:120]))

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(prose) if c.strip()]
    for clause in clauses:
        cl_low = clause.lower()

        # 1. Assistant claiming user/owner/person identity or biographical facts with 1st-person ("aku"/"-ku"/"saya")
        m_fn = _FP_USER_NAME_FIELD_RE.search(clause)
        if m_fn is not None:
            after = (m_fn.group("after") or "").strip().lower()
            if after not in assistant_names_low:
                _add_v(
                    "assistant_claimed_user_name_field",
                    "Asisten memakai 'nama lengkapku/panggilanku' alih-alih 'nama lengkapmu/panggilanmu'.",
                    clause,
                )

        for m_na in _FP_NAME_ASSIGN_RE.finditer(clause):
            val_low = (m_na.group("val") or "").strip().lower()
            first_tok = val_low.split()[0] if val_low.split() else ""
            if first_tok in assistant_names_low:
                continue
            if any(
                val_low == pn or val_low.startswith(f"{pn} ") or pn.startswith(f"{val_low} ")
                for pn in person_names_low
                if len(pn) >= 3
            ):
                _add_v(
                    "assistant_claimed_person_name",
                    f"Asisten menyebut '{m_na.group(0).strip()}' (mengklaim nama manusia sebagai nama asisten).",
                    clause,
                )

        for m_id in _FP_IDENTITY_CLAIM_RE.finditer(clause):
            val_low = (m_id.group("val") or "").strip().lower()
            first_tok = val_low.split()[0] if val_low.split() else ""
            if first_tok in (*assistant_names_low, "asisten", "pendamping", "ai", "model", "program"):
                continue
            if any(
                val_low == pn or val_low.startswith(f"{pn} ")
                for pn in person_names_low
                if len(pn) >= 3
            ):
                _add_v(
                    "assistant_claimed_person_identity",
                    f"Asisten mengklaim identitas manusia ('{m_id.group(0).strip()}').",
                    clause,
                )

        if _FP_AGE_POSSESSIVE_RE.search(clause) or _FP_AGE_STATEMENT_RE.search(clause):
            _add_v(
                "assistant_claimed_user_age",
                "Asisten memakai sudut pandang orang pertama ('aku berusia / umurku') untuk umur manusia.",
                clause,
            )

        if _FP_BIRTH_POSSESSIVE_RE.search(clause) or _FP_BIRTH_STATEMENT_RE.search(clause):
            _add_v(
                "assistant_claimed_user_birth_date",
                "Asisten memakai sudut pandang orang pertama ('aku lahir / tanggal lahirku / ulang tahunku') untuk tanggal lahir manusia.",
                clause,
            )

        if _FP_PERSONAL_ATTR_POSSESSIVE_RE.search(clause) or _FP_PERSONAL_ATTR_STATEMENT_RE.search(clause):
            _add_v(
                "assistant_claimed_personal_attribute",
                "Asisten memakai sudut pandang orang pertama ('aku kuliah/magang/kampusku/pacarku') untuk fakta pribadi manusia.",
                clause,
            )

        if _FP_ENGLISH_BIO_RE.search(clause):
            _add_v(
                "assistant_claimed_english_bio_fact",
                "Asisten memakai sudut pandang orang pertama bahasa Inggris ('my full name / I am X years old') untuk fakta pengguna.",
                clause,
            )

        # 2. Third-party subject attribution checks when owner is talking about a third party
        if role == "owner" and tp_names_low:
            has_sp_fact = bool(_SP_FACT_SUBJECT_RE.search(clause))
            has_sp_name = bool(_SP_NAME_SUBJECT_RE.search(clause))
            has_rel_bridge = bool(_OWNER_RELATIONSHIP_BRIDGE_RE.search(clause))
            mentions_tp_or_dia = bool(
                re.search(r"\bdia\b", cl_low)
                or any(re.search(rf"(?<!\w){re.escape(tn)}(?!\w)", cl_low) for tn in tp_names_low if len(tn) >= 2)
            )

            if has_sp_fact and not has_rel_bridge and not mentions_tp_or_dia:
                for tp_val in exclusive_tp_vals:
                    if _contains_fact_token(cl_low, tp_val):
                        _add_v(
                            "third_party_fact_attributed_to_speaker",
                            f"Fakta pihak ketiga ('{tp_val}') diatribusikan ke 'kamu'/'-mu' alih-alih nama pihak ketiga/'dia'.",
                            clause,
                        )
                        break

            if has_sp_name and not has_rel_bridge:
                for tn in tp_names_low:
                    if len(tn) >= 3 and re.search(rf"(?<!\w){re.escape(tn)}(?!\w)", cl_low):
                        _add_v(
                            "third_party_name_attributed_to_speaker",
                            f"Nama pihak ketiga ('{tn}') disebut sebagai 'namamu'/'nama lengkapmu'.",
                            clause,
                        )
                        break

            # Strict third-party isolation: do not attribute owner's exclusive facts to third-party person
            if (
                subj_scope == "THIRD_PARTY_PERSON"
                and mentions_tp_or_dia
                and not has_sp_fact
                and not _CONTRAST_TO_OWNER_RE.search(clause)
            ):
                owner_name_low = (ctx.owner_name or "").strip().lower()
                clause_names_owner = bool(
                    owner_name_low
                    and len(owner_name_low) >= 3
                    and re.search(rf"(?<!\w){re.escape(owner_name_low)}(?!\w)", cl_low)
                )
                if not clause_names_owner:
                    for ow_val in exclusive_owner_vals:
                        if _contains_fact_token(cl_low, ow_val):
                            _add_v(
                                "owner_fact_leaked_to_third_party",
                                f"Fakta milik pemilik perangkat ('{ow_val}') keliru diatribusikan ke pihak ketiga.",
                                clause,
                            )
                            break

        # 3. Non-owner speaker (known_person / person / guest / unknown): never attribute owner facts to 'kamu'
        if role in ("known_person", "person", "guest", "unknown"):
            has_sp_any = bool(_SP_FACT_SUBJECT_RE.search(clause) or _SP_NAME_SUBJECT_RE.search(clause))
            if has_sp_any:
                for ow_val in exclusive_owner_vals:
                    if _contains_fact_token(cl_low, ow_val):
                        _add_v(
                            "owner_fact_attributed_to_non_owner_speaker",
                            f"Fakta milik pemilik perangkat ('{ow_val}') keliru diatribusikan ke lawan bicara ({role}).",
                            clause,
                        )
                        break
            if role in ("guest", "unknown"):
                for ow_val in exclusive_owner_vals:
                    if _contains_fact_token(cl_low, ow_val):
                        _add_v(
                            "guest_owner_fact_leak",
                            f"Data pribadi pemilik perangkat ('{ow_val}') bocor dalam respons untuk tamu ({role}).",
                            clause,
                        )
                        break

    if not violations:
        return PerspectiveCheckResult(passed=True)

    guidance = build_perspective_guidance(ctx)
    v_lines = "\n".join(f"- {v.detail}" for v in violations[:5])
    rev = (
        "REVISI TERKONTROL PERSPEKTIF (1x): Draf jawaban sebelumnya memiliki kesalahan sudut pandang kata ganti "
        "atau atribusi subjek:\n"
        f"{v_lines}\n"
        f"{guidance}\n"
        "Perbaiki menjadi SATU jawaban akhir yang natural, akurat, tetap mempertahankan referensi diri asisten "
        "yang wajar (seperti 'Aku CASSANDRA' atau 'Aku ingat...'), dan TANPA pertanyaan penutup yang tidak perlu."
    )
    return PerspectiveCheckResult(
        passed=False,
        violations=tuple(violations),
        revision_instruction=rev,
    )


def validate_answer_completeness(
    draft_text: str,
    *,
    decomposition: IntentDecomposition,
    enriched_slots: Sequence[AnswerSlot],
    used_external_web: bool = False,
    external_available: bool = True,
    has_external_citations: bool = False,
    perspective_context: Optional[PerspectiveContext] = None,
) -> CompletenessValidationResult:
    """Evaluate structured answer completeness & perspective consistency BEFORE final delivery."""
    raw = (draft_text or "").strip()
    low = raw.lower()
    issues: list[str] = []
    outcomes: list[SlotCheckOutcome] = []
    covered: list[str] = []
    missing: list[str] = []

    has_leak = bool(_HIDDEN_THOUGHT_LEAK_RE.search(raw))
    if has_leak:
        issues.append("Hidden reasoning/thought tags detected in visible answer.")

    if not raw:
        missing_all = tuple(s.slot_id for s in enriched_slots if s.required)
        return CompletenessValidationResult(
            passed=False,
            needs_revision=True,
            covered_slots=(),
            missing_slots=missing_all,
            slot_outcomes=tuple(
                SlotCheckOutcome(s.slot_id, s.label_id, False, "empty_response")
                for s in enriched_slots
                if s.required
            ),
            issues=("Empty visible response.",),
            answered_with_question_only=False,
            has_thought_leakage=has_leak,
            perspective_passed=True,
            perspective_violations=(),
            revision_instruction="Respons sebelumnya kosong. Jawab semua bagian permintaan pengguna secara langsung dan lengkap.",
        )

    # Check if the assistant accidentally answered with another question instead of delivering the result
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw) if s.strip()]
    answered_with_q_only = bool(
        enriched_slots
        and (
            (sentences and all(s.endswith("?") for s in sentences))
            or (_QUESTION_DEFLECTION_RE.search(raw) and len(raw.split()) < 35)
        )
    )
    if answered_with_q_only:
        issues.append("Assistant answered with a question/deflection instead of the requested information.")

    for slot in enriched_slots:
        if not slot.required:
            continue
        ok = False
        detail = ""

        if slot.domain == "personal_memory":
            if slot.expected_markers:
                ok = _text_matches_any_marker(low, slot.expected_markers)
                detail = "verified_fact_present" if ok else f"missing_expected_fact:{slot.deterministic_value}"
            else:
                # Fact not stored in DB -> honest "belum tahu / belum tersimpan" counts as covered
                ok = any(
                    cue in low
                    for cue in ("belum", "tidak tahu", "nggak tahu", "tidak tersimpan", "memori", "proyek")
                )
                detail = "honest_unknown_or_context" if ok else "missing_personal_context"

        elif slot.domain == "date_calculation":
            if slot.expected_markers:
                ok = _text_matches_any_marker(low, slot.expected_markers)
                detail = "exact_date_or_age_present" if ok else f"missing_computed_value:{slot.deterministic_value}"
            else:
                ok = any(cue in low for cue in ("belum", "tidak tersedia", "tahun lahir", "tanggal lahir"))
                detail = "honest_date_unavailable" if ok else "missing_date_slot"

        elif slot.slot_id == "bug_identification":
            ok = bool(_BUG_EVIDENCE_RE.search(raw))
            detail = "bug_identified" if ok else "missing_bug_identification"

        elif slot.slot_id == "root_cause":
            ok = bool(_CAUSE_EVIDENCE_RE.search(raw))
            detail = "root_cause_explained" if ok else "missing_root_cause"

        elif slot.slot_id == "solution":
            ok = bool(_SOLUTION_EVIDENCE_RE.search(raw))
            detail = "solution_provided" if ok else "missing_solution"

        elif slot.slot_id == "fixed_code":
            ok = bool(_CODE_BLOCK_RE.search(raw))
            detail = "fixed_code_present" if ok else "missing_fixed_code"

        elif slot.slot_id == "implementation_example":
            ok = bool(_IMPL_EVIDENCE_RE.search(raw))
            detail = "impl_example_present" if ok else "missing_implementation_example"

        elif slot.slot_id == "test_example":
            ok = bool(_TEST_EVIDENCE_RE.search(raw))
            detail = "test_example_present" if ok else "missing_test_example"

        elif slot.slot_id == "external_research":
            if used_external_web or has_external_citations:
                ok = len(raw.split()) >= 20 and not answered_with_q_only
                detail = "external_research_synthesized" if ok else "missing_external_findings"
            elif not external_available:
                ok = any(cue in low for cue in ("web", "internet", "exa", "nonaktif", "tidak aktif", "offline", "eksternal"))
                detail = "external_unavailable_communicated" if ok else "missing_external_status"
            else:
                ok = len(raw.split()) >= 20
                detail = "external_research_addressed" if ok else "missing_external_findings"

        elif slot.slot_id == "synthesis_relationship":
            ok = bool(_RELATION_SYNTHESIS_RE.search(raw)) or (len(raw.split()) >= 35 and not answered_with_q_only)
            detail = "relationship_synthesized" if ok else "missing_synthesis_relationship"

        else:
            ok = (not answered_with_q_only) and len(raw.split()) >= 8
            detail = "addressed" if ok else "insufficient_coverage"

        outcomes.append(SlotCheckOutcome(slot.slot_id, slot.label_id, ok, detail))
        if ok:
            covered.append(slot.slot_id)
        else:
            missing.append(slot.slot_id)
            issues.append(f"Slot belum terjawab lengkap: {slot.label_id} ({detail})")

    persp_res = check_perspective_consistency(raw, perspective_context)
    if not persp_res.passed:
        for vm in persp_res.violation_messages:
            issues.append(f"Perspektif tidak konsisten: {vm}")

    passed = (not missing) and (not answered_with_q_only) and (not has_leak) and persp_res.passed
    needs_revision = not passed

    rev_instruction = ""
    if needs_revision:
        missing_lines: list[str] = []
        slot_by_id = {s.slot_id: s for s in enriched_slots}
        for mid in missing:
            s = slot_by_id.get(mid)
            if s is None:
                continue
            if s.deterministic_value:
                missing_lines.append(f"- {s.label_id}: WAJIB cantumkan nilai terverifikasi -> {s.deterministic_value}")
            else:
                missing_lines.append(f"- {s.label_id}: WAJIB dijawab secara jelas dan konkret")
        if answered_with_q_only:
            missing_lines.append("- JANGAN membalas dengan pertanyaan balik saja; berikan jawaban langsungnya.")
        if has_leak:
            missing_lines.append("- JANGAN tampilkan tag penalaran internal atau proses berpikir.")
        if not persp_res.passed:
            for pv in persp_res.violations[:4]:
                missing_lines.append(f"- PERBAIKI PERSPEKTIF: {pv.detail}")
            pg = build_perspective_guidance(perspective_context)
            if pg:
                missing_lines.append(f"- {pg}")
        rev_instruction = (
            "REVISI TERKONTROL (1x): Draf jawaban sebelumnya perlu perbaikan sebelum dikirim ke pengguna.\n"
            "Perbaiki menjadi SATU jawaban akhir yang koheren, natural, langsung ke inti, tanpa pertanyaan penutup "
            "yang tidak perlu, dan WAJIB memenuhi:\n"
            + "\n".join(missing_lines)
        )

    return CompletenessValidationResult(
        passed=passed,
        needs_revision=needs_revision,
        covered_slots=tuple(covered),
        missing_slots=tuple(missing),
        slot_outcomes=tuple(outcomes),
        issues=tuple(issues),
        answered_with_question_only=answered_with_q_only,
        has_thought_leakage=has_leak,
        perspective_passed=persp_res.passed,
        perspective_violations=persp_res.violation_messages,
        revision_instruction=rev_instruction,
    )


def build_deterministic_slot_fallback(
    enriched_slots: Sequence[AnswerSlot],
) -> Optional[str]:
    """Compose a concise coherent fallback ONLY if even the controlled revision dropped deterministic facts."""
    parts: list[str] = []
    for s in enriched_slots:
        if not s.deterministic_value:
            continue
        if s.slot_id == "owner_full_name":
            parts.append(f"Nama lengkapmu adalah {s.deterministic_value}.")
        elif s.slot_id == "owner_preferred_name":
            parts.append(f"Namamu adalah {s.deterministic_value}.")
        elif s.slot_id == "owner_university":
            parts.append(f"Kamu kuliah di {s.deterministic_value}.")
        elif s.slot_id == "owner_major":
            parts.append(f"Jurusanmu adalah {s.deterministic_value}.")
        elif s.slot_id == "owner_semester":
            parts.append(f"Saat ini kamu berada di {s.deterministic_value}.")
        elif s.slot_id == "birth_date":
            parts.append(f"Tanggal lahirmu adalah {s.deterministic_value}.")
        elif s.slot_id == "current_age":
            parts.append(f"Umurmu saat ini {s.deterministic_value}.")
        elif s.slot_id == "next_birthday":
            parts.append(f"Ulang tahunmu berikutnya jatuh pada {s.deterministic_value}.")
        else:
            parts.append(f"{s.label_id}: {s.deterministic_value}.")
    return " ".join(parts).strip() if parts else None
