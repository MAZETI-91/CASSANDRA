"""Structured local personal memory extraction for CASSANDRA (M4.2).

Extracts explicit, meaningful personal context from completed user turns using
local processing only.

Design highlights:
- Never saves every user message; requires explicit self-statements above the
  meaningful-memory confidence threshold.
- Deterministic structured Indonesian + English extraction runs fast (<5 ms,
  zero extra VRAM, zero risk of 0.6B hallucination).
- Optional sequential local LLM extraction hook (using the SAME already-loaded
  model, never a second instance) with strict JSON schema validation and
  groundedness cross-checking against the user utterance.
- Every candidate passes ``MemoryPolicy`` before persistence.
- Never raises unhandled exceptions that could disrupt chat inference.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, Sequence

from continual_learning.memory.memory_manager import (
    MemoryBatchItemResult,
    MemoryBatchSaveResult,
    MemoryCandidate,
    MemoryManager,
    MemorySaveOutcome,
)
from continual_learning.memory.memory_policy import MemoryCategory, MemoryPolicy
from continual_learning.memory.person_extractor import PersonExtractor, brief_of
from continual_learning.user_profiles import name_tokens
from core.attribution import (
    ClauseSubject,
    StatementAttribution,
    asks_for_a_fact,
    attribute_statement,
    find_clause_subject,
    split_by_subject,
)
from core.birth_dates import (
    MONTH_TOKEN_PATTERN,
    format_birth_date_id,
    parse_birth_date,
)
from core.person_briefing import PeopleTold
from core.social_profile import AVOIDED, LIKED, read_style_statements, values_to_store

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")
_PUNCT_STRIP = " \t\r\n.,!?;:\"'()[]{}"


@dataclass(frozen=True)
class ExtractionBatchResult:
    """Structured summary of processing a single completed user turn."""

    source_request_id: Optional[str]
    status: str  # 'completed', 'skipped_paused', 'no_candidates', 'error'
    saved_items: tuple[MemorySaveOutcome, ...] = ()
    updated_items: tuple[MemorySaveOutcome, ...] = ()
    duplicate_count: int = 0
    rejected_policy_count: int = 0
    rejected_low_confidence_count: int = 0
    failed_count: int = 0
    candidates_found: int = 0
    latency_ms: float = 0.0
    error_type: Optional[str] = None
    people_saved: int = 0
    episodes_saved: int = 0
    threads_updated: int = 0
    sensitive_saved: int = 0
    write_state: str = "committed"
    write_event_id: Optional[str] = None
    explicit_save_requested: bool = False
    explicit_save_committed: bool = False
    explicit_save_topic: Optional[str] = None
    explicit_save_episode_id: Optional[str] = None
    explicit_save_thread_id: Optional[str] = None
    explicit_save_reason: Optional[str] = None
    batch_status: str = "empty"  # 'success', 'partial_success', 'duplicate_only', 'failed', 'empty'
    batch_result: Optional[MemoryBatchSaveResult] = None
    failed_items: tuple[MemoryBatchItemResult, ...] = ()
    verified_stored_items: tuple[MemoryBatchItemResult, ...] = ()
    # M-P0.2: Retrospective explicit-save resolution, clarification, consent & read-back verification
    clarification_needed: bool = False
    clarification_question: Optional[str] = None
    ambiguous_candidates: tuple[str, ...] = ()
    explicit_consent_recorded: bool = False
    retrospective_source_turn: Optional[str] = None
    verified_fact_ids: tuple[str, ...] = ()
    policy_classification: str = "no_candidate"
    explicit_save_summary: Optional[str] = None

    @property
    def total_persisted(self) -> int:
        return (
            len(self.saved_items)
            + len(self.updated_items)
            + self.people_saved
            + self.episodes_saved
            + self.threads_updated
            + self.sensitive_saved
        )

    @property
    def total_failed_or_rejected(self) -> int:
        return self.failed_count + self.rejected_policy_count + self.rejected_low_confidence_count

    @property
    def persisted_categories(self) -> tuple[str, ...]:
        cats: list[str] = []
        for outcome in (*self.saved_items, *self.updated_items):
            if outcome.memory and outcome.memory.category not in cats:
                cats.append(outcome.memory.category)
        if self.people_saved and "people" not in cats:
            cats.append("people")
        if self.episodes_saved and "episode" not in cats:
            cats.append("episode")
        if self.threads_updated and "thread" not in cats:
            cats.append("thread")
        if self.sensitive_saved and "sensitive" not in cats:
            cats.append("sensitive")
        return tuple(cats)

    def batch_summary_dict(self) -> dict[str, Any]:
        if self.batch_result is not None:
            return self.batch_result.to_summary_dict()
        return {
            "status": self.batch_status,
            "created_count": len(self.saved_items),
            "updated_count": len(self.updated_items),
            "duplicate_count": self.duplicate_count,
            "rejected_count": self.rejected_policy_count + self.rejected_low_confidence_count,
            "failed_count": self.failed_count,
            "items": [],
            "failures": [],
        }


def _clean_phrase(raw: str, max_len: int = 160) -> str:
    cleaned = _WS_RE.sub(" ", (raw or "").strip()).strip(_PUNCT_STRIP)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    return cleaned


def _slug_key(prefix: str, value: str, max_slug_len: int = 36) -> str:
    tokens = re.findall(r"[a-z0-9]+", value.lower())
    stop = {
        "yang", "dan", "atau", "di", "ke", "dari", "untuk", "dengan",
        "aku", "saya", "kamu", "the", "a", "an", "my", "to", "of", "in",
        "on", "for", "with", "sedang", "lagi", "ini", "itu",
    }
    kept = [t for t in tokens if t not in stop][:4]
    if not kept:
        kept = tokens[:3] or ["item"]
    slug = "_".join(kept)[:max_slug_len].strip("_")
    return f"{prefix}.{slug}" if slug else prefix


def _format_major_label(raw: str) -> str:
    """Normalize lowercase major names to Title Case while preserving acronyms."""
    cleaned = _clean_phrase(raw, max_len=80)
    if not cleaned:
        return ""
    if cleaned.islower():
        small = {"dan", "of", "and", "in", "for"}
        words = cleaned.split()
        return " ".join(
            w if (i > 0 and w in small) else w.capitalize()
            for i, w in enumerate(words)
        )
    return cleaned


_SENTENCE_LOOKUP_COMMAND_RE = re.compile(
    r"^\s*(?:(?:eh|oh|halo|hai|cassandra)\s*[,!]?\s*)*(?:(?:tolong|coba|boleh|bisa)\s+)*"
    r"(?:jelas(?:kan|in)|sebut(?:kan|in)|cerita(?:kan|in)|kasih\s+tahu|kasih\s+tau|"
    r"beri\s+tahu|rangkum|ringkas|rekap)\b",
    re.IGNORECASE,
)


def _split_clauses_with_question_flag(text: str) -> list[tuple[str, bool]]:
    """Split utterance into clauses while tracking whether a clause is a question or lookup command."""
    raw_sentences = re.findall(r"[^.!?\n;]+[.!?\n;]?", text)
    clauses: list[tuple[str, bool]] = []
    for sent in raw_sentences:
        stripped = sent.strip()
        if not stripped:
            continue
        is_q = stripped.endswith("?")
        core = stripped.rstrip(".!?\n; ").strip()
        if not core:
            continue
        is_lookup_cmd = bool(_SENTENCE_LOOKUP_COMMAND_RE.match(core))
        sub_parts = [s.strip() for s in core.split(",") if s and s.strip()]
        for idx, sub in enumerate(sub_parts):
            # Mark entire lookup-command sentence (including comma-separated list items) as non-declarative
            clauses.append((sub, is_lookup_cmd or (is_q and idx == len(sub_parts) - 1)))
    return clauses


_INTERROGATIVE_VALUE_RE = re.compile(
    r"\b(?:siapa|apa|mana|dimana|di\s+mana|kapan|kenapa|mengapa|bagaimana|gimana|berapa"
    r"|who|what|where|when|why|how|which)\b",
    re.IGNORECASE,
)

_IDENTITY_NEGATION_RE = re.compile(
    r"\b(?:bukan\s+(?:nama(?:mu|ku|saya)?|cassandra)|berbeda\s+dengan\s+nama(?:mu)?"
    r"|not\s+(?:your\s+name|cassandra)|different\s+from\s+your\s+name)\b",
    re.IGNORECASE,
)

_FIRST_PERSON_UTTERANCE_RE = re.compile(
    r"\b(?:aku|akunya|saya|gue|gw|namaku|lengkapku|panjangku|panggilanku|lahirku|ultahku|umurku|usiaku"
    r"|jurusanku|prodiku|program\s+studiku"
    r"|kampusku|kuliahku|magangku|hobiku|pekerjaanku|profesiku|domisiliku|asalku|proyekku|projekku"
    r"|targetku|tujuanku|rutinitasku|kebiasaanku|i|i'm|my)\b",
    re.IGNORECASE,
)

_THIRD_PERSON_SUBJECT_RE = re.compile(
    r"\b(?:teman(?:ku|\s+saya)?|sahabat(?:ku|\s+saya)?|kakak(?:ku|\s+saya)?|adik(?:ku|\s+saya)?"
    r"|pacar(?:ku|\s+saya)?|istri(?:ku|\s+saya)?|suami(?:ku|\s+saya)?|katanya|dia|mereka"
    r"|my\s+friend|he\s+is|she\s+is|his\s+name|her\s+name)\b",
    re.IGNORECASE,
)


def _is_valid_declarative_value(value: str) -> bool:
    """Reject empty or interrogative/question-word values from being stored as facts."""
    cleaned = (value or "").strip()
    if len(cleaned) < 2:
        return False
    if _INTERROGATIVE_VALUE_RE.search(cleaned):
        return False
    return True


# --- Structured Indonesian + English explicit self-statement patterns ---

_TRAILING_NAME_PARTICLES_RE = re.compile(
    r"(?:\s+(?:aja|saja|ya|yah|dong|deh|nih|kok|please|pls))+$",
    re.IGNORECASE,
)

_FULL_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:nama\s+(?:lengkap|panjang|resmi)(?:ku|\s+(?:saya|aku))|my\s+full\s+name)\s*"
        r"(?:adalah|itu|is)?\s*([A-Za-z][A-Za-z'\-]{1,24}(?:\s+[A-Za-z][A-Za-z'\-]{1,24}){1,4})",
        re.IGNORECASE,
    ),
)

_PREFERRED_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:(?:sekarang\s+|mulai\s+sekarang\s+)?panggil\s+(?:aku|saya|gue|gw)(?:\s+(?:aja|saja|dengan))?"
        r"|panggil\s+(?:aja|saja)"
        r"|nama\s+panggilan(?:ku|\s+(?:saya|aku))(?:\s+(?:adalah|itu))?"
        r"|(?:aku|saya|gue)\s+biasa\s+dipanggil"
        r"|call\s+me|my\s+nickname\s+is)\s+"
        r"([A-Za-z][A-Za-z'\-]{1,24}(?:\s+[A-Za-z][A-Za-z'\-]{1,20}){0,2})",
        re.IGNORECASE,
    ),
)

_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Explicit self-introductions (Indonesian + English) — excludes "nama lengkap/panjang" & "nama panggilan"
    re.compile(
        r"\b(?:nama(?!\s+(?:lengkap|panjang|resmi|panggilan))(?:ku|\s+(?:saya|aku))"
        r"|(?:per)?kenal(?:in|kan|an)(?:\s+(?:dulu|yuk|dong|deh|nih|aja|saja)){0,3}\s+(?:nama(?:ku|\s+(?:saya|aku))|aku|saya)"
        r"|my\s+name\s+is)\s*"
        r"(?:adalah|itu|aja|saja|dong)?\s*([A-Za-z][A-Za-z'\-]{1,24}(?:\s+[A-Za-z][A-Za-z'\-]{1,20}){0,3})",
        re.IGNORECASE,
    ),
    # Direct self-intro "aku Aris" / "Aku Aris" / "saya Aris" / "I'm Aris" ONLY at clause/greeting start
    # with an explicitly capitalized proper name.
    re.compile(
        r"(?:^|(?:[Hh]alo|[Hh]ai|[Hh]i|[Hh]ello|[Hh]ey|(?:[Pp]er)?[Kk]enal(?:an|in|kan)(?:\s+(?:dulu|yuk|dong|deh|nih)){0,3})\s*[,!]?\s*)"
        r"(?:[Aa]ku|[Ss]aya|I'm|I\s+am)\s+([A-Z][a-z'\-]{1,22}(?:\s+[A-Z][a-z'\-]{1,20})?)"
        r"(?=\s*(?:$|[,.!?;]|(?:dari|mahasiswa|mahasiswi|kuliah|kerja|bekerja|tinggal|asal|dan|from|a\s+student)\b))",
    ),
)

_STREET_ADDRESS_GUARD_RE = re.compile(
    r"\b(?:jl\.?|jalan|gang|gg\.?|no\.?\s*\d+|rt\.?\s*\d+|rw\.?\s*\d+|perum(?:ahan)?|komplek(?:s)?|blok\s+[A-Za-z0-9])\b",
    re.IGNORECASE,
)

_LOCATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:aku|saya)\s+(?:tinggal|berdomisili|asal|berasal)\s+(?:di|dari)\s+"
        r"([A-Za-z][A-Za-z\s\-]{2,40})(?=$|,|\s+(?:dan|tapi|sekarang|untuk|karena)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i\s+live\s+in|i'?m\s+from|i\s+am\s+based\s+in)\s+"
        r"([A-Za-z][A-Za-z\s\-]{2,40})(?=$|,|\s+(?:and|but|now)\b)",
        re.IGNORECASE,
    ),
)

_EDUCATION_MAJOR_INSTITUTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "aku mahasiswa teknik informatika di UDINUS", "saya kuliah jurusan Sistem Informasi di UI"
    re.compile(
        r"\b(?:aku|saya)\s+(?:adalah\s+)?(?:mahasiswa|mahasiswi|kuliah|studi|belajar)\s+"
        r"(?:(?:jurusan|prodi|program\s+studi)\s+)?([A-Za-z][A-Za-z\s&\-]{2,60}?)\s+di\s+"
        r"([A-Za-z0-9][A-Za-z0-9\s.\-&']{1,60}?)(?=$|[,!?.;]|\s+(?:dan|serta|untuk|karena)\b)",
        re.IGNORECASE,
    ),
    # English: "I study Informatics at UDINUS", "I'm studying Informatics at UDINUS"
    re.compile(
        r"\b(?:i\s+(?:study|am\s+studying|am\s+majoring\s+in)|i'?m\s+(?:studying|majoring\s+in))\s+"
        r"([A-Za-z][A-Za-z\s&\-]{2,60}?)\s+at\s+"
        r"([A-Za-z0-9][A-Za-z0-9\s.\-&']{1,60}?)(?=$|[,!?.;]|\s+(?:and|for|because)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i'?m|i\s+am)\s+a\s+([A-Za-z][A-Za-z\s&\-]{2,50}?)\s+student\s+at\s+"
        r"([A-Za-z0-9][A-Za-z0-9\s.\-&']{1,60}?)(?=$|[,!?.;]|\s+(?:and|for|because)\b)",
        re.IGNORECASE,
    ),
)

_EDUCATION_INSTITUTION_ONLY_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "sekarang aku sudah pindah kampus ke UGM", "aku pindah kuliah ke ITB"
    re.compile(
        r"\b(?:aku|saya)\s+(?:sudah|udah|baru\s+saja|baru)?\s*pindah\s+"
        r"(?:kampus|kuliah|universitas|univ|studi)\s+ke\s+"
        r"([A-Za-z0-9][A-Za-z0-9\s.\-&']{1,60}?)"
        r"(?=$|[,!?.;]|\s+(?:bukan|dan|serta|karena|untuk|sekarang)\b)",
        re.IGNORECASE,
    ),
    # "aku kuliah di UDINUS", "aku kuliah di UDINUS dan mengambil program studi ..."
    re.compile(
        r"\b(?:aku|saya)\s+(?:kuliah|studi)\s+di\s+"
        r"([A-Za-z0-9][A-Za-z0-9\s.\-&']{1,60}?)"
        r"(?=$|[,!?.;]|\s+(?:dan|serta|dengan|mengambil|ambil|jurusan|prodi|program\s+studi|semester|untuk|karena|ada\s+info|oh\s+iya|btw)\b)",
        re.IGNORECASE,
    ),
    # "aku mahasiswa UDINUS", "Aku mahasiswa Universitas Dian Nuswantoro"
    re.compile(
        r"\b(?:[Aa]ku|[Ss]aya)\s+(?:adalah\s+)?(?:[Mm]ahasiswa|[Mm]ahasiswi)\s+(?:di\s+)?"
        r"((?:[Uu]niversitas|[Ii]nstitut|[Pp]oliteknik|[Kk]ampus|[Ss]ekolah\s+[Tt]inggi)\s+[A-Za-z0-9\s.\-&']{2,55}?|[A-Z]{2,12})"
        r"(?=$|[,!?.;]|\s+(?:dan|serta|dengan|mengambil|jurusan|prodi|program\s+studi|semester)\b)",
    ),
    re.compile(
        r"\b(?:i\s+(?:study|go\s+to\s+university|attend))\s+(?:at\s+)?"
        r"([A-Za-z0-9][A-Za-z0-9\s.\-&']{2,60}?)(?=$|[,!?.;]|\s+(?:and|studying|majoring)\b)",
        re.IGNORECASE,
    ),
)

_EDUCATION_MAJOR_ONLY_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "mengambil program studi Teknik Informatika", "aku mengambil jurusan Teknik Informatika"
    re.compile(
        r"\b(?:(?:aku|saya|dan)\s+)?(?:sedang\s+|lagi\s+)?(?:mengambil|ambil|memilih|pilih)\s+"
        r"(?:program\s+studi|prodi|jurusan)\s+"
        r"([A-Za-z][A-Za-z\s&\-]{2,60}?)(?=$|[,!?.;]|\s+(?:di|dan|karena|untuk)\b)",
        re.IGNORECASE,
    ),
    # "jurusanku Teknik Informatika", "program studiku Teknik Informatika", "prodiku ..."
    re.compile(
        r"\b(?:program\s+studi|prodi|jurusan)(?:ku|\s+(?:saya|aku))\s+(?:adalah\s+|itu\s+)?"
        r"([A-Za-z][A-Za-z\s&\-]{2,60}?)(?=$|[,!?.;]|\s+(?:di|dan|karena)\b)",
        re.IGNORECASE,
    ),
    # "aku kuliah di UDINUS jurusan Teknik Informatika", "aku kuliah di UDINUS prodi Sistem Informasi"
    re.compile(
        r"\b(?:aku|saya)\s+(?:kuliah|studi|mahasiswa|mahasiswi)\s+di\s+[A-Za-z0-9][A-Za-z0-9\s.\-&']{1,55}?\s+"
        r"(?:(?:dan\s+|serta\s+)?(?:mengambil|ambil)\s+)?(?:program\s+studi|prodi|jurusan)\s+"
        r"([A-Za-z][A-Za-z\s&\-]{2,60}?)(?=$|[,!?.;]|\s+(?:dan|karena|untuk|semester)\b)",
        re.IGNORECASE,
    ),
    # "aku kuliah di UDINUS dan mengambil Teknik Informatika" (implicit major after institution)
    re.compile(
        r"\b(?:aku|saya)\s+(?:kuliah|studi)\s+di\s+[A-Za-z0-9][A-Za-z0-9\s.\-&']{1,55}?\s+"
        r"(?:dan|serta)\s+(?:mengambil|ambil)\s+"
        r"(?!keputusan\b|cuti\b|libur\b|uang\b)([A-Za-z][A-Za-z\s&\-]{2,60}?)(?=$|[,!?.;]|\s+(?:dan|karena|untuk|semester)\b)",
        re.IGNORECASE,
    ),
    # "aku kuliah jurusan Teknik Informatika", "aku mahasiswa prodi Teknik Informatika"
    re.compile(
        r"\b(?:aku|saya)\s+(?:kuliah\s+|mahasiswa\s+|mahasiswi\s+)?(?:program\s+studi|prodi|jurusan)\s+"
        r"([A-Za-z][A-Za-z\s&\-]{2,60}?)(?=$|[,!?.;]|\s+(?:di|dan|karena)\b)",
        re.IGNORECASE,
    ),
    # English: "my major is Informatics", "I'm majoring in Computer Science"
    re.compile(
        r"\b(?:my\s+major\s+is|i'?m\s+majoring\s+in|i\s+major\s+in|i'?m\s+studying|i\s+am\s+studying)\s+"
        r"([A-Za-z][A-Za-z\s&\-]{2,60}?)(?=$|[,!?.;]|\s+(?:at|and|for)\b)",
        re.IGNORECASE,
    ),
)

_EDUCATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:aku|saya)\s+(?:sedang|lagi)\s+(?:mengerjakan|nyusun|menyusun|fokus)\s+"
        r"((?:skripsi|tesis|disertasi|tugas\s+akhir)[^,.!?]{0,90})",
        re.IGNORECASE,
    ),
)

_SEMESTER_WORD_MAP: dict[str, int] = {
    "satu": 1, "pertama": 1, "kesatu": 1, "first": 1,
    "dua": 2, "kedua": 2, "second": 2,
    "tiga": 3, "ketiga": 3, "third": 3,
    "empat": 4, "keempat": 4, "fourth": 4,
    "lima": 5, "kelima": 5, "fifth": 5,
    "enam": 6, "keenam": 6, "sixth": 6,
    "tujuh": 7, "ketujuh": 7, "seventh": 7,
    "delapan": 8, "kedelapan": 8, "eighth": 8,
    "sembilan": 9, "kesembilan": 9, "ninth": 9,
    "sepuluh": 10, "kesepuluh": 10, "tenth": 10,
    "sebelas": 11, "kesebelas": 11,
    "dua belas": 12, "keduabelas": 12,
    "tiga belas": 13,
    "empat belas": 14,
}


def _parse_semester_label(raw: str) -> Optional[str]:
    token = _WS_RE.sub(" ", (raw or "").strip().lower())
    if not token:
        return None
    if token.isdigit():
        num = int(token)
        return f"Semester {num}" if 1 <= num <= 14 else None
    num = _SEMESTER_WORD_MAP.get(token)
    return f"Semester {num}" if num is not None else None


def _capitalize_first(text: str) -> str:
    cleaned = _clean_phrase(text, max_len=200)
    if not cleaned:
        return ""
    return cleaned[0].upper() + cleaned[1:]


def _normalize_projek_spelling(text: str) -> str:
    out = re.sub(r"\b(?:projek|proyek)2\b", "proyek-proyek", text, flags=re.IGNORECASE)
    return re.sub(r"\bprojek\b", "proyek", out, flags=re.IGNORECASE)


_EDUCATION_SEMESTER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:(?:aku|saya|gue|gw)\s+(?:(?:sekarang|saat\s+ini|kini)\s+)?"
        r"(?:(?:sudah|udah|lagi|sedang|baru|masih|naik(?:\s+ke)?|masuk(?:\s+ke)?|di|kuliah|mahasiswa|mahasiswi)\s+){0,3}"
        r"|semester(?:ku|\s+(?:saya|aku))\s+(?:sekarang\s+|saat\s+ini\s+)?(?:adalah\s+|udah\s+|sudah\s+)?)"
        r"semester\s+(?:ke[\s-]?)?"
        r"(?P<sem>\d{1,2}|dua\s+belas|tiga\s+belas|empat\s+belas"
        r"|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|sebelas"
        r"|pertama|kesatu|kedua|ketiga|keempat|kelima|keenam|ketujuh|kedelapan|kesembilan|kesepuluh|kesebelas)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bsemester(?:ku|\s+(?:saya|aku))\s+(?:sekarang\s+|saat\s+ini\s+)?(?:adalah\s+|udah\s+|sudah\s+|di\s+)?"
        r"(?P<sem>\d{1,2}|dua\s+belas|tiga\s+belas|empat\s+belas"
        r"|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|sebelas)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i'?m|i\s+am)\s+(?:currently\s+)?(?:in\s+)?(?:my\s+)?"
        r"(?:(?P<sem1>\d{1,2})(?:st|nd|rd|th)?\s+semester|semester\s+(?P<sem2>\d{1,2}))\b",
        re.IGNORECASE,
    ),
)

_INTERNSHIP_CONTEXT_RE = re.compile(
    r"\b(?:magang|internship|intern|studi\s+independen|msib|kampus\s+merdeka|program\s+magang)\b",
    re.IGNORECASE,
)

_EXPERIENCE_INTERNSHIP_NAMED_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "aku lagi ikut program magang internal kampus yang bernama Bengkel Koding"
    re.compile(
        r"\b(?:aku|saya|gue|gw)\s+(?:juga\s+)?(?:(?:sekarang|saat\s+ini)\s+)?"
        r"(?:(?:sedang|lagi|baru|sudah|udah)\s+)?"
        r"(?:mengikuti|ikut(?:an)?|menjalani|jalani|masuk|bergabung\s+(?:di|dengan|ke)?|terdaftar\s+di)\s+"
        r"(?P<kind>(?:program\s+)?(?:magang|internship|intern|studi\s+independen|msib|kampus\s+merdeka)"
        r"(?:\s+(?:internal\s+kampus|eksternal|kampus|industri|riset|mandiri|msib|bersertifikat|[a-z]{2,18})){0,3}?)"
        r"\s+(?:(?:yang\s+)?(?:bernama|namanya|disebut|berjudul)|di)\s+"
        r"(?P<name>[A-Za-z0-9][A-Za-z0-9\s.&'\-/]{1,70}?)"
        r"(?=$|[,.;!?]|\s+(?:di\s*mana|dimana|yang|dan|serta|untuk|sebagai|sekaligus|dengan)\b)",
        re.IGNORECASE,
    ),
    # "aku lagi magang di Tokopedia" / "aku magang internal kampus di Bengkel Koding"
    re.compile(
        r"\b(?:aku|saya|gue|gw)\s+(?:juga\s+)?(?:(?:sekarang|saat\s+ini)\s+)?"
        r"(?:(?:sedang|lagi|baru|mulai|pernah)\s+)?"
        r"(?P<kind>(?:magang|internship|intern)(?:\s+(?:internal\s+kampus|eksternal|kampus|industri|riset|mandiri)){0,2})"
        r"\s+(?:di|pada)\s+"
        r"(?P<name>[A-Za-z0-9][A-Za-z0-9\s.&'\-/]{1,70}?)"
        r"(?=$|[,.;!?]|\s+(?:sebagai|jadi|di\s*mana|dimana|dan|serta|untuk|karena|sekaligus)\b)",
        re.IGNORECASE,
    ),
)

_EXPERIENCE_INTERNSHIP_UNNAMED_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "Aku ikut program magang internal kampus."
    re.compile(
        r"\b(?:aku|saya|gue|gw)\s+(?:juga\s+)?(?:(?:sekarang|saat\s+ini)\s+)?"
        r"(?:(?:sedang|lagi|baru|sudah|udah)\s+)?"
        r"(?:mengikuti|ikut(?:an)?|menjalani|jalani)\s+"
        r"(?:program\s+)?"
        r"(?P<kind>(?:magang|internship|intern|studi\s+independen|msib|kampus\s+merdeka)"
        r"(?:\s+(?:internal\s+kampus|eksternal|kampus|industri|riset|mandiri|msib|bersertifikat)){0,3})"
        r"(?=$|[,.;!?]|\s+(?:dan|tapi|untuk|di\s+semester|karena)\b)",
        re.IGNORECASE,
    ),
)

_EXPERIENCE_PROGRAM_FOLLOWUP_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "Programnya namanya Bengkel Koding." / "Nama programnya Bengkel Koding." / "Nama magangnya Bengkel Koding."
    re.compile(
        r"\b(?:nama\s+)?(?:program|magang|internship)(?:nya|ku|\s+(?:saya|aku)|\s+itu)\s+"
        r"(?:adalah\s+|itu\s+|yaitu\s+)?(?:(?:yang\s+)?(?:ber)?nama(?:nya)?\s+)?"
        r"(?P<name>[A-Za-z0-9][A-Za-z0-9\s.&'\-/]{1,70}?)"
        r"(?=$|[,.;!?]|\s+(?:di\s*mana|dimana|yang|dan|untuk)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:program|magang|internship)\s+(?:itu\s+)?(?:ber)?nama(?:nya)?\s+"
        r"(?P<name>[A-Za-z0-9][A-Za-z0-9\s.&'\-/]{1,70}?)"
        r"(?=$|[,.;!?]|\s+(?:di\s*mana|dimana|yang|dan|untuk)\b)",
        re.IGNORECASE,
    ),
)

_EXPERIENCE_ORG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:aku|saya|gue|gw)\s+(?:juga\s+)?(?:(?:sedang|lagi)\s+)?"
        r"(?:mengikuti|ikut|bergabung\s+(?:di|dengan)|aktif\s+di)\s+"
        r"(?P<kind>organisasi|komunitas|ukm|kepanitiaan|volunteer|relawan)\s+"
        r"(?:(?:yang\s+)?(?:bernama|namanya)\s+)?"
        r"(?P<name>[A-Za-z0-9][A-Za-z0-9\s.&'\-/]{1,70}?)"
        r"(?=$|[,.;!?]|\s+(?:sebagai|jadi|dan|untuk|di\s*mana|dimana)\b)",
        re.IGNORECASE,
    ),
)

_EXPERIENCE_ROLE_NOUN_RE = re.compile(
    r"\b(?:asisten|asistensi|assis+tensi|assistant|mentor|tutor|pengajar|instruktur|ketua|wakil|sekretaris|bendahara"
    r"|koordinator|coordinator|anggota|member|staff|staf|panitia|engineer|developer|programmer"
    r"|designer|desainer|analis|analyst|peneliti|researcher|intern|trainee|moderator|leader|lead"
    r"|manager|manajer|admin|administrator|operator|kontributor|contributor|volunteer|relawan"
    r"|pembicara|speaker|tester|qa|frontend|backend|fullstack|devops|data\s+scientist|ml|ai"
    r"|tentor|fasilitator|pembimbing|pengurus|divisi)\b",
    re.IGNORECASE,
)

_EXPERIENCE_ROLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:(?:di\s*mana|dimana|di\s+situ|di\s+sana)\s+)?"
        r"(?:aku|saya|gue|gw)\s+(?:juga\s+)?(?:(?:sekarang|saat\s+ini|sedang|lagi)\s+)?"
        r"(?:menjadi|jadi|berperan\s+sebagai|bertugas\s+sebagai|menjabat\s+sebagai)\s+"
        r"(?P<role>[^,.!?]{3,90}?)"
        r"(?=$|[,.;!?]|\s+(?:sekaligus|serta|sambil|dan\s+(?:juga\s+)?(?:mengerjakan|ngerjain|membantu|mengurus|mengelola|membuat|membangun|mengembangkan|menyiapkan|membimbing|mendampingi))\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:peran|posisi|jabatan|role)(?:ku|\s+(?:saya|aku))(?:\s+di\s+[A-Za-z0-9\s]{2,30})?\s+"
        r"(?:adalah|sebagai|jadi|yaitu)\s+"
        r"(?P<role>[^,.!?]{3,90}?)"
        r"(?=$|[,.;!?]|\s+(?:sekaligus|serta|sambil)\b)",
        re.IGNORECASE,
    ),
)

_EXPERIENCE_ASISTEN_VERB_RE = re.compile(
    r"^(?:asisten|asistensi|assis+tensi)\s+(?P<verb>mengajar|membimbing|mendampingi|melatih|praktikum|penelitian|riset)\s+(?P<target>.+)$",
    re.IGNORECASE,
)

_EXPERIENCE_COMBINED_RESP_RE = re.compile(
    r"\b(?:sekaligus|sambil|serta|dan\s+juga)\s+"
    r"(?P<act>(?:mengerjakan|ngerjain|kerjakan|membantu|bantu|mengajar|ngajar|mengelola"
    r"|mengurus|mengembangkan|membangun|membuat|bikin|merancang|membimbing|mendampingi"
    r"|menyiapkan|mengkoordinir|mengawasi|meneliti|riset)[^,.!?]{3,140})",
    re.IGNORECASE,
)

_EXPERIENCE_EXPLICIT_RESP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:tanggung\s+jawab(?:ku|\s+(?:saya|aku))|tugas(?:ku|\s+(?:saya|aku))(?:\s+di\s+(?:sana|situ|magang|program\s+itu))?)\s+"
        r"(?:adalah|meliputi|yaitu|untuk)?\s*(?P<act>[^,.!?]{5,150})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:aku|saya|gue|gw)\s+(?:juga\s+)?bertugas\s+(?:untuk\s+)?"
        r"(?P<act>(?:mengerjakan|membantu|mengajar|mengelola|mengurus|mengembangkan|membangun|membuat|merancang|membimbing|mendampingi|menyiapkan)[^,.!?]{3,140})",
        re.IGNORECASE,
    ),
)

_EXPERIENCE_INCREMENTAL_RESP_RE = re.compile(
    r"\b(?:aku|saya|gue|gw)\s+(?:juga|selain\s+itu\s+(?:aku|saya)?\s*juga?|turut|ikut)\s+"
    r"(?:(?:sedang|lagi)\s+)?"
    r"(?P<act>(?:mengerjakan|ngerjain|membantu|mengajar|mengelola|mengurus|mengembangkan"
    r"|membangun|membuat|merancang|membimbing|mendampingi|menyiapkan)[^,.!?]{4,140})",
    re.IGNORECASE,
)

_WORK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:aku|saya)\s+(?:bekerja|kerja)\s+(?:sebagai|di|menjadi)\s+([^,.!?]{3,90})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:pekerjaan(?:ku|\s+saya)|profesi(?:ku|\s+saya))\s+(?:adalah|sebagai)?\s*([^,.!?]{3,80})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i\s+work\s+(?:as|at)|my\s+job\s+is)\s+([^,.!?]{3,90})",
        re.IGNORECASE,
    ),
)

_PROJECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:aku|saya)\s+(?:juga\s+)?(?:sedang|lagi)\s+(?:mengerjakan|membangun|mengembangkan|bikin|membuat)\s+"
        r"((?:proyek|project|aplikasi|sistem|website|produk|riset|penelitian|bot|game)[^,.!?]{0,110})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:proyek|project)\s+(?:pribadi(?:ku|\s+saya)?|utama(?:ku|\s+saya)?|ku|saya)\s+"
        r"(?:adalah|itu|bernama|namanya|tentang)?\s*([^,.!?]{3,110})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:i'?m|i\s+am)\s+(?:currently\s+)?(?:working\s+on|building|developing)\s+"
        r"((?:a\s+|an\s+|my\s+)?(?:project|app|system|website|tool|research)[^,.!?]{0,110})",
        re.IGNORECASE,
    ),
)

_GOAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:target(?:ku|\s+saya|\s+aku)|tujuan(?:ku|\s+saya|\s+aku)|resolusi(?:ku|\s+saya))\s+"
        r"(?:tahun\s+ini\s+|bulan\s+ini\s+)?(?:adalah|ingin|mau|untuk)?\s*([^,.!?]{4,120})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:aku|saya)\s+(?:punya\s+target|berencana|ingin\s+mencapai|mau\s+menyelesaikan)\s+"
        r"([^,.!?]{4,120})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:my\s+goal\s+is\s+(?:to\s+)?|i\s+want\s+to\s+achieve)\s+([^,.!?]{4,120})",
        re.IGNORECASE,
    ),
)

_HOBBY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:hobi(?:ku|\s+(?:saya|aku))(?:\s+adalah)?|(?:aku|saya)\s+(?:punya\s+)?hobi|my\s+hobb(?:y|ies)\s+(?:is|are))\s+([^,.!?]{3,90})",
        re.IGNORECASE,
    ),
)

# --- M-P0.2: Strict Date-of-Birth & Birthday Extraction (first-person speaker only) ---
_DATE_EXPR_CAPTURE = (
    rf"(?:"
    rf"\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}"
    rf"|\d{{1,2}}\s*[-/.\s]+\s*{MONTH_TOKEN_PATTERN}\.?(?:\s*[-/,.\s]+\s*\d{{4}})?"
    rf"|{MONTH_TOKEN_PATTERN}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*,?\s*\d{{4}})?"
    rf"|\d{{1,2}}\s*[/\-.]\s*\d{{1,2}}(?:\s*[/\-.]\s*\d{{4}})?"
    rf")"
)

_BIRTH_DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "Aku lahir tanggal 1 September 2005", "aku lahir di tanggal 1 September 2005", "aku lahir pada 1 September 2005"
    re.compile(
        rf"\b(?:aku|saya|gue|gw)\s+(?:itu\s+)?(?:di)?lahir(?:kan)?\s+"
        rf"(?:(?:di|pada|itu|adalah|yaitu|tanggal|tgl\.?)\s+)*({_DATE_EXPR_CAPTURE})\b",
        re.IGNORECASE,
    ),
    # "Tanggal lahirku 1 September 2005", "Tanggal lahir saya 1 September 2005", "Tgl lahirku 01/09/2005"
    re.compile(
        rf"\b(?:tanggal|tgl\.?)\s+lahir(?:ku|\s+(?:saya|aku|gue|gw))\s*"
        rf"(?:(?:itu|adalah|yaitu|di|pada|tanggal|tgl\.?)\s+|[:=]\s*)*({_DATE_EXPR_CAPTURE})\b",
        re.IGNORECASE,
    ),
    # "Ulang tahunku tanggal 1 September [2005]", "Ultahku 1 September"
    re.compile(
        rf"\b(?:(?:tanggal|tgl\.?)\s+)?(?:ulang\s*tahun|ultah)(?:ku|\s+(?:saya|aku|gue|gw))\s*"
        rf"(?:(?:itu|adalah|yaitu|jatuh|di|pada|setiap|tiap|tanggal|tgl\.?)\s+|[:=]\s*)*({_DATE_EXPR_CAPTURE})\b",
        re.IGNORECASE,
    ),
    # "Aku ulang tahun tanggal 1 September [2005]"
    re.compile(
        rf"\b(?:aku|saya|gue|gw)\s+(?:ulang\s*tahun|ultah)\s+"
        rf"(?:(?:di|pada|setiap|tiap|tanggal|tgl\.?)\s+)*({_DATE_EXPR_CAPTURE})\b",
        re.IGNORECASE,
    ),
    # English: "I was born on September 1, 2005", "My birthday / date of birth is September 1, 2005"
    re.compile(
        rf"\b(?:i\s+was\s+born(?:\s+on)?|my\s+(?:date\s+of\s+birth|birth\s*date|dob|birthday)\s+(?:is|was)(?:\s+on)?)\s+"
        rf"({_DATE_EXPR_CAPTURE})\b",
        re.IGNORECASE,
    ),
)

_RETROSPECTIVE_TOPIC_HINTS: tuple[tuple[str, re.Pattern[str], tuple[str, ...]], ...] = (
    (
        "birth_date",
        re.compile(r"\b(?:tanggal\s+lahir|tgl\.?\s+lahir|ulang\s*tahun|ultah|lahir(?:ku|nya)?|birth\s*date|birthday|dob)\b", re.IGNORECASE),
        ("profile.birth_date", "profile.birthday"),
    ),
    (
        "home_address",
        re.compile(r"\b(?:alamat(?:\s+rumah)?(?:ku|saya)?|address)\b", re.IGNORECASE),
        ("sensitive.home_address",),
    ),
    (
        "hobbies",
        re.compile(r"\b(?:hobi(?:ku|nya)?|hobb(?:y|ies))\b", re.IGNORECASE),
        ("profile.hobbies",),
    ),
    (
        "full_name",
        re.compile(r"\b(?:nama\s+(?:lengkap|panjang|resmi)(?:ku|nya)?|full\s+name)\b", re.IGNORECASE),
        ("profile.full_name",),
    ),
    (
        "location",
        re.compile(r"\b(?:domisili|tempat\s+tinggal|kota\s+tinggal|asal(?:ku)?)\b", re.IGNORECASE),
        ("profile.location",),
    ),
    (
        "education",
        re.compile(r"\b(?:kuliah|kampus|universitas|univ|jurusan|prodi|program\s+studi|semester|pendidikan)\b", re.IGNORECASE),
        ("education.institution", "education.major", "education.current_semester", "education.current"),
    ),
    (
        "experience",
        re.compile(r"\b(?:magang|internship|bengkel\s+koding|asisten|hibah|pengalaman)\b", re.IGNORECASE),
        ("experience.internship.program", "experience.internship.role", "experience.internship.responsibilities"),
    ),
    (
        "work",
        re.compile(r"\b(?:pekerjaan|profesi|kerja(?:an)?)\b", re.IGNORECASE),
        ("work.role",),
    ),
)

_SAVE_ALL_CUE_RE = re.compile(
    r"\b(?:simpan\s+semua(?:nya)?|catat\s+semua(?:nya)?|ingat\s+semua(?:nya)?|semua(?:nya)?\s+(?:itu|tadi)|keduanya|kedua-duanya)\b",
    re.IGNORECASE,
)

_HUMAN_KEY_LABELS_ID: dict[str, str] = {
    "profile.birth_date": "tanggal lahir",
    "profile.birthday": "tanggal ulang tahun",
    "profile.full_name": "nama lengkap",
    "profile.preferred_name": "nama panggilan",
    "profile.name": "nama",
    "profile.hobbies": "hobi",
    "profile.location": "domisili",
    "education.institution": "kampus",
    "education.major": "jurusan",
    "education.current_semester": "semester",
    "experience.internship.program": "program magang",
    "experience.internship.role": "peran magang",
    "experience.internship.responsibilities": "tanggung jawab magang",
    "work.role": "pekerjaan",
    "sensitive.home_address": "alamat rumah",
}


def _human_describe_candidate(cand: MemoryCandidate) -> str:
    label = _HUMAN_KEY_LABELS_ID.get(cand.memory_key, cand.memory_key)
    val = (
        format_birth_date_id(cand.memory_value)
        if cand.memory_key in ("profile.birth_date", "profile.birthday")
        else cand.memory_value
    )
    return f"{label} ({val})"

# --- M5.2 Longitudinal patterns: People, Transitions, Episodes, Threads, Explicit Sensitive Address ---

_EXPLICIT_SAVE_INTENT_RE = re.compile(
    r"\b(?:(?:tolong\s+|bisa\s+)?(?:ingat(?:in)?|simpan(?:kan)?|catat(?:kan)?|jangan\s+lupa\s+(?:ingat|simpan))|please\s+(?:remember|save)|remember\s+my|save\s+my)\b",
    re.IGNORECASE,
)

_SENSITIVE_ADDRESS_EXTRACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:alamat(?:\s+rumah)?(?:ku|\s+(?:saya|aku))?|rumah(?:ku|\s+(?:saya|aku))|my\s+(?:home\s+)?address)"
        r"\s*(?:(?:ada\s+)?di|adalah|yaitu|:|is)?\s*"
        r"(?!(?:tadi|itu|ini|tersebut|ke\s+memori|di\s+memori|ke\s+memory|di\s+memory)\b)"
        r"((?:jl\.?|jalan|gang|gg\.?|perum(?:ahan)?|komplek(?:s)?|blok|\d+[A-Za-z]?\s+[A-Za-z])[^\n!?;]{4,160})",
        re.IGNORECASE,
    ),
)

_STORY_CORRECTION_RE = re.compile(
    r"\b(?:bukan\s+(?:soal|tentang|karena)\s+([^,.!?]{2,60})\s*,?\s*(?:tapi|tetapi|melainkan|sebenarnya(?:\s+(?:soal|tentang|karena))?)\s+([^.!?\n]{3,140})"
    r"|sebenarnya\s+(?:itu\s+)?(?:soal|tentang)\s+([^.!?\n]{3,140}))",
    re.IGNORECASE,
)

_ISSUE_RESOLVED_RE = re.compile(
    r"\b(?:(?:masalah|konflik|urusan|debat|permasalahan)(?:nya|\s+(?:sama|dengan)\s+\w+)?\s+(?:sudah|udah)\s+(?:selesai|beres|kelar|aman)"
    r"|(?:kami|kita|aku\s+(?:sama|dan)\s+\w+)\s+(?:sudah|udah)\s+(?:baikan|berdamai|akrab\s+lagi|clear)"
    r"|(?:sudah|udah)\s+(?:baikan|berdamai|selesai\s+masalahnya|beres\s+semua)\b)",
    re.IGNORECASE,
)

_EXPLICIT_STORY_SAVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:tolong\s+|bisa\s+)?(?:ingat(?:kan|in|-ingat)?|diingat|simpan(?:kan)?|disimpan|catat(?:kan)?|dicatat|save)\s+"
        r"(?:dulu\s+|aja\s+|dong\s+|deh\s+|ya\s+|semua\s+)?"
        r"(?:cerita(?:\s+penting|\s+aku|\s+saya|\s+ku|\s+ini|\s+tadi)?|curhat(?:an)?(?:ku)?|obrolan(?:\s+ini|\s+kita)?|"
        r"percakapan(?:\s+ini|\s+kita)?|hal(?:\s+ini|\s+itu|\s+tadi|\s+tersebut)?|kisah(?:\s+ini)?|masalah(?:\s+ini)?|pembahasan(?:\s+ini)?|"
        r"info(?:rmasi)?(?:\s+penting|\s+ini|\s+itu|\s+tadi|\s+tersebut|\s+tanggal\s+lahir)?|"
        r"fakta(?:\s+ini|\s+itu|\s+tadi|\s+tersebut)?|data(?:\s+ini|\s+itu|\s+tadi|\s+tersebut)?|"
        r"tanggal\s+lahir(?:ku|nya|\s+(?:itu|ini|tadi|saya|aku|[A-Za-z]+))?|tgl\.?\s+lahir(?:ku|nya|\s+\S+)?|"
        r"ulang\s*tahun(?:ku|nya|\s+\S+)?|ultah(?:ku|nya)?|hobi(?:ku|nya)?|alamat(?:\s+rumah)?(?:ku|\s+tadi|\s+itu)?|"
        r"pengalaman(?:\s+ini|\s+itu|\s+tadi)?|apa\s+yang\s+(?:baru\s+)?(?:aku|saya|gue)\s+(?:cerita(?:in|kan)?|sampaikan|bilang)|"
        r"ini|itu|tadi|tersebut|ya|dulu|dong|aja|ke\s+memori|di\s+memori|ke\s+memory|di\s+memory)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:masukin|masukkan|taruh|simpan|catat)\s+(?:(?:semua\s+)?(?:[\w\s]{0,36}?)\s+)?(?:ke|di)\s+(?:dalam\s+)?(?:memori|memory)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:simpan|catat|ingat(?:kan)?)\s+.{1,45}\s+secara\s+permanen\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:aku|saya|gue)\s+(?:ingin|mau|pengen)\s+kamu\s+(?:mengingat|ingat|menyimpan|simpan|mencatat|catat)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:kita\s+)?(?:lanjut(?:kan|in)?|bahas\s+lagi)\s+(?:(?:pembahasan|cerita|obrolan|topik)(?:\s+ini)?|ini|lagi)?\s*"
        r"(?:nanti|besok|lain\s+kali|di\s+sesi\s+(?:berikutnya|selanjutnya|lain))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:nanti|besok|lain\s+kali|di\s+sesi\s+(?:berikutnya|selanjutnya|lain))\s+"
        r"(?:kita\s+)?(?:lanjut(?:kan|in)?|bahas\s+lagi|ngobrol\s+lagi)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:agar|supaya|biar)\s+(?:bisa\s+)?(?:kita\s+)?(?:lanjut(?:kan|in)?|dilanjut(?:kan|in)?|dibahas\s+lagi)\s+"
        r"(?:nanti|besok|lain\s+kali|di\s+sesi\s+(?:berikutnya|selanjutnya|lain))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ini\s+penting\s+(?:buatku|bagiku|untukku|buat\s+aku)|jangan\s+sampai\s+(?:kamu\s+)?lupa|jangan\s+dilupa(?:in|kan)|"
        r"jangan\s+lupa\s+(?:ya|cerita|hal|info(?:rmasi)?|fakta|tanggal\s+lahir|pembahasan|obrolan|ini|itu|tadi|tersebut))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:simpan\s+ya\b|disimpan\s+ya\b|tolong\s+diingat\b|tolong\s+disimpan\b|"
        r"please\s+(?:remember|save)\s+(?:this\s+|that\s+)?(?:story|topic|conversation|info(?:rmation)?|facts?|my\s+birthday|my\s+birth\s*date)|save\s+this\s+for\s+(?:later|next\s+session))\b",
        re.IGNORECASE,
    ),
)

_VAGUE_INGAT_YA_ONLY_RE = re.compile(
    r"\b(?:ingat\s+ya|diingat\s+ya)\b",
    re.IGNORECASE,
)

_STORY_BACKREF_RE = re.compile(
    r"\b(?:tadi|itu|tersebut|cerita\s+ini|hal\s+ini|info(?:rmasi)?\s+(?:ini|itu|tadi|tersebut)|fakta\s+(?:ini|itu|tadi|tersebut)|"
    r"pembahasan\s+ini|masalah\s+ini|obrolan\s+ini|percakapan\s+ini|yang\s+baru|sebelumnya|di\s+atas)\b",
    re.IGNORECASE,
)

_EXPLICIT_NARRATIVE_STORY_CUE_RE = re.compile(
    r"\b(?:cerita(?:ku|\s+penting|\s+ini|\s+tadi)?|curhat(?:an)?|kisah|masalah|pembahasan|"
    r"lanjut(?:kan|in)?\s+(?:nanti|besok|lain\s+kali|di\s+sesi))\b",
    re.IGNORECASE,
)

# "Simpan cerita ini: hari ini aku menang lomba"
_STORY_AFTER_COLON_RE = re.compile(r"^[^:\n]{4,70}:\s*(?P<story>\S+(?:\s+\S+){4,})\s*$")

_FIRST_PERSON_SUBSTANTIVE_NARRATIVE_RE = re.compile(
    r"\b(?:aku|saya|gue|gw)\b.*\b(?:pernah|waktu\s+itu|akhir-akhir\s+ini|belakangan\s+ini|"
    r"jujur|sebenarnya|rasanya|kepikiran|overthinking|takut|cemas|sedih|capek|lelah|bingung|"
    r"sendirian|terbebani|gagal|kecewa|khawatir|cerita|curhat|mengalami|merasa)\b",
    re.IGNORECASE,
)

_PERSPECTIVE_PRONOUN_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bdiriku\b", re.IGNORECASE), "dirinya"),
    (re.compile(r"\bkemampuanku\b", re.IGNORECASE), "kemampuannya"),
    (re.compile(r"\bperasaanku\b", re.IGNORECASE), "perasaannya"),
    (re.compile(r"\bpikiranku\b", re.IGNORECASE), "pikirannya"),
    (re.compile(r"\bkeraguanku\b", re.IGNORECASE), "keraguannya"),
    (re.compile(r"\bceritaku\b", re.IGNORECASE), "ceritanya"),
    (re.compile(r"\bmasalahku\b", re.IGNORECASE), "masalahnya"),
    (re.compile(r"\bhidupku\b", re.IGNORECASE), "hidupnya"),
    (re.compile(r"\btemanku\b", re.IGNORECASE), "temannya"),
    (re.compile(r"\bpacarku\b", re.IGNORECASE), "pacarnya"),
    (re.compile(r"\bmantanku\b", re.IGNORECASE), "mantannya"),
    (re.compile(r"\bkeluargaku\b", re.IGNORECASE), "keluarganya"),
    (re.compile(r"\b(?:aku|saya|gue|gw)\b", re.IGNORECASE), "pengguna"),
)


def _normalize_episode_summary_perspective(text: str) -> str:
    """Convert raw first-person user phrasing into clear user-attributed third-person framing.

    Prevents Qwen3.5 from confusing the user's 'diriku'/'aku' with CASSANDRA's own identity.
    """
    out = _clean_phrase(text, max_len=320)
    if not out:
        return out
    for pat, repl in _PERSPECTIVE_PRONOUN_SUBS:
        out = pat.sub(repl, out)
    # Capitalize leading 'pengguna' cleanly
    if out.startswith("pengguna "):
        out = "Pengguna " + out[len("pengguna "):]
    return _clean_phrase(out, max_len=320)

_EXPLICIT_STORY_FORGET_RE = re.compile(
    r"\b(?:tolong\s+|bisa\s+)?(?:lupakan|hapus(?:kan)?|jangan\s+ingat(?:\s+lagi)?)\s+"
    r"(?:cerita|episode|topik|pembahasan|memori)\s*(?:kemarin\s+|tadi\s+)?(?:soal|tentang|mengenai)?\s*([^.!?\n]{2,80})?",
    re.IGNORECASE,
)

_META_SAVE_STRIP_RE = re.compile(
    r"(?:\b(?:tolong|bisa|ya|dong|deh)\b|\b(?:ingat(?:kan|in)?|simpan(?:kan)?|catat(?:kan)?)\s+(?:cerita(?:\s+penting)?|info(?:rmasi)?(?:\s+itu|\s+ini|\s+tadi)?|fakta(?:\s+itu|\s+ini|\s+tadi)?|hal|ini|itu|tadi|ya)\b"
    r"|\b(?:aku|saya|gue)\s+(?:ingin|mau|pengen)\s+kamu\s+(?:mengingat|ingat|menyimpan|simpan|mencatat|catat)\s+(?:hal\s+(?:ini|itu)|cerita\s+(?:ini|itu)|info(?:rmasi)?\s+(?:ini|itu|tadi)|ini|itu)(?:\s+(?:di|ke)\s+(?:dalam\s+)?(?:memori|memory)(?:\s+kamu)?)?\b"
    r"|\b(?:di|ke)\s+(?:dalam\s+)?(?:memori|memory)(?:\s+kamu)?\b"
    r"|\b(?:agar|supaya|biar)\s+(?:bisa\s+)?(?:kita\s+)?lanjut(?:kan|in)?\s+(?:nanti|besok|di\s+sesi\s+(?:berikutnya|selanjutnya))\b"
    r"|\b(?:kita\s+)?lanjut(?:kan|in)?\s+(?:pembahasan|cerita|obrolan|topik|ini)\s+(?:nanti|besok|lain\s+kali|di\s+sesi\s+(?:berikutnya|selanjutnya|lain))\b"
    r"|\b(?:ini\s+penting\s+(?:buatku|bagiku|untukku)|jangan\s+sampai\s+lupa|jangan\s+lupa\s+(?:cerita|hal|info(?:rmasi)?|pembahasan|ini|itu|tadi))\b)",
    re.IGNORECASE,
)


_STORY_DEVELOPMENT_RE = re.compile(
    r"\b(?:ada\s+perkembangan(?:\s+baru)?|perkembangan\s+(?:baru|terbaru)|update\s+(?:soal|tentang|cerita|terbaru)"
    r"|sekarang\s+(?:pandanganku|aku\s+mulai|rasanya|situasinya|akhirnya)|ternyata\s+(?:sekarang|kemarin|tadi)"
    r"|barusan\s+ada\s+kabar|soal\s+(?:cerita|masalah)\s+(?:yang\s+)?kemarin)\b",
    re.IGNORECASE,
)


def detect_story_development_intent(text: str) -> bool:
    """Return True when the user reports a new development or perspective shift on an ongoing story."""
    cleaned = (text or "").strip()
    if len(cleaned.split()) < 5:
        return False
    return bool(_STORY_DEVELOPMENT_RE.search(cleaned))


def detect_explicit_story_save_intent(text: str) -> bool:
    """Return True when the user explicitly asks CASSANDRA to remember/save a story, topic, or fact."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    # Pure address-only save requests with inline address value are handled by the sensitive address vault
    if any(p.search(cleaned) for p in _SENSITIVE_ADDRESS_EXTRACT_PATTERNS) and not re.search(
        r"\b(?:cerita|kisah|masalah|pembahasan|pengalaman|info(?:rmasi)?|lanjut(?:kan|in)?)\b",
        cleaned,
        re.IGNORECASE,
    ):
        return False
    if any(pat.search(cleaned) for pat in _EXPLICIT_STORY_SAVE_PATTERNS):
        # Guard bare vague "ingat ya" without a concrete target (e.g. "Ingat ya!" or "Ingat ya nanti")
        if re.fullmatch(r"\s*(?:oke|ok|ya|iya|sip|baik)?[\s,]*(?:di)?ingat\s+ya\s*[!.]*\s*", cleaned, re.IGNORECASE):
            return False
        return True
    # Allow "Ingat ya, aku pernah ..." / "Diingat ya, besok kita lanjut ..." ONLY when followed by a substantive clause
    if _VAGUE_INGAT_YA_ONLY_RE.search(cleaned):
        if len(cleaned.split()) >= 6 and (
            _FIRST_PERSON_SUBSTANTIVE_NARRATIVE_RE.search(cleaned)
            or re.search(r"\b(?:lanjut(?:kan|in)?|bahas\s+lagi|memori|memory|sesi\s+(?:berikutnya|selanjutnya))\b", cleaned, re.IGNORECASE)
        ):
            return True
    return False


def detect_explicit_memory_save_intent(text: str) -> bool:
    """Return True when the user explicitly requests saving facts, info, or stories to memory."""
    return detect_explicit_story_save_intent(text)


def detect_explicit_story_forget_intent(text: str) -> Optional[str]:
    """Return target topic/hint string if the user asks to forget/delete a saved story."""
    m = _EXPLICIT_STORY_FORGET_RE.search((text or "").strip())
    if not m:
        return None
    hint = _clean_phrase(m.group(1) or "", max_len=80)
    return hint if hint else "__latest__"


_EPISODE_TOPIC_RULES: tuple[tuple[str, re.Pattern[str], str, bool], ...] = (
    (
        "personal_self_doubt",
        re.compile(
            r"\b(?:ragu(?:\s+sama|\s+dengan|\s+terhadap)?|meragukan\s+diri|keraguan|kurang\s+percaya\s+diri"
            r"|tidak\s+(?:percaya\s+diri|yakin\s+(?:sama|dengan)\s+(?:kemampuan|diri))|merasa\s+tidak\s+(?:cukup|mampu|layak)"
            r"|imposter|self[\s-]?doubt)\b",
            re.IGNORECASE,
        ),
        "high",
        False,
    ),
    (
        "relationship_conflict",
        re.compile(
            r"\b(?:debat|bertengkar|berantem|cekcok|selisih\s+paham|marahan|salah\s+paham|putus|ditinggal|masalah\s+sama|kecewa\s+sama)\b",
            re.IGNORECASE,
        ),
        "high",
        True,
    ),
    (
        "academic_challenge",
        re.compile(
            r"\b(?:presentasi(?:ku)?\s+(?:gagal|berantakan|kurang\s+bagus)|tugas\s+(?:susah|berat|numpuk)|revisi\s+(?:skripsi|tugas|dosen)|ujian\s+(?:susah|berat|gagal)|nilai\s+jelek)\b",
            re.IGNORECASE,
        ),
        "medium",
        False,
    ),
    (
        "work_challenge",
        re.compile(
            r"\b(?:dimarahi\s+atasan|ditegur|proyek\s+(?:macet|gagal|molor)|beban\s+kerja|deadline\s+(?:ketat|mepet|kantor)|rencana\s+kerja|resign)\b",
            re.IGNORECASE,
        ),
        "medium",
        False,
    ),
    (
        "achievement",
        re.compile(
            r"\b(?:berhasil|lolos|diterima|lulus\s+(?:sidang|ujian|seleksi)|juara|menang\s+lomba|selesai\s+skripsi|akhirnya\s+kelar|dapet\s+nilai\s+A)\b",
            re.IGNORECASE,
        ),
        "medium",
        False,
    ),
    (
        "family_event",
        re.compile(
            r"\b(?:acara\s+keluarga|orang\s+tua(?:ku)?|ibu(?:ku)?\s+\w+|ayah(?:ku)?\s+\w+|pulang\s+kampung|mudik)\b",
            re.IGNORECASE,
        ),
        "medium",
        False,
    ),
    (
        "personal_decision",
        re.compile(
            r"\b(?:bingung\s+(?:milih|memilih|ambil\s+keputusan)|dilema|keputusan\s+besar|berencana\s+pindah|rencana\s+masa\s+depan)\b",
            re.IGNORECASE,
        ),
        "medium",
        False,
    ),
    (
        "personal_reflection",
        re.compile(
            r"\b(?:pengalaman\s+pribadi|hal\s+yang\s+mengganjal|beban\s+pikiran|cerita\s+penting|masalah\s+pribadi)\b",
            re.IGNORECASE,
        ),
        "medium",
        False,
    ),
)

_EXPLICIT_FEELING_WORDS_RE = re.compile(
    r"\b(kecewa|kesal|kesel|marah|sedih|bingung|capek|lelah|khawatir|terbebani|kewalahan|lega|senang|bangga|bersyukur|malu|gugup)\b",
    re.IGNORECASE,
)

_LISTENING_MODE_CUE_RE = re.compile(
    r"\b(?:cuma\s+(?:mau|pengen|ingin)\s+(?:cerita|curhat|didengerin|didengarkan)|jangan\s+kasih\s+saran|belum\s+butuh\s+solusi)\b",
    re.IGNORECASE,
)

_ADVICE_MODE_CUE_RE = re.compile(
    r"\b(?:minta\s+(?:saran|solusi|pendapat)|menurutmu\s+gimana|apa\s+yang\s+harus\s+(?:aku|saya)\s+lakukan|kasih\s+solusi)\b",
    re.IGNORECASE,
)

_ROUTINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:setiap|tiap)\s+(pagi|siang|sore|malam|hari|minggu|akhir\s+pekan|senin|selasa|rabu|kamis|jumat|sabtu)\s+"
        r"(?:aku|saya)\s+(?:biasanya\s+|selalu\s+|sering\s+)?([^,.!?]{4,100})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:rutinitas(?:ku|\s+saya)|kebiasaan(?:ku|\s+saya))\s+(?:adalah|yaitu)?\s*([^,.!?]{4,100})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:every\s+(?:morning|evening|night|day|week))\s+i\s+(?:usually\s+|always\s+)?([^,.!?]{4,100})",
        re.IGNORECASE,
    ),
)

_TEMPORARY_COMMITMENT_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (
        re.compile(
            r"\b(besok|tomorrow)\s+(?:aku|saya|i)\s+(?:ada|punya|harus|mau|akan|have)\s+([^,.!?]{4,110})",
            re.IGNORECASE,
        ),
        2,
    ),
    (
        re.compile(
            r"\b(?:aku|saya)\s+(?:ada|punya|harus\s+menyelesaikan)\s+"
            r"((?:deadline|rapat|meeting|presentasi|ujian|wawancara|interview|tugas)[^,.!?]{0,95})\s+"
            r"(besok|hari\s+ini|lusa|minggu\s+ini|pekan\s+ini)\b",
            re.IGNORECASE,
        ),
        5,
    ),
    (
        re.compile(
            r"\b(minggu\s+ini|pekan\s+ini|this\s+week)\s+(?:aku|saya|i)\s+(?:ada|punya|harus|fokus|need\s+to)\s+([^,.!?]{4,110})",
            re.IGNORECASE,
        ),
        7,
    ),
    (
        re.compile(
            r"\b(hari\s+ini|today)\s+(?:aku|saya|i)\s+(?:harus|perlu|mau|akan)\s+"
            r"((?:menyelesaikan|kerjakan|kumpulkan|presentasi|rapat|meeting|finish|submit)[^,.!?]{2,100})",
            re.IGNORECASE,
        ),
        2,
    ),
)

_NAME_BLACKLIST: frozenset[str] = frozenset(
    {
        "sedang", "lagi", "merasa", "capek", "lelah", "sedih", "senang",
        "sibuk", "bingung", "stres", "cemas", "disini", "sini", "aku",
        "saya", "kamu", "cassandra", "tidak", "bukan", "ingin", "mau",
        "punya", "ada", "bisa", "harus", "belum", "sudah", "udah", "tired", "sad",
        "happy", "busy", "working", "here", "mahasiswa", "mahasiswi",
        "pelajar", "pekerja", "karyawan", "teman", "temanku", "sahabat",
        "dokter", "student", "engineer", "developer", "orang", "seorang",
        "siapa", "apa", "mana", "dimana", "kapan", "kenapa", "bagaimana",
        "who", "what", "where", "when", "why", "how", "namamu", "namaku",
        "berbeda", "beda", "sama", "lain", "bukanlah",
        "gue", "gw", "dia", "mereka", "beliau", "pacar", "pacarku",
        "pasangan", "pasanganku", "mantan", "mantanku", "nama", "panggilan",
        "biasa", "sering", "orangnya",
        "muslim", "islam", "kristen", "katolik", "hindu", "buddha", "konghucu",
        "indonesia", "jawa", "sunda", "batak", "minang", "betawi", "bugis", "madura",
        "introvert", "ekstrovert",
        "secara", "detail", "singkat", "ringkas", "jelas", "lengkap", "panjang",
        "tolong", "coba", "boleh", "tentang", "soal", "untuk", "buat", "dengan",
        "yang", "dan", "atau", "tapi", "karena", "kalau", "kalo", "nggak", "gak",
        "ga", "ngga", "sekarang", "tadi", "kemarin", "nanti", "besok", "dong",
        "deh", "aja", "saja", "ya", "yah", "nih", "kok", "sih", "kan",
    }
)

_NAME_LOOKUP_COMMAND_RE = re.compile(
    r"\b(?:jelas(?:kan|in)|sebut(?:kan|in)|cerita(?:kan|in)|kasih\s+tahu|kasih\s+tau"
    r"|beri\s+tahu|rangkum|ringkas|kamu\s+(?:masih\s+)?(?:ingat|inget|tahu|tau))\b",
    re.IGNORECASE,
)


def _clean_extracted_name(raw_group: str, *, max_len: int = 40) -> str:
    cut = re.split(
        r"\b(?:dan|tapi|tetapi|yang|dari|di|aku|saya|bukan|and|but|who|from|in|not)\b",
        raw_group,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    cut = _TRAILING_NAME_PARTICLES_RE.sub("", cut.strip())
    return _clean_phrase(cut, max_len=max_len)


def _is_clean_person_name(name_str: str) -> bool:
    if not name_str or len(name_str) < 2 or not _is_valid_declarative_value(name_str):
        return False
    tokens = [w.lower() for w in name_str.split()]
    if not tokens or tokens[0] in _NAME_BLACKLIST:
        return False
    if "cassandra" in tokens:
        return False
    if any(tok in ("bukan", "namamu", "namaku", "lengkap", "panjang", "panggilan") for tok in tokens):
        return False
    return True


class MemoryExtractor:
    """Extracts structured personal memory candidates from user messages locally.

    Never instantiates a second LLM. An optional ``llm_extract_fn`` callback may
    be supplied to run structured JSON extraction using the existing already-loaded
    local model on the sequential worker thread.
    """

    def __init__(
        self,
        manager: MemoryManager,
        policy: Optional[MemoryPolicy] = None,
        min_confidence: float = 0.65,
        llm_extract_fn: Optional[Callable[[str], str]] = None,
    ) -> None:
        self._manager = manager
        self._policy = policy or manager.policy
        self._min_confidence = max(0.0, min(1.0, float(min_confidence)))
        self._llm_extract_fn = llm_extract_fn
        self.people = PersonExtractor(manager)

    def _active_experience_map(self) -> dict[str, Any]:
        """Return active experience MemoryItem records keyed by memory_key."""
        try:
            items = self._manager.list_memories(
                category=MemoryCategory.EXPERIENCE.value,
                include_expired_sweep=False,
                limit=50,
            )
            return {it.memory_key: it for it in items}
        except Exception:
            return {}

    @staticmethod
    def _has_internship_context(
        text: str,
        recent_user_messages: Sequence[str],
        active_exp: dict[str, Any],
    ) -> bool:
        if _INTERNSHIP_CONTEXT_RE.search(text or ""):
            return True
        if any(k.startswith("experience.internship.") for k in active_exp):
            return True
        for prev in recent_user_messages or ():
            if _INTERNSHIP_CONTEXT_RE.search(prev or ""):
                return True
        return False

    @staticmethod
    def _recover_prior_user_messages(
        user_message: str,
        recent_user_messages: Sequence[str],
    ) -> list[str]:
        """Recover preceding substantive user message(s) when current turn is a back-ref save command."""
        text = (user_message or "").strip()
        if not recent_user_messages:
            return []
        own_story = _STORY_AFTER_COLON_RE.match(text)
        if own_story is not None:
            return []
        meta_stripped = _WS_RE.sub(" ", _META_SAVE_STRIP_RE.sub(" ", text)).strip(_PUNCT_STRIP)
        needs_prior = len(meta_stripped.split()) < 12 or bool(_STORY_BACKREF_RE.search(text))
        if not needs_prior:
            return []
        prior_chunks: list[str] = []
        for prev_msg in reversed(list(recent_user_messages)[-5:]):
            prev_clean = (prev_msg or "").strip()
            if not prev_clean or prev_clean == text:
                continue
            if detect_explicit_story_save_intent(prev_clean):
                continue
            prev_clean = " ".join(
                s for s in re.split(r"(?<=[.!?])\s+|\n+", prev_clean) if not asks_for_a_fact(s)
            ).strip()
            if len(prev_clean.split()) >= 4:
                prior_chunks.append(prev_clean)
            if len(prior_chunks) >= 3:
                break
        prior_chunks.reverse()
        return prior_chunks

    def extract_candidates(
        self,
        user_message: str,
        *,
        source_request_id: Optional[str] = None,
        now_utc: Optional[datetime] = None,
        recent_user_messages: Sequence[str] = (),
    ) -> list[MemoryCandidate]:
        """Extract all structured memory candidates from a single user message (multi-fact)."""
        text = (user_message or "").strip()
        if len(text) < 4:
            return []

        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        candidates: list[MemoryCandidate] = []
        seen_keys: set[tuple[str, str]] = set()
        own_names = self._manager.active_profile.known_names
        known_names = self._known_people_names()
        active_exp = self._active_experience_map()
        has_internship_ctx = self._has_internship_context(text, recent_user_messages, active_exp)
        previous_subject: Optional[ClauseSubject] = None
        attribution: Optional[str] = None

        def _add(cand: MemoryCandidate, *, replace_if_richer: bool = False) -> None:
            # "Cici mengambil jurusan Psikologi" is not a fact about the person speaking
            about_other = previous_subject is not None and not previous_subject.is_speaker
            if about_other and cand.category != MemoryCategory.TEMPORARY_CONTEXT.value:
                return
            cand = replace(cand, attribution=attribution)
            sig = (cand.category, cand.memory_key)
            if sig not in seen_keys:
                seen_keys.add(sig)
                candidates.append(cand)
            elif replace_if_richer:
                for idx, prev in enumerate(candidates):
                    if (prev.category, prev.memory_key) == sig:
                        merged_detail = cand.detail or prev.detail or (
                            prev.memory_value if prev.memory_value.lower() != cand.memory_value.lower() else None
                        )
                        candidates[idx] = replace(cand, detail=merged_detail)
                        break

        utterance_has_first_person = bool(_FIRST_PERSON_UTTERANCE_RE.search(text))

        explicit_preferred_seen = False

        for clause, is_question in (
            (part, is_question)
            for sentence, is_question in _split_clauses_with_question_flag(text)
            for part in split_by_subject(sentence)
        ):
            # Never extract declarative facts from direct questions or imperative lookup/summary requests
            # (e.g. "aku kuliah di mana?", "Tolong jelaskan nama lengkapku, kampusku, dan jurusanku secara singkat ya.")
            if is_question or _NAME_LOOKUP_COMMAND_RE.search(clause):
                continue
            previous_subject = find_clause_subject(
                clause, speaker_names=own_names, known_names=known_names, previous=previous_subject
            )
            attribution = self._attribute(
                clause, now_dt, known_names, default_subject=previous_subject is None
            ).to_json()

            # 1A. Profile — Full Legal Name (stored separately; NEVER used as default greeting name)
            if not _IDENTITY_NEGATION_RE.search(clause):
                for pat in _FULL_NAME_PATTERNS:
                    m = pat.search(clause)
                    if m:
                        full_name = _clean_extracted_name(m.group(1), max_len=90)
                        if _is_clean_person_name(full_name) and len(full_name.split()) >= 2:
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.PROFILE.value,
                                    memory_key="profile.full_name",
                                    memory_value=full_name,
                                    confidence=0.95,
                                    importance=0.88,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            break

                # 1B. Profile — Preferred Addressing Name ("panggil aku Aris", "sekarang panggil aku Bang Aris ya")
                for pat in _PREFERRED_NAME_PATTERNS:
                    m = pat.search(clause)
                    if m:
                        pref_name = _clean_extracted_name(m.group(1), max_len=50)
                        if _is_clean_person_name(pref_name):
                            explicit_preferred_seen = True
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.PROFILE.value,
                                    memory_key="profile.preferred_name",
                                    memory_value=pref_name,
                                    confidence=0.96,
                                    importance=0.95,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.PROFILE.value,
                                    memory_key="profile.name",
                                    memory_value=pref_name,
                                    confidence=0.94,
                                    importance=0.90,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            break

                # 1C. Profile — General Name ("kenalan dulu dong aku Aris", "namaku Aris")
                if not explicit_preferred_seen:
                    for pat in _NAME_PATTERNS:
                        m = pat.search(clause)
                        if m:
                            raw_name = _clean_extracted_name(m.group(1), max_len=80)
                            if _is_clean_person_name(raw_name):
                                word_cnt = len(raw_name.split())
                                if word_cnt >= 3:
                                    # Treat 3+ word name as full_name only — never auto-greet with legal full name
                                    _add(
                                        MemoryCandidate(
                                            category=MemoryCategory.PROFILE.value,
                                            memory_key="profile.full_name",
                                            memory_value=raw_name,
                                            confidence=0.92,
                                            importance=0.86,
                                            source_request_id=source_request_id,
                                            extraction_method="rule_structured",
                                            source_utterance=text,
                                        )
                                    )
                                else:
                                    _add(
                                        MemoryCandidate(
                                            category=MemoryCategory.PROFILE.value,
                                            memory_key="profile.name",
                                            memory_value=raw_name,
                                            confidence=0.92,
                                            importance=0.85,
                                            source_request_id=source_request_id,
                                            extraction_method="rule_structured",
                                            source_utterance=text,
                                        )
                                    )
                                break

            # 2. Profile — General city/region location (NEVER saves street addresses in plaintext!)
            if not _STREET_ADDRESS_GUARD_RE.search(clause):
                for pat in _LOCATION_PATTERNS:
                    m = pat.search(clause)
                    if m:
                        loc = _clean_phrase(m.group(1), max_len=60)
                        if (
                            len(loc) >= 3
                            and _is_valid_declarative_value(loc)
                            and not _STREET_ADDRESS_GUARD_RE.search(loc)
                        ):
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.PROFILE.value,
                                    memory_key="profile.location",
                                    memory_value=loc,
                                    confidence=0.85,
                                    importance=0.60,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            break

            # 2B. Profile — Hobbies
            for pat in _HOBBY_PATTERNS:
                m = pat.search(clause)
                if m:
                    hobby = _clean_phrase(m.group(1), max_len=90)
                    if len(hobby) >= 3 and _is_valid_declarative_value(hobby):
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.PROFILE.value,
                                memory_key="profile.hobbies",
                                memory_value=hobby,
                                confidence=0.85,
                                importance=0.70,
                                source_request_id=source_request_id,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        break

            # 2C. Profile — Date of Birth (ISO YYYY-MM-DD) & Yearless Birthday (--MM-DD)
            # Strictly speaker-owned; NEVER stores static derived age or guesses a missing year.
            if not (previous_subject is not None and not previous_subject.is_speaker):
                for pat in _BIRTH_DATE_PATTERNS:
                    m = pat.search(clause)
                    if m:
                        raw_date = _clean_phrase(m.group(1), max_len=48)
                        parsed_dob = parse_birth_date(
                            raw_date,
                            reference_date=now_dt.date(),
                            allow_without_year=True,
                        )
                        if parsed_dob is not None:
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.PROFILE.value,
                                    memory_key=parsed_dob.memory_key,
                                    memory_value=parsed_dob.iso_value,
                                    detail=parsed_dob.display_id,
                                    confidence=0.95 if parsed_dob.has_year else 0.92,
                                    importance=0.88 if parsed_dob.has_year else 0.78,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            break

            # 3. Education — structured major + institution extraction
            has_major_in_clause = False
            has_inst_in_clause = False
            clause_third_person = bool(_THIRD_PERSON_SUBJECT_RE.search(clause)) or (
                previous_subject is not None and not previous_subject.is_speaker
            )
            speaker_subject_active = utterance_has_first_person or bool(
                previous_subject is not None and previous_subject.is_speaker
            )
            edu_clause = clause
            if previous_subject is not None and previous_subject.is_speaker and own_names:
                for own_name in sorted(own_names, key=len, reverse=True):
                    clean_own = (own_name or "").strip()
                    if not clean_own:
                        continue
                    self_match = re.match(
                        rf"^(?P<lead>(?:(?:eh|oh|ya|iya|jadi|terus|trus|nah|btw|dan|tapi|tetapi|namun|sedangkan|sementara|soalnya|karena|kalau|kalo|sebenarnya|sekarang)[\s,]+)*)"
                        rf"{re.escape(clean_own)}(?=\s)",
                        clause,
                        re.IGNORECASE,
                    )
                    if self_match:
                        edu_clause = f"{self_match.group('lead')}aku{clause[self_match.end():]}"
                        break

            if not clause_third_person:
                for pat in _EDUCATION_MAJOR_INSTITUTION_PATTERNS:
                    m = pat.search(edu_clause)
                    if m:
                        major_val = _format_major_label(m.group(1))
                        inst_val = _clean_phrase(m.group(2), max_len=80)
                        if len(major_val) >= 3 and _is_valid_declarative_value(major_val):
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.EDUCATION.value,
                                    memory_key="education.major",
                                    memory_value=major_val,
                                    confidence=0.88,
                                    importance=0.76,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            has_major_in_clause = True
                        if len(inst_val) >= 2 and _is_valid_declarative_value(inst_val):
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.EDUCATION.value,
                                    memory_key="education.institution",
                                    memory_value=inst_val,
                                    confidence=0.88,
                                    importance=0.78,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            has_inst_in_clause = True
                        if has_major_in_clause or has_inst_in_clause:
                            break

                # Independently extract institution AND major so combined sentences like
                # "aku kuliah di UDINUS dan mengambil program studi Teknik Informatika"
                # capture BOTH education.institution AND education.major cleanly!
                if not has_inst_in_clause:
                    for pat in _EDUCATION_INSTITUTION_ONLY_PATTERNS:
                        m = pat.search(edu_clause)
                        if m:
                            inst_val = _clean_phrase(m.group(1), max_len=80)
                            if len(inst_val) >= 2 and _is_valid_declarative_value(inst_val):
                                _add(
                                    MemoryCandidate(
                                        category=MemoryCategory.EDUCATION.value,
                                        memory_key="education.institution",
                                        memory_value=inst_val,
                                        confidence=0.86,
                                        importance=0.76,
                                        source_request_id=source_request_id,
                                        extraction_method="rule_structured",
                                        source_utterance=text,
                                    )
                                )
                                has_inst_in_clause = True
                                break

                if not has_major_in_clause and speaker_subject_active:
                    for pat in _EDUCATION_MAJOR_ONLY_PATTERNS:
                        m = pat.search(edu_clause)
                        if m:
                            major_val = _format_major_label(m.group(1))
                            first_tok = major_val.split()[0].lower() if major_val.split() else ""
                            if (
                                len(major_val) >= 3
                                and first_tok not in _NAME_BLACKLIST
                                and _is_valid_declarative_value(major_val)
                            ):
                                _add(
                                    MemoryCandidate(
                                        category=MemoryCategory.EDUCATION.value,
                                        memory_key="education.major",
                                        memory_value=major_val,
                                        confidence=0.86,
                                        importance=0.75,
                                        source_request_id=source_request_id,
                                        extraction_method="rule_structured",
                                        source_utterance=text,
                                    )
                                )
                                has_major_in_clause = True
                                break

                if not has_major_in_clause and not has_inst_in_clause:
                    for pat in _EDUCATION_PATTERNS:
                        m = pat.search(edu_clause)
                        if m:
                            edu = _clean_phrase(m.group(1), max_len=120)
                            if len(edu) >= 3 and _is_valid_declarative_value(edu):
                                _add(
                                    MemoryCandidate(
                                        category=MemoryCategory.EDUCATION.value,
                                        memory_key="education.current",
                                        memory_value=edu,
                                        confidence=0.84,
                                        importance=0.72,
                                        source_request_id=source_request_id,
                                        extraction_method="rule_structured",
                                        source_utterance=text,
                                    )
                                )
                                break

                # 3B. Education — Current Semester ("aku udah semester 5", "sekarang sudah semester 6")
                for pat in _EDUCATION_SEMESTER_PATTERNS:
                    m = pat.search(edu_clause)
                    if m:
                        raw_sem = (
                            m.group("sem")
                            if "sem" in m.groupdict() and m.group("sem")
                            else (m.group("sem1") or m.group("sem2") or "")
                        )
                        sem_label = _parse_semester_label(raw_sem)
                        if sem_label:
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.EDUCATION.value,
                                    memory_key="education.current_semester",
                                    memory_value=sem_label,
                                    confidence=0.90,
                                    importance=0.80,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            break

            # 3C. Experience — Internship / Campus Programs, Roles, and Responsibilities
            clause_captured_exp_resp = False
            if not clause_third_person:
                named_internship_matched = False
                for pat in _EXPERIENCE_INTERNSHIP_NAMED_PATTERNS:
                    m = pat.search(clause)
                    if m:
                        prog_name = _clean_phrase(m.group("name"), max_len=80)
                        raw_kind = _clean_phrase(m.group("kind"), max_len=80)
                        kind_clean = re.sub(r"^program\s+", "", raw_kind, flags=re.IGNORECASE).strip()
                        detail_lbl = _capitalize_first(kind_clean or "Program magang")
                        if len(prog_name) >= 2 and _is_valid_declarative_value(prog_name):
                            has_internship_ctx = True
                            named_internship_matched = True
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.EXPERIENCE.value,
                                    memory_key="experience.internship.program",
                                    memory_value=prog_name,
                                    detail=detail_lbl,
                                    confidence=0.91,
                                    importance=0.85,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                ),
                                replace_if_richer=True,
                            )
                            break

                if not named_internship_matched:
                    for pat in _EXPERIENCE_INTERNSHIP_UNNAMED_PATTERNS:
                        m = pat.search(clause)
                        if m:
                            kind_lbl = _capitalize_first(_clean_phrase(m.group("kind"), max_len=80))
                            if len(kind_lbl) >= 4 and _is_valid_declarative_value(kind_lbl):
                                has_internship_ctx = True
                                _add(
                                    MemoryCandidate(
                                        category=MemoryCategory.EXPERIENCE.value,
                                        memory_key="experience.internship.program",
                                        memory_value=kind_lbl,
                                        detail=kind_lbl,
                                        confidence=0.86,
                                        importance=0.80,
                                        source_request_id=source_request_id,
                                        extraction_method="rule_structured",
                                        source_utterance=text,
                                    )
                                )
                                break

                if not named_internship_matched and has_internship_ctx:
                    for pat in _EXPERIENCE_PROGRAM_FOLLOWUP_NAME_PATTERNS:
                        m = pat.search(clause)
                        if m:
                            prog_name = _clean_phrase(m.group("name"), max_len=80)
                            if len(prog_name) >= 2 and _is_valid_declarative_value(prog_name):
                                prev_prog = active_exp.get("experience.internship.program")
                                inherited_detail: Optional[str] = None
                                if prev_prog is not None:
                                    inherited_detail = prev_prog.detail or (
                                        prev_prog.memory_value
                                        if prev_prog.memory_value.strip().lower() != prog_name.lower()
                                        else None
                                    )
                                _add(
                                    MemoryCandidate(
                                        category=MemoryCategory.EXPERIENCE.value,
                                        memory_key="experience.internship.program",
                                        memory_value=prog_name,
                                        detail=inherited_detail,
                                        confidence=0.90,
                                        importance=0.85,
                                        source_request_id=source_request_id,
                                        extraction_method="rule_structured",
                                        source_utterance=text,
                                    ),
                                    replace_if_richer=True,
                                )
                                break

                for pat in _EXPERIENCE_ORG_PATTERNS:
                    m = pat.search(clause)
                    if m:
                        org_name = _clean_phrase(m.group("name"), max_len=80)
                        org_kind = _capitalize_first(_clean_phrase(m.group("kind"), max_len=40))
                        if len(org_name) >= 2 and _is_valid_declarative_value(org_name):
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.EXPERIENCE.value,
                                    memory_key="experience.organization.program",
                                    memory_value=org_name,
                                    detail=org_kind,
                                    confidence=0.86,
                                    importance=0.78,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            break

                role_extracted: Optional[str] = None
                for pat in _EXPERIENCE_ROLE_PATTERNS:
                    m = pat.search(clause)
                    if m:
                        role_raw = _clean_phrase(m.group("role"), max_len=90)
                        if (
                            len(role_raw) >= 3
                            and _is_valid_declarative_value(role_raw)
                            and _EXPERIENCE_ROLE_NOUN_RE.search(role_raw)
                        ):
                            role_norm = re.sub(
                                r"^(?:asistensi|assis+tensi)\b", "asisten", role_raw, flags=re.IGNORECASE
                            )
                            role_extracted = _capitalize_first(role_norm)
                            role_key = (
                                "experience.internship.role"
                                if has_internship_ctx
                                else "experience.role"
                            )
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.EXPERIENCE.value,
                                    memory_key=role_key,
                                    memory_value=role_extracted,
                                    confidence=0.90,
                                    importance=0.82,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            break

                resp_key = (
                    "experience.internship.responsibilities"
                    if has_internship_ctx
                    else "experience.responsibilities"
                )
                comb_m = _EXPERIENCE_COMBINED_RESP_RE.search(clause)
                if comb_m and (role_extracted is not None or has_internship_ctx):
                    act_raw = _normalize_projek_spelling(_clean_phrase(comb_m.group("act"), max_len=160))
                    if len(act_raw) >= 5 and _is_valid_declarative_value(act_raw):
                        resp_val = _capitalize_first(act_raw)
                        if role_extracted:
                            asst_m = _EXPERIENCE_ASISTEN_VERB_RE.match(role_extracted)
                            if asst_m:
                                verb = asst_m.group("verb").strip().lower()
                                target = asst_m.group("target").strip()
                                act_lower = act_raw[0].lower() + act_raw[1:]
                                resp_val = f"Membantu {target} {verb} dan {act_lower}"
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.EXPERIENCE.value,
                                memory_key=resp_key,
                                memory_value=resp_val[:220],
                                confidence=0.89,
                                importance=0.82,
                                source_request_id=source_request_id,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        clause_captured_exp_resp = True

                if not clause_captured_exp_resp:
                    for pat in _EXPERIENCE_EXPLICIT_RESP_PATTERNS:
                        m = pat.search(clause)
                        if m:
                            act_raw = _normalize_projek_spelling(_clean_phrase(m.group("act"), max_len=160))
                            if len(act_raw) >= 5 and _is_valid_declarative_value(act_raw):
                                _add(
                                    MemoryCandidate(
                                        category=MemoryCategory.EXPERIENCE.value,
                                        memory_key=resp_key,
                                        memory_value=_capitalize_first(act_raw)[:220],
                                        confidence=0.88,
                                        importance=0.80,
                                        source_request_id=source_request_id,
                                        extraction_method="rule_structured",
                                        source_utterance=text,
                                    )
                                )
                                clause_captured_exp_resp = True
                                break

                if not clause_captured_exp_resp and has_internship_ctx:
                    inc_m = _EXPERIENCE_INCREMENTAL_RESP_RE.search(clause)
                    if inc_m:
                        act_raw = _normalize_projek_spelling(_clean_phrase(inc_m.group("act"), max_len=160))
                        if len(act_raw) >= 5 and _is_valid_declarative_value(act_raw):
                            existing_resp = active_exp.get(resp_key)
                            new_piece = _capitalize_first(act_raw)
                            if existing_resp is not None and existing_resp.memory_value.strip():
                                old_val = existing_resp.memory_value.strip()
                                if act_raw.lower() in old_val.lower():
                                    merged_resp = old_val
                                else:
                                    piece_lower = act_raw[0].lower() + act_raw[1:]
                                    merged_resp = f"{old_val}; {piece_lower}"[:220]
                            else:
                                merged_resp = new_piece[:220]
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.EXPERIENCE.value,
                                    memory_key=resp_key,
                                    memory_value=merged_resp,
                                    confidence=0.88,
                                    importance=0.81,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            clause_captured_exp_resp = True

            # 4. Work
            for pat in _WORK_PATTERNS:
                m = pat.search(clause)
                if m:
                    work = _clean_phrase(m.group(1), max_len=120)
                    if len(work) >= 3:
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.WORK.value,
                                memory_key="work.role",
                                memory_value=work,
                                confidence=0.86,
                                importance=0.76,
                                source_request_id=source_request_id,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        break

            # 5. Ongoing Projects (skip if this clause was already captured as internship responsibility)
            if not clause_captured_exp_resp:
                for pat in _PROJECT_PATTERNS:
                    m = pat.search(clause)
                    if m:
                        proj = _clean_phrase(m.group(1), max_len=140)
                        if len(proj) >= 4:
                            _add(
                                MemoryCandidate(
                                    category=MemoryCategory.PROJECT.value,
                                    memory_key=_slug_key("project", proj),
                                    memory_value=proj,
                                    confidence=0.86,
                                    importance=0.82,
                                    source_request_id=source_request_id,
                                    extraction_method="rule_structured",
                                    source_utterance=text,
                                )
                            )
                            break

            # 6. Goals
            for pat in _GOAL_PATTERNS:
                m = pat.search(clause)
                if m:
                    goal = _clean_phrase(m.group(1), max_len=140)
                    if len(goal) >= 5:
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.GOAL.value,
                                memory_key=_slug_key("goal", goal),
                                memory_value=goal,
                                confidence=0.82,
                                importance=0.80,
                                source_request_id=source_request_id,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        break

            # 7. Routines
            for pat in _ROUTINE_PATTERNS:
                m = pat.search(clause)
                if m:
                    if m.lastindex and m.lastindex >= 2:
                        time_hint = _clean_phrase(m.group(1), max_len=24)
                        activity = _clean_phrase(m.group(2), max_len=110)
                        routine_val = f"Setiap {time_hint}: {activity}"
                    else:
                        routine_val = _clean_phrase(m.group(1), max_len=120)
                    if len(routine_val) >= 6:
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.ROUTINE.value,
                                memory_key=_slug_key("routine", routine_val),
                                memory_value=routine_val,
                                confidence=0.80,
                                importance=0.65,
                                source_request_id=source_request_id,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        break

            # 8. Temporary context / commitments with explicit expiration
            for pat, default_days in _TEMPORARY_COMMITMENT_PATTERNS:
                m = pat.search(clause)
                if m:
                    if m.lastindex and m.lastindex >= 2:
                        part1 = _clean_phrase(m.group(1), max_len=90)
                        part2 = _clean_phrase(m.group(2), max_len=100)
                        temp_val = f"{part1}: {part2}"
                    else:
                        temp_val = _clean_phrase(m.group(1), max_len=120)
                    if len(temp_val) >= 6:
                        configured_days = self._manager.get_temp_expiry_days()
                        effective_days = min(configured_days, default_days)
                        exp_iso = (now_dt + timedelta(days=effective_days)).isoformat(
                            timespec="microseconds"
                        )
                        _add(
                            MemoryCandidate(
                                category=MemoryCategory.TEMPORARY_CONTEXT.value,
                                memory_key=_slug_key("temp", temp_val),
                                memory_value=temp_val,
                                confidence=0.80,
                                importance=0.74,
                                source_request_id=source_request_id,
                                expires_at=exp_iso,
                                extraction_method="rule_structured",
                                source_utterance=text,
                            )
                        )
                        break

        candidates += self._preference_candidates(text, source_request_id, now_dt, known_names)

        # Optional local LLM-assisted structured extraction (same sequential model only).
        # Runs as an additive multi-fact complement rather than stopping if regex found 1 item.
        if self._llm_extract_fn is not None:
            llm_cands = self._extract_via_optional_llm(
                text, source_request_id=source_request_id, now_dt=now_dt
            )
            for cand in llm_cands:
                _add(cand)

        return candidates

    def _preference_candidates(
        self, text: str, source_request_id: Optional[str], now_dt: datetime, known_names: Sequence[str]
    ) -> list[MemoryCandidate]:
        """Lasting wishes about CASSANDRA's way of talking, and topics the speaker likes or avoids."""
        people = name_tokens(*known_names)
        statements = [
            statement
            for statement in read_style_statements(text, lasting_only=True)
            # "Aku tertarik sama Rina" is about a person, not a topic
            if statement.key not in (LIKED, AVOIDED) or not name_tokens(statement.value) & people
        ]
        if not statements:
            return []
        attribution = self._attribute(text, now_dt, known_names, default_subject=True)
        if attribution.heard_from is not None:
            return []  # "Cici bilang aku suka ..." is somebody else's claim
        stored = {
            item.memory_key: item.memory_value
            for item in self._manager.list_memories(
                category=MemoryCategory.PREFERENCE.value, include_expired_sweep=False
            )
        }
        return [
            MemoryCandidate(
                category=MemoryCategory.PREFERENCE.value,
                memory_key=key,
                memory_value=value,
                confidence=0.88,
                importance=0.85,
                source_request_id=source_request_id,
                extraction_method="rule_structured",
                source_utterance=text,
                attribution=attribution.to_json(),
            )
            for key, value in values_to_store(statements, stored).items()
        ]

    def _known_people_names(self) -> list[str]:
        return [
            name
            for person in self._manager.longitudinal.list_people(status="active", limit=100)
            for name in person.all_names
        ]

    def _attribute(
        self,
        text: str,
        now_dt: datetime,
        known_names: Sequence[str],
        *,
        default_subject: bool = False,
        people: Sequence[str] = (),
    ) -> StatementAttribution:
        """Provenance stored with a memory. ``people`` were linked to it by other rules."""
        speaker = self._manager.active_speaker
        found = attribute_statement(
            text,
            speaker=speaker.name,
            speaker_id=speaker.profile_id,
            speaker_names=self._manager.active_profile.known_names,
            known_names=known_names,
            said_at=now_dt.isoformat(timespec="seconds"),
            speaker_confidence=speaker.confidence,
        )
        subjects = found.subjects or (
            (speaker.name or "pembicara",) if default_subject and not people else ()
        )
        extra = [p for p in people if not any(name_tokens(p) & name_tokens(s) for s in subjects)]
        return replace(found, subjects=(*subjects, *extra)[:4])

    def _extract_via_optional_llm(
        self,
        user_message: str,
        *,
        source_request_id: Optional[str],
        now_dt: datetime,
    ) -> list[MemoryCandidate]:
        """Parse strict JSON candidates from an optional sequential local LLM hook."""
        if self._llm_extract_fn is None:
            return []
        try:
            raw_json = self._llm_extract_fn(user_message)
        except Exception as exc:
            logger.warning("Optional local LLM memory extraction skipped: %s", exc)
            return []

        if not raw_json or not raw_json.strip():
            return []

        # Extract JSON array/object defensively
        match = re.search(r"(\[.*\]|\{.*\})", raw_json, re.DOTALL)
        if not match:
            return []
        try:
            parsed = json.loads(match.group(1))
        except json.JSONDecodeError:
            return []

        entries = parsed.get("memories", []) if isinstance(parsed, dict) else parsed
        if not isinstance(entries, list):
            return []

        results: list[MemoryCandidate] = []
        msg_lower = user_message.lower()
        for item in entries[:16]:
            if not isinstance(item, dict):
                continue
            cat = str(item.get("category", "")).strip().lower()
            key = str(item.get("memory_key") or item.get("key") or "").strip().lower()
            val = _clean_phrase(
                str(item.get("memory_value") or item.get("value") or ""), max_len=200
            )
            det_raw = item.get("detail")
            detail = _clean_phrase(str(det_raw), max_len=160) if det_raw else None
            try:
                conf = float(item.get("confidence", 0.85))
                imp = float(item.get("importance", 0.70))
            except (TypeError, ValueError):
                continue
            if not val or not key:
                continue

            # Groundedness guard: require at least one content token from value in user_message
            val_tokens = [t for t in re.findall(r"[a-z0-9]{3,}", val.lower())]
            if val_tokens and not any(tok in msg_lower for tok in val_tokens):
                continue

            expires_at: Optional[str] = None
            if cat == MemoryCategory.TEMPORARY_CONTEXT.value:
                days = int(item.get("expiry_days", self._manager.get_temp_expiry_days()))
                days = max(1, min(30, days))
                expires_at = (now_dt + timedelta(days=days)).isoformat(
                    timespec="microseconds"
                )

            results.append(
                MemoryCandidate(
                    category=cat,
                    memory_key=key,
                    memory_value=val,
                    detail=detail,
                    confidence=conf,
                    importance=imp,
                    source_request_id=source_request_id,
                    expires_at=expires_at,
                    extraction_method="local_llm_structured",
                    source_utterance=user_message,
                )
            )
        return results

    def _extract_and_persist_longitudinal(
        self,
        *,
        user_message: str,
        source_request_id: Optional[str],
        now_utc: Optional[datetime],
        recent_user_messages: Sequence[str] = (),
        explicit_story_save: bool = False,
        write_meta: Optional[dict[str, Any]] = None,
        structured_candidates_count: int = 0,
    ) -> tuple[int, int, int, int]:
        """Extract & persist M5.2/M5.3.2 people, episodes, threads, and explicit sensitive records.

        Returns ``(people_saved, episodes_saved, threads_updated, sensitive_saved)``.
        Populates ``write_meta`` (when provided) with verifiable persistence status.
        """
        text = (user_message or "").strip()
        if len(text) < 4:
            return (0, 0, 0, 0)

        store = self._manager.longitudinal
        people_count = 0
        episodes_count = 0
        threads_count = 0
        sensitive_count = 0
        meta = write_meta if write_meta is not None else {}

        # 0. Explicit Story Forget / Delete Intent ("lupakan cerita soal ...")
        forget_hint = detect_explicit_story_forget_intent(text)
        if forget_hint is not None:
            we_id = self._manager.record_write_event(
                state="received",
                intent_type="story_forget",
                target_type="episode",
                source_request_id=source_request_id,
                topic=forget_hint if forget_hint != "__latest__" else "latest_episode",
            )
            try:
                target_ep = None
                if forget_hint != "__latest__":
                    hits = store.search_longitudinal(forget_hint, limit=3)
                    if hits["episodes"]:
                        target_ep = hits["episodes"][0]
                if target_ep is None:
                    active_eps = store.list_episodes(status="active", limit=3)
                    if active_eps:
                        target_ep = active_eps[0]
                if target_ep is not None:
                    self._manager.record_write_event(
                        event_id=we_id,
                        state="saving",
                        intent_type="story_forget",
                        target_type="episode",
                        target_id=target_ep.episode_id,
                        topic=target_ep.topic,
                    )
                    store.delete_episode(target_ep.episode_id)
                    if target_ep.linked_thread_id:
                        try:
                            store.delete_thread(target_ep.linked_thread_id)
                        except Exception:
                            pass
                    self._manager.record_write_event(
                        event_id=we_id,
                        state="committed",
                        intent_type="story_forget",
                        target_type="episode",
                        target_id=target_ep.episode_id,
                        topic=target_ep.topic,
                        reason_code="episode_deleted",
                        reason_detail="Cerita dihapus atas permintaan eksplisit pengguna.",
                    )
                    meta["write_state"] = "committed"
                    meta["write_event_id"] = we_id
                    meta["explicit_save_topic"] = target_ep.topic
                    meta["explicit_save_reason"] = "episode_deleted"
                    return (0, 1, 0, 0)
                else:
                    self._manager.record_write_event(
                        event_id=we_id,
                        state="cancelled",
                        intent_type="story_forget",
                        target_type="episode",
                        reason_code="not_found",
                        reason_detail="Tidak ditemukan cerita tersimpan yang cocok untuk dihapus.",
                    )
                    meta["write_state"] = "cancelled"
                    meta["write_event_id"] = we_id
                    return (0, 0, 0, 0)
            except Exception as exc:
                self._manager.record_write_event(
                    event_id=we_id,
                    state="persistence_failed",
                    intent_type="story_forget",
                    target_type="episode",
                    reason_code=type(exc).__name__,
                    reason_detail=str(exc),
                )
                meta["write_state"] = "persistence_failed"
                meta["write_event_id"] = we_id
                logger.warning("Explicit story forget failed: %s", exc)
                return (0, 0, 0, 0)

        # 1. Explicit-request-only Sensitive Address (NEVER saves casual address mentions!)
        if _EXPLICIT_SAVE_INTENT_RE.search(text):
            for pat in _SENSITIVE_ADDRESS_EXTRACT_PATTERNS:
                m = pat.search(text)
                if m:
                    raw_addr = _clean_phrase(m.group(1), max_len=200)
                    raw_addr = re.sub(
                        r"\s+(?:ya|yah|dong|deh|please|pls)$",
                        "",
                        raw_addr,
                        flags=re.IGNORECASE,
                    ).strip(_PUNCT_STRIP)
                    if len(raw_addr) >= 5:
                        try:
                            store.save_sensitive_record(
                                record_type="home_address",
                                label="Alamat Rumah",
                                plaintext_value=raw_addr,
                                explicit_user_request=True,
                                source_request_id=source_request_id,
                                now_utc=now_utc,
                            )
                            sensitive_count += 1
                        except Exception as exc:
                            logger.info("Sensitive record skipped safely: %s", exc)
                    break

        # 2. People: who they are to the user, and every name they go by
        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        touched_people = self.people.learn(
            text,
            recent_user_messages=recent_user_messages,
            source_request_id=source_request_id,
            now_utc=now_utc,
        )
        people_count = max(len(touched_people), len(self.people.last_written_ids))

        # Resolve existing people mentioned in this message (with multi-turn history!) for episode/thread linking
        linked_people = list(touched_people)
        if not linked_people:
            resolved = store.resolve_person_references(
                text,
                history=[
                    {"role": "user", "content": str(m)}
                    for m in (recent_user_messages or ())
                    if str(m or "").strip() and str(m).strip() != text
                ],
            )
            if resolved.matched_people and not resolved.ambiguous:
                linked_people = list(resolved.matched_people)
        linked_pids = [p.person_id for p in linked_people]
        linked_names = [p.effective_reference for p in linked_people]

        # 3A. Issue / Thread Resolution ("masalah sama Dina sudah selesai, kami sudah baikan")
        if _ISSUE_RESOLVED_RE.search(text):
            ongoing = store.list_threads(status="ongoing", limit=10)
            resolved_any = False
            for th in ongoing:
                if linked_pids and set(linked_pids) & set(th.people_ids):
                    store.mark_thread_resolved(
                        th.thread_id,
                        resolution_note=_clean_phrase(text, max_len=140),
                        resolve_linked_episodes=True,
                    )
                    threads_count += 1
                    resolved_any = True
            if not resolved_any and len(ongoing) == 1:
                store.mark_thread_resolved(
                    ongoing[0].thread_id,
                    resolution_note=_clean_phrase(text, max_len=140),
                    resolve_linked_episodes=True,
                )
                threads_count += 1
            if resolved_any or threads_count > 0:
                return (people_count, episodes_count, threads_count, sensitive_count)

        # 3B. Story Correction ("bukan soal liburan, sebenarnya soal rencana kerja")
        corr_match = _STORY_CORRECTION_RE.search(text)
        if corr_match:
            wrong_part = _clean_phrase(corr_match.group(1) or "", max_len=60)
            corrected_detail = _clean_phrase(
                corr_match.group(2) or corr_match.group(3) or "", max_len=160
            )
            if corrected_detail:
                active_eps = (
                    store.list_episodes(status="active", person_id=linked_pids[0], limit=5)
                    if linked_pids
                    else store.list_episodes(status="active", limit=5)
                )
                target_ep = None
                if wrong_part:
                    for ep in active_eps:
                        if wrong_part.lower() in ep.summary.lower():
                            target_ep = ep
                            break
                if target_ep is None and active_eps:
                    target_ep = active_eps[0]

                if target_ep is not None:
                    updated_summary = target_ep.summary
                    if wrong_part and wrong_part.lower() in updated_summary.lower():
                        updated_summary = re.sub(
                            re.escape(wrong_part),
                            corrected_detail,
                            updated_summary,
                            flags=re.IGNORECASE,
                        )
                    else:
                        updated_summary = f"{updated_summary} (Koreksi pengguna: sebenarnya soal {corrected_detail})"
                    store.update_episode(target_ep.episode_id, summary=updated_summary)
                    episodes_count += 1

                    # Also update matching ongoing thread context
                    ongoing = store.list_threads(status="ongoing", limit=5)
                    for th in ongoing:
                        if (linked_pids and set(linked_pids) & set(th.people_ids)) or th.topic == target_ep.topic:
                            store.upsert_thread(
                                topic=th.topic,
                                title=th.title,
                                last_known_context=updated_summary,
                                people_ids=th.people_ids,
                                already_explained=[f"Koreksi: sebenarnya soal {corrected_detail}"],
                                source_request_id=source_request_id,
                                now_utc=now_utc,
                            )
                            threads_count += 1
                            break
                return (people_count, episodes_count, threads_count, sensitive_count)

        # 3C. Meaningful Episodic Story & Ongoing Thread Extraction (Automatic + High-Priority Explicit Save)
        # Skip pure short questions UNLESS the user explicitly requested saving the story
        stripped_q = text.endswith("?") and len(text.split()) <= 16
        if stripped_q and not explicit_story_save:
            return (people_count, episodes_count, threads_count, sensitive_count)

        # Build the effective story narrative. For explicit save commands ("Simpan cerita ini"),
        # recover the actual story from recent user turns in the same session when the current
        # turn is primarily a meta-instruction.
        story_source_text = text
        continuation_note: Optional[str] = None
        recovered_count = 0
        if explicit_story_save:
            meta_stripped = _WS_RE.sub(" ", _META_SAVE_STRIP_RE.sub(" ", text)).strip(_PUNCT_STRIP)
            own_story = _STORY_AFTER_COLON_RE.match(text)
            if own_story is not None:
                story_source_text = own_story.group("story")
            needs_prior_recovery = own_story is None and (
                len(meta_stripped.split()) < 12 or bool(_STORY_BACKREF_RE.search(text))
            )
            if needs_prior_recovery and recent_user_messages:
                prior_chunks: list[str] = []
                for prev_msg in reversed(list(recent_user_messages)[-5:]):
                    prev_clean = (prev_msg or "").strip()
                    if not prev_clean or prev_clean == text:
                        continue
                    if detect_explicit_story_save_intent(prev_clean):
                        continue
                    prev_clean = " ".join(
                        s for s in re.split(r"(?<=[.!?])\s+|\n+", prev_clean) if not asks_for_a_fact(s)
                    ).strip()
                    if len(prev_clean.split()) >= 4:
                        prior_chunks.append(prev_clean)
                    if len(prior_chunks) >= 3:
                        break
                if prior_chunks:
                    prior_chunks.reverse()
                    recovered_count = len(prior_chunks)
                    story_source_text = " ".join(prior_chunks)
                    if len(meta_stripped.split()) >= 4 and not _STORY_BACKREF_RE.fullmatch(meta_stripped):
                        story_source_text = f"{story_source_text}. {meta_stripped}"
            meta["preceding_user_messages_recovered"] = recovered_count
            continuation_note = "Pengguna meminta menyimpan cerita ini untuk dilanjutkan pada sesi berikutnya."
            # Also extract & link any people introduced or described in recovered prior story turns
            if story_source_text != text:
                touched_people = self.people.learn(
                    story_source_text,
                    recent_user_messages=recent_user_messages,
                    source_request_id=source_request_id,
                    now_utc=now_utc,
                )
                people_count += max(len(touched_people), len(self.people.last_written_ids))
                if touched_people and not linked_people:
                    linked_people = list(touched_people)
                    linked_pids = [p.person_id for p in linked_people]
                    linked_names = [p.effective_reference for p in linked_people]
            if not linked_people and story_source_text != text:
                resolved_prev = store.resolve_person_references(story_source_text)
                if resolved_prev.matched_people and not resolved_prev.ambiguous:
                    linked_people = list(resolved_prev.matched_people)
                    linked_pids = [p.person_id for p in linked_people]
                    linked_names = [p.effective_reference for p in linked_people]

        detected_topic: Optional[str] = None
        importance = "high" if explicit_story_save else "medium"
        sensitive_for_greeting = False

        for topic_name, pat, imp, is_sens in _EPISODE_TOPIC_RULES:
            if pat.search(story_source_text):
                detected_topic = topic_name
                importance = "high" if explicit_story_save else imp
                sensitive_for_greeting = is_sens
                break

        # Who somebody is and what they are called belongs to their profile and makes no story
        told_besides = self.people.without_attributes(story_source_text) if detected_topic is None else ""
        tells_more = not self.people.is_only_about_attributes(story_source_text)

        # If a known person is discussed with substantial narrative (>= 8 words) even without keyword
        if detected_topic is None and linked_people and tells_more and len(story_source_text.split()) >= 8:
            has_story_verb = bool(
                re.search(
                    r"\b(?:kemarin|tadi|barusan|minggu\s+lalu|chat|nelpon|ketemu|bilang|ngajak|minta|cerita|bikin|buat|kepikiran|kangen|kesel|kecewa|senang|bantu)\b",
                    told_besides,
                    re.IGNORECASE,
                )
            )
            if has_story_verb or explicit_story_save:
                detected_topic = "personal_story"
                if any(p.relationship_to_user == "ex_partner" for p in linked_people):
                    sensitive_for_greeting = True

        # Substantive first-person personal narrative (>= 14 words with experience/reflection cue)
        if (
            detected_topic is None
            and tells_more
            and len(story_source_text.split()) >= 14
            and _FIRST_PERSON_SUBSTANTIVE_NARRATIVE_RE.search(told_besides)
        ):
            detected_topic = "personal_story"

        is_story_development = detect_story_development_intent(text)
        # If user reports a new development on an ongoing story without explicit topic keywords,
        # attach to the unambiguous ongoing thread (never merge unrelated topics).
        matching_ongoing_episode = None
        if is_story_development or (explicit_story_save and recovered_count > 0):
            active_eps = (
                store.list_episodes(status="active", person_id=linked_pids[0], limit=5)
                if linked_pids
                else store.list_episodes(status="active", limit=5)
            )
            if detected_topic is not None:
                for cand_ep in active_eps:
                    if cand_ep.topic == detected_topic:
                        matching_ongoing_episode = cand_ep
                        break
            elif is_story_development and len(active_eps) == 1:
                matching_ongoing_episode = active_eps[0]
                detected_topic = matching_ongoing_episode.topic
            elif is_story_development and active_eps:
                # Match via longitudinal search when multiple episodes exist
                dev_hits = store.search_longitudinal(text, limit=2)
                if dev_hits["episodes"]:
                    matching_ongoing_episode = dev_hits["episodes"][0]
                    detected_topic = matching_ongoing_episode.topic

        # High-priority fallback: NEVER silently drop an explicit user save request!
        # However, if structured personal facts WERE extracted cleanly and the request
        # contains no narrative story / continuation cues, avoid creating a redundant
        # generic `personal_story` episode alongside the structured memories.
        if detected_topic is None and explicit_story_save:
            has_narrative_cue = bool(_EXPLICIT_NARRATIVE_STORY_CUE_RE.search(text))
            if has_narrative_cue or (
                structured_candidates_count == 0 and people_count == 0 and sensitive_count == 0
            ):
                detected_topic = "personal_story"

        if detected_topic is not None:
            intent_type = "explicit_story_save" if explicit_story_save else "automatic_extraction"
            we_id = self._manager.record_write_event(
                state="received",
                intent_type=intent_type,
                target_type="episode",
                source_request_id=source_request_id,
                topic=detected_topic,
            )
            self._manager.record_write_event(
                event_id=we_id,
                state="extracting",
                intent_type=intent_type,
                target_type="episode",
                topic=detected_topic,
            )

            # Policy check on recovered story text (hard safety gates always apply!)
            policy_violation = self._policy.contains_sensitive_or_prohibited_content(story_source_text)
            if policy_violation is not None:
                self._manager.record_write_event(
                    event_id=we_id,
                    state="policy_rejected",
                    intent_type=intent_type,
                    target_type="episode",
                    topic=detected_topic,
                    reason_code=policy_violation[0],
                    reason_detail=policy_violation[1],
                )
                meta["write_state"] = "policy_rejected"
                meta["write_event_id"] = we_id
                meta["explicit_save_topic"] = detected_topic
                meta["explicit_save_reason"] = policy_violation[1]
                return (people_count, episodes_count, threads_count, sensitive_count)

            self._manager.record_write_event(
                event_id=we_id,
                state="policy_checked",
                intent_type=intent_type,
                target_type="episode",
                topic=detected_topic,
            )

            feelings_found = list(
                dict.fromkeys(
                    m.group(1).lower() for m in _EXPLICIT_FEELING_WORDS_RE.finditer(story_source_text)
                )
            )
            feelings_str = ", ".join(feelings_found[:3]) if feelings_found else None

            pref_mode = "unspecified"
            if _LISTENING_MODE_CUE_RE.search(story_source_text) or _LISTENING_MODE_CUE_RE.search(text):
                pref_mode = "listening_only"
            elif _ADVICE_MODE_CUE_RE.search(story_source_text) or _ADVICE_MODE_CUE_RE.search(text):
                pref_mode = "seeking_advice"

            from continual_learning.memory.narrative_context import extract_narrative_structure

            narrative = extract_narrative_structure(
                story_source_text,
                people_names=linked_names,
                explicit_feelings=feelings_str,
            )
            concise_summary = narrative.summary
            if len(concise_summary) < 6:
                self._manager.record_write_event(
                    event_id=we_id,
                    state="extraction_failed",
                    intent_type=intent_type,
                    target_type="episode",
                    topic=detected_topic,
                    reason_code="insufficient_story_context",
                    reason_detail="Belum ada isi cerita yang cukup jelas untuk disimpan.",
                )
                meta["write_state"] = "extraction_failed"
                meta["write_event_id"] = we_id
                meta["explicit_save_topic"] = detected_topic
                meta["explicit_save_reason"] = "Belum ada isi cerita yang cukup jelas untuk disimpan."
                return (people_count, episodes_count, threads_count, sensitive_count)

            unresolved_hint = (
                concise_summary
                if (
                    explicit_story_save
                    or detected_topic
                    in (
                        "personal_self_doubt",
                        "relationship_conflict",
                        "academic_challenge",
                        "work_challenge",
                        "personal_decision",
                        "personal_reflection",
                    )
                )
                else None
            )

            self._manager.record_write_event(
                event_id=we_id,
                state="saving",
                intent_type=intent_type,
                target_type="episode",
                topic=detected_topic,
            )

            try:
                if matching_ongoing_episode is not None and (is_story_development or explicit_story_save):
                    # Exact idempotent retry of the same request_id -> do not re-append
                    if source_request_id and matching_ongoing_episode.source_request_id == source_request_id:
                        ep = matching_ongoing_episode
                        ep_action = "duplicate"
                    else:
                        dev_text = (
                            narrative.summary
                            if is_story_development
                            else (
                                narrative.key_facts[-1]
                                if narrative.key_facts
                                else narrative.summary
                            )
                        )
                        ep = store.append_episode_development(
                            matching_ongoing_episode.episode_id,
                            development_text=dev_text,
                            new_facts=narrative.key_facts,
                            new_perspective=narrative.user_perspective,
                            new_feelings=feelings_str,
                            new_unresolved=unresolved_hint,
                            requested_continuation=continuation_note,
                            extraction_provenance=(
                                "explicit_user_save" if explicit_story_save else matching_ongoing_episode.extraction_provenance
                            ),
                            change_type=(
                                "session_development" if is_story_development else "explicit_save_enriched"
                            ),
                            reason=(
                                "Perkembangan baru dilaporkan pengguna."
                                if is_story_development
                                else "Diperkaya lewat permintaan simpan eksplisit."
                            ),
                            source_request_id=source_request_id,
                            now_utc=now_utc,
                        )
                        ep_action = "updated"
                        episodes_count += 1
                else:
                    ep, ep_action = store.record_episode(
                        topic=detected_topic,
                        summary=concise_summary,
                        people_ids=linked_pids,
                        user_stated_feelings=feelings_str,
                        user_intent=(
                            "wants_future_continuation"
                            if explicit_story_save and pref_mode == "unspecified"
                            else (pref_mode if pref_mode != "unspecified" else None)
                        ),
                        unresolved_context=unresolved_hint,
                        importance=importance,
                        source_request_id=source_request_id,
                        confidence=1.0 if explicit_story_save else 0.86,
                        extraction_provenance="explicit_user_save" if explicit_story_save else "automatic",
                        requested_continuation=continuation_note,
                        resolution_state="unresolved" if (explicit_story_save or unresolved_hint) else "active",
                        background_context=narrative.background_context,
                        key_facts=narrative.key_facts,
                        user_perspective=narrative.user_perspective,
                        user_concerns=narrative.user_concerns,
                        already_discussed=narrative.already_discussed,
                        attribution=self._attribute(
                            story_source_text,
                            now_dt,
                            self._known_people_names(),
                            default_subject=True,
                            people=linked_names,
                        ).to_json(),
                        now_utc=now_utc,
                    )
                    if ep_action == "saved":
                        episodes_count += 1

                if linked_names:
                    thread_title = f"Cerita bersama {', '.join(linked_names[:2])}"
                else:
                    topic_titles = {
                        "personal_self_doubt": "Keraguan terhadap diri sendiri",
                        "relationship_conflict": "Situasi hubungan",
                        "academic_challenge": "Tantangan kuliah / tugas",
                        "work_challenge": "Tantangan pekerjaan",
                        "achievement": "Pencapaian terbaru",
                        "family_event": "Cerita keluarga",
                        "personal_decision": "Keputusan pribadi",
                        "personal_reflection": "Refleksi pribadi",
                        "personal_story": "Cerita pribadi penting",
                    }
                    thread_title = topic_titles.get(detected_topic, "Topik percakapan")

                th, _th_action = store.upsert_thread(
                    topic=detected_topic,
                    title=thread_title,
                    last_known_context=concise_summary,
                    people_ids=linked_pids,
                    already_explained=[concise_summary[:180]],
                    user_preference_mode=pref_mode,
                    sensitive_for_greeting=sensitive_for_greeting,
                    source_request_id=source_request_id,
                    now_utc=now_utc,
                )
                threads_count += 1
                store.link_episode_to_thread(ep.episode_id, th.thread_id)

                self._manager.record_write_event(
                    event_id=we_id,
                    state="committed",
                    intent_type=intent_type,
                    target_type="episode",
                    target_id=ep.episode_id,
                    topic=detected_topic,
                    reason_code="committed_duplicate" if ep_action == "duplicate" else "committed",
                    reason_detail=f"Tersimpan ke SQLite (thread: {thread_title}).",
                )
                meta["write_state"] = "committed"
                meta["write_event_id"] = we_id
                meta["explicit_save_committed"] = True
                meta["explicit_save_topic"] = detected_topic
                meta["explicit_save_episode_id"] = ep.episode_id
                meta["explicit_save_thread_id"] = th.thread_id
                meta["explicit_save_summary"] = concise_summary[:180]
                meta["explicit_save_reason"] = f"Tersimpan ke SQLite (topik: {thread_title})."
            except Exception as exc:
                self._manager.record_write_event(
                    event_id=we_id,
                    state="persistence_failed",
                    intent_type=intent_type,
                    target_type="episode",
                    topic=detected_topic,
                    reason_code=type(exc).__name__,
                    reason_detail=str(exc),
                )
                meta["write_state"] = "persistence_failed"
                meta["write_event_id"] = we_id
                meta["explicit_save_committed"] = False
                meta["explicit_save_topic"] = detected_topic
                meta["explicit_save_reason"] = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Episode/thread persistence FAILED (%s): %s",
                    type(exc).__name__,
                    exc,
                )

        return (people_count, episodes_count, threads_count, sensitive_count)

    @staticmethod
    def _is_rule_command(text: str) -> bool:
        try:
            from continual_learning.memory.interaction_rules import (
                extract_interaction_rule_command,
                extract_interaction_rule_delete_command,
            )

            return (
                extract_interaction_rule_command(text) is not None
                or extract_interaction_rule_delete_command(text) is not None
            )
        except Exception:
            return False

    def _speaker_is_unconfirmed(self, text: str) -> bool:
        """The app settles who is talking before a message gets here. Other callers do not, so
        a message that says "aku Cici" must not be stored as the active person's own.
        """
        from core.speaker_identity import names_someone_else

        return self._manager.profile_context.speaker is None and names_someone_else(text, self._manager)

    def learn_people(
        self,
        user_message: str,
        *,
        source_request_id: Optional[str] = None,
        recent_user_messages: Sequence[str] = (),
        keep: bool = True,
        relationships_settled: bool = False,
    ) -> PeopleTold:
        """Take in what a message says about people, before it is answered.

        The reply can then build on it, and nothing rests on the model remembering it.
        ``process_turn`` reads the same message again afterwards, which changes nothing. With
        ``keep=False``, or where this speaker's words are not stored, the result is the same
        but only lasts for this reply.
        """
        text = (user_message or "").strip()
        if (
            self._is_rule_command(text)
            or detect_explicit_story_forget_intent(text) is not None
            or self._policy.contains_sensitive_or_prohibited_content(text) is not None
        ):
            return PeopleTold()
        learned_ids: tuple[str, ...] = ()
        if keep and self._manager.is_auto_memory_enabled() and not self._speaker_is_unconfirmed(text):
            people = [
                brief_of(p)
                for p in self.people.learn(
                    text,
                    recent_user_messages=recent_user_messages,
                    source_request_id=source_request_id,
                    relationships_settled=relationships_settled,
                )
            ]
            learned_ids = self.people.last_written_ids
        else:
            people = self.people.preview(text, recent_user_messages=recent_user_messages)
        return PeopleTold(
            tuple(people),
            bool(people) and self.people.is_only_about_attributes(text),
            learned_ids=learned_ids,
        )

    def _extract_qa_followup(
        self,
        *,
        user_message: str,
        previous_assistant_message: Optional[str],
        recent_user_messages: Sequence[str] = (),
        source_request_id: Optional[str],
        now_dt: datetime,
    ) -> tuple[list[MemoryCandidate], Optional[str]]:
        """Extract a concise owner or known-person fact supplied in direct reply to CASSANDRA's question.

        NEVER extracts from assistant assertions — ONLY inspects the specific sentence(s) in
        ``previous_assistant_message`` that ask for or report missing info, optionally combined
        with the immediately preceding user question when the assistant replied "belum tahu/menyimpan".
        """
        prev_raw = (previous_assistant_message or "").strip()
        reply = (user_message or "").strip()
        if not prev_raw or not reply:
            return [], None

        # Isolate ONLY the sentence(s) in previous_assistant_message that actually ask or state missing info
        # so an earlier declarative remark ("Nama lengkapnya memang Cinta...") NEVER hijacks a later question!
        missing_cue_re = re.compile(
            r"\b(?:belum\s+(?:tahu|tau|menyimpan|punya\s+catatan|ada\s+catatan|ada\s+info)"
            r"|boleh\s+(?:tahu|tau|kasih\s+tahu|ceritakan)|kasih\s+tahu|sebut(?:in|kan)?)\b",
            re.IGNORECASE,
        )
        raw_sents = [s.strip() for s in re.findall(r"[^.!?\n]+[.!?]?", prev_raw) if s.strip()]
        asking_sents = [s for s in raw_sents if s.endswith("?") or missing_cue_re.search(s)]
        if not asking_sents:
            return [], None

        prev_q = " ".join(asking_sents)
        reported_missing = any(missing_cue_re.search(s) for s in asking_sents)

        # User reply must be a concise declarative answer, never a question, refusal, or full multi-fact clause
        if reply.endswith("?") or len(reply) < 2 or len(reply) > 100 or len(reply.split()) > 10:
            return [], None
        if _INTERROGATIVE_VALUE_RE.search(reply):
            return [], None
        if re.search(
            r"\b(?:belum\s+mau|rahasia|jangan(?:\s+simpan)?|nggak\s+tau|gak\s+tau|ga\s+tau|"
            r"tidak\s+tahu|lupa|skip|nanti\s+aja|bukan\s+urusan|nggak\s+usah|ga\s+usah|tidak\s+usah)\b",
            reply,
            re.IGNORECASE,
        ):
            return [], None
        if re.fullmatch(
            r"(?:oke|ok|sip|siap|makasih|terima\s+kasih|halo|hai|hi|iya|ya|nggak|gak|ga|tidak|belum|hmm+)[.!\s]*",
            reply,
            re.IGNORECASE,
        ):
            return [], None

        # If user_message already states declarative person info, let PersonExtractor handle it natively!
        try:
            if self.people.read(reply, recent_user_messages=recent_user_messages):
                return [], None
        except Exception:
            pass

        cleaned_ans = _clean_phrase(reply, max_len=90)
        cleaned_ans = re.sub(
            r"^(?:(?:oh\s+iya|iya|ya|nah|jadi|itu|dia|aku|saya|adalah|yaitu)[\s,:]+)+",
            "",
            cleaned_ans,
            flags=re.IGNORECASE,
        ).strip(_PUNCT_STRIP)
        if len(cleaned_ans) < 2:
            return [], None

        # When assistant said "belum tahu/menyimpan", also consult the immediately preceding user question
        # if needed to identify the exact missing attribute slot.
        prev_user_q = ""
        if reported_missing and recent_user_messages:
            for u_prev in reversed(list(recent_user_messages)[-2:]):
                u_clean = (u_prev or "").strip()
                if u_clean and u_clean != reply:
                    prev_user_q = u_clean
                    break
        slot_context = f"{prev_q} {prev_user_q}".strip()

        asks_full_name = bool(re.search(r"\b(?:nama\s+(?:lengkap|panjang|resmi)|full\s+name)\w*\b", slot_context, re.IGNORECASE))
        asks_institution = bool(
            re.search(r"\b(?:kuliah\s+di\s*mana|di\s*mana\s+.*kuliah|kampus\w*|universitas\w*|institusi\w*)\b", slot_context, re.IGNORECASE)
        )
        asks_major = bool(re.search(r"\b(?:jurusan\w*|prodi\w*|program\s+studi\w*)\b", slot_context, re.IGNORECASE))
        asks_hobby = bool(re.search(r"\bhobi\w*\b", slot_context, re.IGNORECASE))
        asks_location = bool(
            re.search(
                r"\b(?:tinggal\s+di\s*mana|di\s*mana\s+.*tinggal|tempat\s+tinggal\w*|domisili\w*|kota\s+tinggal\w*)\b",
                slot_context,
                re.IGNORECASE,
            )
        )
        asks_work = bool(re.search(r"\b(?:kerja\s+apa|bekerja\s+(?:sebagai\s+)?apa|pekerjaan\w*|profesi\w*)\b", slot_context, re.IGNORECASE))
        asks_birth_date = bool(
            re.search(
                r"\b(?:tanggal\s+lahir\w*|tgl\.?\s+lahir\w*|kapan\s+.*lahir|ulang\s*tahun\w*|ultah\w*|birth\s*date|birthday)\b",
                slot_context,
                re.IGNORECASE,
            )
        )

        if not any((asks_full_name, asks_institution, asks_major, asks_hobby, asks_location, asks_work, asks_birth_date)):
            return [], None

        # Check if previous assistant asking sentence specifically targeted ONE unambiguous known person
        asks_owner_explicitly = bool(
            re.search(
                r"\b(?:nama\s+(?:lengkap|panjang|resmi)mu|nama\s+(?:lengkap|panjang|resmi)\s+kamu|kampusmu|jurusanmu|prodimu|program\s+studimu|"
                r"hobimu|domisilimu|tempat\s+tinggalmu|pekerjaanmu|profesimu|tanggal\s+lahirmu|ulang\s*tahunmu|ultahmu|"
                r"(?:kamu|aku|saya)\s+(?:kuliah|tinggal|kerja|bekerja|lahir|ambil\s+jurusan))\b",
                slot_context,
                re.IGNORECASE,
            )
        )
        target_person = None
        if not asks_owner_explicitly:
            try:
                res_p = self._manager.longitudinal.resolve_person_references(slot_context, history=None)
                if res_p.is_single_entity and res_p.matched_people:
                    target_person = res_p.matched_people[0]
            except Exception:
                target_person = None

        if target_person is not None:
            pref = target_person.effective_reference
            if asks_full_name:
                if re.search(r"\b(?:kuliah|kerja|tinggal|mengambil|ambil|jurusan|prodi|hobi|suka|main)\b", cleaned_ans, re.IGNORECASE):
                    return [], None
                ans = re.sub(r"^(?:nama(?:\s+(?:lengkap|panjang|resmi))?nya\s+(?:adalah\s+)?)", "", cleaned_ans, flags=re.IGNORECASE).strip(_PUNCT_STRIP)
                ans = _clean_extracted_name(ans, max_len=90)
                if _is_clean_person_name(ans) and len(ans.split()) >= 2:
                    return [], f"Nama lengkap {pref} adalah {ans}."
            if asks_institution:
                ans = re.sub(r"^(?:(?:kuliah\s+)?di\s+)", "", cleaned_ans, flags=re.IGNORECASE).strip(_PUNCT_STRIP)
                if len(ans) >= 2 and _is_valid_declarative_value(ans):
                    return [], f"{pref} kuliah di {ans}."
            if asks_major:
                ans = re.sub(r"^(?:(?:mengambil|ambil|ngambil)\s+)?(?:jurusan|prodi|program\s+studi)\s+", "", cleaned_ans, flags=re.IGNORECASE).strip(_PUNCT_STRIP)
                if len(ans) >= 3 and _is_valid_declarative_value(ans):
                    return [], f"{pref} mengambil jurusan {_format_major_label(ans)}."
            if asks_hobby:
                ans = re.sub(r"^(?:hobinya\s+(?:adalah\s+)?)", "", cleaned_ans, flags=re.IGNORECASE).strip(_PUNCT_STRIP)
                if len(ans) >= 3 and _is_valid_declarative_value(ans):
                    return [], f"Hobi {pref} {ans}."
            if asks_birth_date:
                parsed_p = parse_birth_date(cleaned_ans, reference_date=now_dt.date(), allow_without_year=True)
                if parsed_p is not None:
                    return [], f"Tanggal lahir {pref} {parsed_p.display_id}."
            return [], None

        # Owner-directed Q&A answer
        attr_json = self._attribute(reply, now_dt, self._known_people_names(), default_subject=True).to_json()
        owner_cands: list[MemoryCandidate] = []
        if asks_full_name:
            if re.search(r"\b(?:kuliah|kerja|tinggal|mengambil|ambil|jurusan|prodi|hobi|suka|main)\b", cleaned_ans, re.IGNORECASE):
                return [], None
            ans = re.sub(r"^(?:nama\s+(?:lengkap|panjang|resmi)(?:ku|\s+(?:saya|aku))?\s*(?:adalah\s+)?)", "", cleaned_ans, flags=re.IGNORECASE).strip(_PUNCT_STRIP)
            ans = _clean_extracted_name(ans, max_len=90)
            if _is_clean_person_name(ans) and len(ans.split()) >= 2:
                owner_cands.append(
                    MemoryCandidate(
                        category=MemoryCategory.PROFILE.value,
                        memory_key="profile.full_name",
                        memory_value=ans,
                        confidence=0.92,
                        importance=0.88,
                        source_request_id=source_request_id,
                        extraction_method="qa_followup_structured",
                        source_utterance=reply,
                        attribution=attr_json,
                    )
                )
        elif asks_institution:
            ans = re.sub(r"^(?:(?:kuliah\s+)?di\s+)", "", cleaned_ans, flags=re.IGNORECASE).strip(_PUNCT_STRIP)
            if len(ans) >= 2 and _is_valid_declarative_value(ans):
                owner_cands.append(
                    MemoryCandidate(
                        category=MemoryCategory.EDUCATION.value,
                        memory_key="education.institution",
                        memory_value=ans,
                        confidence=0.88,
                        importance=0.76,
                        source_request_id=source_request_id,
                        extraction_method="qa_followup_structured",
                        source_utterance=reply,
                        attribution=attr_json,
                    )
                )
        elif asks_major:
            ans = re.sub(r"^(?:(?:mengambil|ambil|ngambil)\s+)?(?:jurusan|prodi|program\s+studi)\s+", "", cleaned_ans, flags=re.IGNORECASE).strip(_PUNCT_STRIP)
            major_val = _format_major_label(ans)
            if len(major_val) >= 3 and _is_valid_declarative_value(major_val):
                owner_cands.append(
                    MemoryCandidate(
                        category=MemoryCategory.EDUCATION.value,
                        memory_key="education.major",
                        memory_value=major_val,
                        confidence=0.88,
                        importance=0.75,
                        source_request_id=source_request_id,
                        extraction_method="qa_followup_structured",
                        source_utterance=reply,
                        attribution=attr_json,
                    )
                )
        elif asks_hobby:
            ans = re.sub(r"^(?:hobi(?:ku|\s+(?:saya|aku))?\s*(?:adalah\s+)?)", "", cleaned_ans, flags=re.IGNORECASE).strip(_PUNCT_STRIP)
            if len(ans) >= 3 and _is_valid_declarative_value(ans):
                owner_cands.append(
                    MemoryCandidate(
                        category=MemoryCategory.PROFILE.value,
                        memory_key="profile.hobbies",
                        memory_value=ans,
                        confidence=0.86,
                        importance=0.70,
                        source_request_id=source_request_id,
                        extraction_method="qa_followup_structured",
                        source_utterance=reply,
                        attribution=attr_json,
                    )
                )
        elif asks_location and not _STREET_ADDRESS_GUARD_RE.search(cleaned_ans):
            ans = re.sub(r"^(?:(?:tinggal\s+)?di\s+)", "", cleaned_ans, flags=re.IGNORECASE).strip(_PUNCT_STRIP)
            if len(ans) >= 3 and _is_valid_declarative_value(ans) and not _STREET_ADDRESS_GUARD_RE.search(ans):
                owner_cands.append(
                    MemoryCandidate(
                        category=MemoryCategory.PROFILE.value,
                        memory_key="profile.location",
                        memory_value=ans,
                        confidence=0.86,
                        importance=0.62,
                        source_request_id=source_request_id,
                        extraction_method="qa_followup_structured",
                        source_utterance=reply,
                        attribution=attr_json,
                    )
                )
        elif asks_work:
            ans = re.sub(r"^(?:(?:bekerja|kerja)\s+(?:sebagai|jadi)\s+|sebagai\s+)", "", cleaned_ans, flags=re.IGNORECASE).strip(_PUNCT_STRIP)
            if len(ans) >= 3 and _is_valid_declarative_value(ans):
                owner_cands.append(
                    MemoryCandidate(
                        category=MemoryCategory.WORK.value,
                        memory_key="work.role",
                        memory_value=ans,
                        confidence=0.86,
                        importance=0.72,
                        source_request_id=source_request_id,
                        extraction_method="qa_followup_structured",
                        source_utterance=reply,
                        attribution=attr_json,
                    )
                )
        elif asks_birth_date:
            parsed_o = parse_birth_date(cleaned_ans, reference_date=now_dt.date(), allow_without_year=True)
            if parsed_o is not None:
                owner_cands.append(
                    MemoryCandidate(
                        category=MemoryCategory.PROFILE.value,
                        memory_key=parsed_o.memory_key,
                        memory_value=parsed_o.iso_value,
                        detail=parsed_o.display_id,
                        confidence=0.94 if parsed_o.has_year else 0.90,
                        importance=0.88 if parsed_o.has_year else 0.78,
                        source_request_id=source_request_id,
                        extraction_method="qa_followup_structured",
                        source_utterance=reply,
                        attribution=attr_json,
                    )
                )
        return owner_cands, None

    def _resolve_retrospective_explicit_save(
        self,
        *,
        user_message: str,
        recent_user_messages: Sequence[str],
        source_request_id: Optional[str],
        now_utc: Optional[datetime],
    ) -> dict[str, Any]:
        """Search a bounded recent USER message window to resolve an explicit retrospective save.

        Invariants (M-P0.2):
        - Inspects ONLY prior USER statements (never assistant responses or assistant calculations).
        - Preserves original source utterance & speaker/subject attribution.
        - Applies topic/slot hints when specified (e.g. "Simpan tanggal lahir itu ke memori").
        - Detects ambiguity across multiple separate turns containing unrelated candidate facts
          and asks for clarification instead of persisting the wrong fact.
        """
        text = (user_message or "").strip()
        if not recent_user_messages:
            return {"status": "none", "candidates": [], "person_turns": [], "sensitive_address": None, "source_turn": None}

        # Collect topic hints mentioned in the explicit save command
        hinted_keys: set[str] = set()
        for _name, pat, keys in _RETROSPECTIVE_TOPIC_HINTS:
            if pat.search(text):
                hinted_keys.update(keys)

        known_people_names = self._known_people_names()
        hinted_people = [
            nm for nm in known_people_names if nm and re.search(rf"\b{re.escape(nm)}\b", text, re.IGNORECASE)
        ]
        wants_all = bool(_SAVE_ALL_CUE_RE.search(text))

        # Bounded window: up to 6 most recent substantive USER messages (excluding meta-save commands & current text)
        bounded_prior: list[str] = []
        for msg in list(recent_user_messages)[-8:]:
            cleaned_prev = (msg or "").strip()
            if not cleaned_prev or cleaned_prev == text:
                continue
            if detect_explicit_story_save_intent(cleaned_prev):
                continue
            cleaned_decl = " ".join(
                s for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned_prev) if not asks_for_a_fact(s)
            ).strip()
            if cleaned_decl:
                bounded_prior.append(cleaned_decl)
        bounded_prior = bounded_prior[-6:]
        if not bounded_prior:
            return {"status": "none", "candidates": [], "person_turns": [], "sensitive_address": None, "source_turn": None}

        # Extract candidate bundles per prior user turn (keeping original order & context)
        turn_entries: list[dict[str, Any]] = []
        prior_ctx: list[str] = []
        for idx, prev_msg in enumerate(bounded_prior):
            prev_violation = self._policy.contains_sensitive_or_prohibited_content(prev_msg)
            if prev_violation is not None:
                prior_ctx.append(prev_msg)
                continue

            owner_cands = [
                replace(c, extraction_method="explicit_user_save")
                for c in self.extract_candidates(
                    prev_msg,
                    source_request_id=source_request_id,
                    now_utc=now_utc,
                    recent_user_messages=prior_ctx,
                )
            ]

            person_news = [
                n
                for n in self.people.read(prev_msg, recent_user_messages=prior_ctx)
                if getattr(n, "facts", ()) or getattr(n, "is_introduced", False) or getattr(n, "is_news", False)
            ]

            sens_addr: Optional[str] = None
            for pat in _SENSITIVE_ADDRESS_EXTRACT_PATTERNS:
                m_addr = pat.search(prev_msg)
                if m_addr:
                    raw_addr = _clean_phrase(m_addr.group(1), max_len=200)
                    raw_addr = re.sub(
                        r"\s+(?:ya|yah|dong|deh|please|pls)$", "", raw_addr, flags=re.IGNORECASE
                    ).strip(_PUNCT_STRIP)
                    if len(raw_addr) >= 5:
                        sens_addr = raw_addr
                    break

            prior_ctx.append(prev_msg)
            if not owner_cands and not person_news and not sens_addr:
                continue

            labels: list[str] = []
            keys_in_turn: set[str] = set()
            person_names_in_turn: set[str] = set()
            for c in owner_cands:
                keys_in_turn.add(c.memory_key)
                labels.append(_human_describe_candidate(c))
            for pn in person_news:
                pname = str(getattr(pn, "name", "") or "seseorang").strip()
                if pname:
                    person_names_in_turn.add(pname.lower())
                for f in getattr(pn, "facts", ()) or ():
                    fk = getattr(f, "fact_key", "") or ""
                    fv = getattr(f, "fact_value", "") or getattr(f, "text", "")
                    if fk:
                        keys_in_turn.add(fk)
                    disp_fv = format_birth_date_id(fv) if fk in ("profile.birth_date", "profile.birthday") else fv
                    lbl_fk = _HUMAN_KEY_LABELS_ID.get(fk, "info")
                    labels.append(f"{lbl_fk} {pname} ({disp_fv})")
                if not getattr(pn, "facts", ()) and pname:
                    labels.append(f"info tentang {pname}")
            if sens_addr:
                keys_in_turn.add("sensitive.home_address")
                labels.append("alamat rumah")

            turn_entries.append(
                {
                    "idx": idx,
                    "source_turn": prev_msg,
                    "owner_cands": owner_cands,
                    "person_news": person_news,
                    "sensitive_address": sens_addr,
                    "keys": keys_in_turn,
                    "person_names": person_names_in_turn,
                    "labels": list(dict.fromkeys(labels)),
                }
            )

        if not turn_entries:
            return {"status": "none", "candidates": [], "person_turns": [], "sensitive_address": None, "source_turn": None}

        # 1. If the save command explicitly targeted a topic key or known person, filter to matching entries
        if hinted_keys or hinted_people:
            matched_entries: list[dict[str, Any]] = []
            for ent in reversed(turn_entries):
                key_ok = (not hinted_keys) or bool(ent["keys"] & hinted_keys)
                person_ok = (not hinted_people) or any(
                    hp.lower() in ent["person_names"] or hp.lower() in ent["source_turn"].lower()
                    for hp in hinted_people
                )
                if key_ok and person_ok:
                    filtered_owner = (
                        [c for c in ent["owner_cands"] if c.memory_key in hinted_keys]
                        if (hinted_keys and not hinted_people)
                        else (ent["owner_cands"] if not hinted_people else [])
                    )
                    filtered_people = (
                        ent["person_news"]
                        if (hinted_people or any(getattr(f, "fact_key", "") in hinted_keys for pn in ent["person_news"] for f in (getattr(pn, "facts", ()) or ())))
                        else []
                    )
                    filtered_addr = (
                        ent["sensitive_address"]
                        if ("sensitive.home_address" in hinted_keys)
                        else None
                    )
                    if filtered_owner or filtered_people or filtered_addr:
                        matched_entries.append(
                            {
                                **ent,
                                "owner_cands": filtered_owner,
                                "person_news": filtered_people,
                                "sensitive_address": filtered_addr,
                            }
                        )
            if matched_entries:
                chosen = matched_entries[0]  # most recent matching user statement
                return {
                    "status": "resolved",
                    "candidates": chosen["owner_cands"],
                    "person_turns": [chosen["source_turn"]] if chosen["person_news"] else [],
                    "sensitive_address": chosen["sensitive_address"],
                    "source_turn": chosen["source_turn"],
                }

        # 2. If user explicitly asked to save all ("simpan semuanya" / "keduanya"), merge all entries
        if wants_all:
            merged_cands: list[MemoryCandidate] = []
            seen_sigs: set[tuple[str, str]] = set()
            person_turns: list[str] = []
            sens_addr_all: Optional[str] = None
            for ent in turn_entries:
                for c in ent["owner_cands"]:
                    sig = (c.category, c.memory_key)
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        merged_cands.append(c)
                if ent["person_news"]:
                    person_turns.append(ent["source_turn"])
                if ent["sensitive_address"]:
                    sens_addr_all = ent["sensitive_address"]
            return {
                "status": "resolved",
                "candidates": merged_cands,
                "person_turns": person_turns,
                "sensitive_address": sens_addr_all,
                "source_turn": turn_entries[-1]["source_turn"],
            }

        # 3. Single unambiguous source turn with structured candidate(s)
        if len(turn_entries) == 1:
            only = turn_entries[0]
            return {
                "status": "resolved",
                "candidates": only["owner_cands"],
                "person_turns": [only["source_turn"]] if only["person_news"] else [],
                "sensitive_address": only["sensitive_address"],
                "source_turn": only["source_turn"],
            }

        # 4. Multiple separate prior turns with structured candidates before generic "simpan itu":
        # Check if they carry distinct unrelated candidate keys/subjects -> ask clarification instead of guessing!
        distinct_recent = turn_entries[-3:]
        option_labels: list[str] = []
        distinct_key_sets: list[frozenset[str]] = []
        for ent in reversed(distinct_recent):
            kset = frozenset(ent["keys"])
            if kset not in distinct_key_sets:
                distinct_key_sets.append(kset)
                lbl = ", ".join(ent["labels"][:2])
                if lbl and lbl not in option_labels:
                    option_labels.append(lbl)

        if len(option_labels) >= 2:
            if len(option_labels) == 2:
                opts_str = f"{option_labels[0]} atau {option_labels[1]}"
            else:
                opts_str = f"{', '.join(option_labels[:-1])}, atau {option_labels[-1]}"
            return {
                "status": "ambiguous",
                "candidates": [],
                "person_turns": [],
                "sensitive_address": None,
                "source_turn": None,
                "ambiguous_candidates": tuple(option_labels),
                "clarification_question": (
                    f"Biar aku tidak salah simpan, informasi mana yang ingin kamu simpan ke memori: {opts_str}?"
                ),
            }

        # Same key repeated/refined across turns -> pick the latest refinement
        latest = turn_entries[-1]
        return {
            "status": "resolved",
            "candidates": latest["owner_cands"],
            "person_turns": [latest["source_turn"]] if latest["person_news"] else [],
            "sensitive_address": latest["sensitive_address"],
            "source_turn": latest["source_turn"],
        }

    def process_turn(
        self,
        *,
        user_message: str,
        assistant_response: Optional[str] = None,
        previous_assistant_message: Optional[str] = None,
        source_request_id: Optional[str] = None,
        now_utc: Optional[datetime] = None,
        recent_user_messages: Sequence[str] = (),
    ) -> ExtractionBatchResult:
        """Process a completed user turn safely, enforcing pause state and MemoryPolicy.

        Explicit user story-save instructions take high priority over passive
        auto-memory pause while still strictly enforcing MemoryPolicy safety gates.
        Never raises exceptions that could break normal chat inference.
        """
        _ = assistant_response  # Only extract from explicit user statements, never assistant hallucinations
        start_ts = time.perf_counter()

        # M5.3.4: Never misclassify explicit interaction-rule commands as personal_story!
        if self._is_rule_command(user_message):
            return ExtractionBatchResult(
                source_request_id=source_request_id,
                status="no_candidates",
                latency_ms=round((time.perf_counter() - start_ts) * 1000.0, 2),
                write_state="committed",
            )

        # Speakers who did not agree to be remembered leave nothing behind.
        if not self._manager.persistence_allowed():
            return ExtractionBatchResult(
                source_request_id=source_request_id,
                status="skipped_profile_memory_disabled",
                latency_ms=round((time.perf_counter() - start_ts) * 1000.0, 2),
                write_state="policy_rejected",
                explicit_save_requested=detect_explicit_story_save_intent(user_message),
                explicit_save_reason="obrolan dengan pembicara ini tidak disimpan",
            )

        if self._speaker_is_unconfirmed(user_message):
            return ExtractionBatchResult(
                source_request_id=source_request_id,
                status="skipped_identity_unconfirmed",
                latency_ms=round((time.perf_counter() - start_ts) * 1000.0, 2),
                write_state="cancelled",
                explicit_save_requested=detect_explicit_story_save_intent(user_message),
                explicit_save_reason="identitas pembicara belum dikonfirmasi",
            )

        # M5.3.4 Section 8: Deduplicate sync pre-commit + async post-turn extraction
        # for the exact same source_request_id so one save produces ONE write event!
        if source_request_id:
            try:
                recent_evs = self._manager.list_write_events(limit=15)
                for ev in recent_evs:
                    if (
                        ev.get("source_request_id") == source_request_id
                        and ev.get("state") == "committed"
                    ):
                        elapsed = (time.perf_counter() - start_ts) * 1000.0
                        return ExtractionBatchResult(
                            source_request_id=source_request_id,
                            status="completed",
                            duplicate_count=1,
                            latency_ms=round(elapsed, 2),
                            write_state="committed",
                            write_event_id=str(ev.get("event_id") or "") or None,
                            explicit_save_requested=detect_explicit_story_save_intent(user_message),
                            explicit_save_committed=True,
                            explicit_save_topic=str(ev.get("topic") or "") or None,
                        )
            except Exception:
                pass

        explicit_story_save = detect_explicit_story_save_intent(user_message)
        write_meta: dict[str, Any] = {}

        try:
            if not self._manager.is_auto_memory_enabled() and not explicit_story_save:
                elapsed = (time.perf_counter() - start_ts) * 1000.0
                self._manager.log_extraction_event(
                    source_request_id=source_request_id,
                    extraction_method="rule_structured",
                    status="skipped_paused",
                    latency_ms=elapsed,
                )
                return ExtractionBatchResult(
                    source_request_id=source_request_id,
                    status="skipped_paused",
                    latency_ms=round(elapsed, 2),
                    write_state="cancelled",
                )

            # Fast pre-gate on prohibited utterance content (credentials/clinical/trauma)
            pre_violation = self._policy.contains_sensitive_or_prohibited_content(
                user_message
            )
            if pre_violation is not None:
                we_id = None
                if explicit_story_save:
                    we_id = self._manager.record_write_event(
                        state="policy_rejected",
                        intent_type="explicit_story_save",
                        target_type="episode",
                        source_request_id=source_request_id,
                        state_history=["received", "extracting", "policy_rejected"],
                        reason_code=pre_violation[0],
                        reason_detail=pre_violation[1],
                    )
                elapsed = (time.perf_counter() - start_ts) * 1000.0
                self._manager.log_extraction_event(
                    source_request_id=source_request_id,
                    extraction_method="rule_structured",
                    status="completed",
                    candidates_found=1,
                    rejected_policy_count=1,
                    latency_ms=elapsed,
                )
                return ExtractionBatchResult(
                    source_request_id=source_request_id,
                    status="completed",
                    candidates_found=1,
                    rejected_policy_count=1,
                    latency_ms=round(elapsed, 2),
                    write_state="policy_rejected",
                    write_event_id=we_id,
                    explicit_save_requested=explicit_story_save,
                    explicit_save_committed=False,
                    explicit_save_reason=pre_violation[1],
                )

            # 4. Structured multi-fact extraction (current turn + Q&A follow-up + retrospective explicit save)
            candidates: list[MemoryCandidate] = []
            qa_person_statement: Optional[str] = None
            retrospective_person_turns: list[str] = []
            retrospective_sensitive_address: Optional[str] = None
            retrospective_source_turn: Optional[str] = None
            now_dt_eff = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)

            # Check if current turn mentions a sensitive home address WITHOUT explicit save intent
            has_deferred_sensitive_addr = bool(
                not explicit_story_save
                and not _EXPLICIT_SAVE_INTENT_RE.search(user_message)
                and any(p.search(user_message) for p in _SENSITIVE_ADDRESS_EXTRACT_PATTERNS)
            )

            if self._manager.is_auto_memory_enabled() or explicit_story_save:
                candidates = self.extract_candidates(
                    user_message,
                    source_request_id=source_request_id,
                    now_utc=now_utc,
                    recent_user_messages=recent_user_messages,
                )
                if explicit_story_save and candidates:
                    candidates = [replace(c, extraction_method="explicit_user_save") for c in candidates]
                if not candidates and previous_assistant_message:
                    qa_cands, qa_person_statement = self._extract_qa_followup(
                        user_message=user_message,
                        previous_assistant_message=previous_assistant_message,
                        recent_user_messages=recent_user_messages,
                        source_request_id=source_request_id,
                        now_dt=now_dt_eff,
                    )
                    if qa_cands:
                        candidates.extend(qa_cands)
                meta_stripped_cur = _WS_RE.sub(
                    " ", _META_SAVE_STRIP_RE.sub(" ", user_message)
                ).strip(_PUNCT_STRIP)
                has_inline_story = bool(
                    _STORY_AFTER_COLON_RE.match(user_message.strip())
                    or (
                        _EXPLICIT_NARRATIVE_STORY_CUE_RE.search(user_message)
                        and not _STORY_BACKREF_RE.search(user_message)
                        and len(meta_stripped_cur.split()) >= 7
                    )
                    or (
                        _EXPLICIT_NARRATIVE_STORY_CUE_RE.search(user_message)
                        and _FIRST_PERSON_SUBSTANTIVE_NARRATIVE_RE.search(meta_stripped_cur)
                        and len(meta_stripped_cur.split()) >= 7
                    )
                )
                if explicit_story_save and not candidates and not has_inline_story and recent_user_messages:
                    retro = self._resolve_retrospective_explicit_save(
                        user_message=user_message,
                        recent_user_messages=recent_user_messages,
                        source_request_id=source_request_id,
                        now_utc=now_utc,
                    )
                    if retro.get("status") == "ambiguous":
                        elapsed = (time.perf_counter() - start_ts) * 1000.0
                        return ExtractionBatchResult(
                            source_request_id=source_request_id,
                            status="ambiguous_clarification",
                            latency_ms=round(elapsed, 2),
                            write_state="cancelled",
                            explicit_save_requested=True,
                            explicit_save_committed=False,
                            explicit_save_reason="Ada lebih dari satu kandidat fakta di percakapan terakhir; perlu klarifikasi.",
                            clarification_needed=True,
                            clarification_question=retro.get("clarification_question"),
                            ambiguous_candidates=tuple(retro.get("ambiguous_candidates") or ()),
                            policy_classification="ambiguous_clarification",
                        )
                    if retro.get("status") == "resolved":
                        retrospective_source_turn = retro.get("source_turn")
                        retrospective_person_turns = list(retro.get("person_turns") or ())
                        retrospective_sensitive_address = retro.get("sensitive_address")
                        seen_sigs = {(c.category, c.memory_key) for c in candidates}
                        for cand in retro.get("candidates") or ():
                            sig = (cand.category, cand.memory_key)
                            if sig not in seen_sigs:
                                seen_sigs.add(sig)
                                candidates.append(cand)

            # 5. Transactional Batch Persistence for all structured candidates
            batch_res: Optional[MemoryBatchSaveResult] = None
            saved: list[MemorySaveOutcome] = []
            updated: list[MemorySaveOutcome] = []
            failed_items: list[MemoryBatchItemResult] = []
            verified_stored_items: list[MemoryBatchItemResult] = []
            verified_fact_ids: list[str] = []
            duplicates = 0
            rejected_policy = 0
            rejected_low_conf = 0
            failed_count = 0

            if candidates:
                batch_res = self._manager.save_candidates_batch(
                    candidates,
                    explicit_owner_authorization=bool(explicit_story_save),
                    now_utc=now_utc,
                )
                for item_res in batch_res.items:
                    outcome = item_res.to_save_outcome()
                    if item_res.action == "created":
                        saved.append(outcome)
                        verified_stored_items.append(item_res)
                    elif item_res.action == "updated":
                        updated.append(outcome)
                        verified_stored_items.append(item_res)
                    elif item_res.action == "duplicate":
                        duplicates += 1
                        verified_stored_items.append(item_res)
                    elif item_res.action == "rejected_low_confidence":
                        rejected_low_conf += 1
                        failed_items.append(item_res)
                    elif item_res.action == "rejected_policy":
                        rejected_policy += 1
                        failed_items.append(item_res)
                    else:
                        failed_count += 1
                        failed_items.append(item_res)
                candidate_mids = [
                    str(it.memory.memory_id)
                    for it in verified_stored_items
                    if it.memory is not None and getattr(it.memory, "memory_id", None)
                ]
                if candidate_mids:
                    verified_fact_ids = list(self._manager.verify_facts_readback(candidate_mids))

            # 6. Longitudinal M5.2/M5.3.2 Extraction (People, Episodes, Threads, Explicit Sensitive Address)
            retro_people_saved = 0
            retro_sensitive_saved = 0
            if explicit_story_save and retrospective_person_turns:
                for p_turn in retrospective_person_turns:
                    touched_retro = self.people.learn(
                        p_turn,
                        recent_user_messages=recent_user_messages,
                        source_request_id=source_request_id,
                        now_utc=now_utc,
                    )
                    retro_people_saved += max(len(touched_retro), len(self.people.last_written_ids))
            if explicit_story_save and retrospective_sensitive_address:
                try:
                    self._manager.longitudinal.save_sensitive_record(
                        record_type="home_address",
                        label="Alamat Rumah",
                        plaintext_value=retrospective_sensitive_address,
                        explicit_user_request=True,
                        source_request_id=source_request_id,
                        now_utc=now_utc,
                    )
                    retro_sensitive_saved += 1
                except Exception as exc:
                    logger.info("Retrospective sensitive record skipped safely: %s", exc)

            effective_long_message = qa_person_statement or user_message
            people_saved, episodes_saved, threads_updated, sensitive_saved = (
                self._extract_and_persist_longitudinal(
                    user_message=effective_long_message,
                    source_request_id=source_request_id,
                    now_utc=now_utc,
                    recent_user_messages=recent_user_messages,
                    explicit_story_save=explicit_story_save,
                    write_meta=write_meta,
                    structured_candidates_count=len(candidates) + retro_people_saved + retro_sensitive_saved,
                )
            )
            people_saved += retro_people_saved
            sensitive_saved += retro_sensitive_saved

            explicit_consent_recorded = bool(
                explicit_story_save
                and (
                    verified_fact_ids
                    or retro_people_saved > 0
                    or retro_sensitive_saved > 0
                    or sensitive_saved > 0
                    or bool(write_meta.get("explicit_save_committed", False))
                )
            )

            # Record verifiable write-state event for structured batch saves on explicit save or failure
            if batch_res is not None and (
                (explicit_story_save and "write_event_id" not in write_meta)
                or batch_res.total_failed_or_rejected > 0
            ):
                cats_written = sorted(
                    {
                        i.category
                        for i in batch_res.items
                        if i.action in ("created", "updated", "duplicate")
                    }
                )
                cats_label = ", ".join(cats_written) if cats_written else "memory_batch"
                if batch_res.status == "success":
                    ev_state = "committed"
                    ev_code = "batch_committed"
                    ev_detail = (
                        f"{batch_res.created_count} dibuat, {batch_res.updated_count} diperbarui ({cats_label})."
                    )
                elif batch_res.status == "duplicate_only":
                    ev_state = "committed"
                    ev_code = "verified_already_stored"
                    ev_detail = (
                        f"{batch_res.duplicate_count} fakta sudah terverifikasi tersimpan di SQLite ({cats_label})."
                    )
                elif batch_res.status == "partial_success":
                    ev_state = "persistence_failed" if batch_res.failed_count > 0 else "policy_rejected"
                    ev_code = "partial_success"
                    ev_detail = (
                        f"Penyimpanan parsial: {len(verified_stored_items)} tersimpan/terverifikasi, "
                        f"{batch_res.total_failed_or_rejected} gagal/ditolak."
                    )
                else:
                    ev_state = "persistence_failed" if batch_res.failed_count > 0 else "policy_rejected"
                    ev_code = "batch_failed"
                    ev_detail = (
                        f"Gagal menyimpan {batch_res.total_failed_or_rejected} item memori."
                    )
                we_id = self._manager.record_write_event(
                    state=ev_state,
                    intent_type="explicit_memory_save" if explicit_story_save else "automatic_batch_save",
                    target_type="memory_batch",
                    source_request_id=source_request_id,
                    topic=cats_label[:60],
                    state_history=["received", "extracting", "policy_checked", "saving", ev_state],
                    reason_code=ev_code,
                    reason_detail=ev_detail,
                )
                if "write_event_id" not in write_meta:
                    write_meta["write_event_id"] = we_id
                if batch_res.total_failed_or_rejected > 0:
                    write_meta["write_state"] = ev_state
                    write_meta["explicit_save_committed"] = False
                    write_meta["explicit_save_reason"] = ev_detail
                elif "write_state" not in write_meta:
                    write_meta["write_state"] = ev_state
                    write_meta["explicit_save_committed"] = True
                    write_meta["explicit_save_topic"] = cats_label[:60]
                    write_meta["explicit_save_reason"] = ev_detail

            if not candidates and (people_saved + episodes_saved + threads_updated + sensitive_saved) == 0:
                elapsed = (time.perf_counter() - start_ts) * 1000.0
                final_state = str(write_meta.get("write_state") or "cancelled")
                p_class = (
                    "rejected_by_policy"
                    if final_state == "policy_rejected"
                    else ("sensitive_awaiting_consent" if has_deferred_sensitive_addr else "no_candidate")
                )
                self._manager.log_extraction_event(
                    source_request_id=source_request_id,
                    extraction_method="rule_structured",
                    status="no_candidates",
                    candidates_found=0,
                    rejected_policy_count=1 if final_state == "policy_rejected" else 0,
                    latency_ms=elapsed,
                )
                return ExtractionBatchResult(
                    source_request_id=source_request_id,
                    status="no_candidates",
                    candidates_found=0,
                    rejected_policy_count=1 if final_state == "policy_rejected" else 0,
                    latency_ms=round(elapsed, 2),
                    write_state=final_state,
                    write_event_id=write_meta.get("write_event_id"),
                    explicit_save_requested=explicit_story_save,
                    explicit_save_committed=bool(write_meta.get("explicit_save_committed", False)),
                    explicit_save_topic=write_meta.get("explicit_save_topic"),
                    explicit_save_episode_id=write_meta.get("explicit_save_episode_id"),
                    explicit_save_thread_id=write_meta.get("explicit_save_thread_id"),
                    explicit_save_reason=write_meta.get("explicit_save_reason"),
                    policy_classification=p_class,
                )

            method_used = (
                "explicit_user_save"
                if explicit_story_save
                else (candidates[0].extraction_method if candidates else "rule_longitudinal")
            )

            total_found = len(candidates) + people_saved + episodes_saved + threads_updated + sensitive_saved
            elapsed = (time.perf_counter() - start_ts) * 1000.0
            self._manager.log_extraction_event(
                source_request_id=source_request_id,
                extraction_method=method_used,
                status="completed",
                candidates_found=total_found,
                saved_count=len(saved) + people_saved + episodes_saved + sensitive_saved,
                updated_count=len(updated) + threads_updated,
                duplicate_count=duplicates,
                rejected_policy_count=rejected_policy,
                rejected_low_confidence_count=rejected_low_conf,
                latency_ms=elapsed,
                error_type="PartialBatchFailure" if failed_count > 0 else None,
            )

            final_batch_status = batch_res.status if batch_res is not None else "empty"
            if batch_res is not None and batch_res.total_failed_or_rejected > 0:
                final_explicit_committed = False
            elif batch_res is not None and batch_res.status in ("success", "duplicate_only"):
                final_explicit_committed = True
            elif explicit_story_save and (retro_people_saved > 0 or retro_sensitive_saved > 0 or sensitive_saved > 0):
                final_explicit_committed = True
            else:
                final_explicit_committed = bool(write_meta.get("explicit_save_committed", False))

            if rejected_policy > 0 and (len(saved) + len(updated) + people_saved + episodes_saved + sensitive_saved) == 0:
                p_class_final = "rejected_by_policy"
            elif explicit_story_save and sensitive_saved > 0:
                p_class_final = "sensitive_explicitly_authorized"
            elif explicit_story_save and (verified_fact_ids or people_saved > 0):
                p_class_final = "explicitly_authorized"
            elif (len(saved) + len(updated) + duplicates + people_saved) > 0:
                p_class_final = "auto_eligible"
            elif (episodes_saved + threads_updated) > 0:
                p_class_final = "episodic_only"
            else:
                p_class_final = "no_candidate"

            return ExtractionBatchResult(
                source_request_id=source_request_id,
                status="completed",
                saved_items=tuple(saved),
                updated_items=tuple(updated),
                duplicate_count=duplicates,
                rejected_policy_count=rejected_policy,
                rejected_low_confidence_count=rejected_low_conf,
                failed_count=failed_count,
                candidates_found=total_found,
                latency_ms=round(elapsed, 2),
                people_saved=people_saved,
                episodes_saved=episodes_saved,
                threads_updated=threads_updated,
                sensitive_saved=sensitive_saved,
                write_state=str(write_meta.get("write_state") or "committed"),
                write_event_id=write_meta.get("write_event_id"),
                explicit_save_requested=explicit_story_save,
                explicit_save_committed=final_explicit_committed,
                explicit_save_topic=write_meta.get("explicit_save_topic"),
                explicit_save_episode_id=write_meta.get("explicit_save_episode_id"),
                explicit_save_thread_id=write_meta.get("explicit_save_thread_id"),
                explicit_save_reason=write_meta.get("explicit_save_reason"),
                batch_status=final_batch_status,
                batch_result=batch_res,
                failed_items=tuple(failed_items),
                verified_stored_items=tuple(verified_stored_items),
                explicit_consent_recorded=explicit_consent_recorded,
                retrospective_source_turn=retrospective_source_turn,
                verified_fact_ids=tuple(verified_fact_ids),
                policy_classification=p_class_final,
                explicit_save_summary=write_meta.get("explicit_save_summary"),
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - start_ts) * 1000.0
            logger.warning("Memory extraction failed safely (%s): %s", type(exc).__name__, exc)
            try:
                self._manager.log_extraction_event(
                    source_request_id=source_request_id,
                    extraction_method="rule_structured",
                    status="error",
                    latency_ms=elapsed,
                    error_type=type(exc).__name__,
                )
            except Exception:
                pass
            return ExtractionBatchResult(
                source_request_id=source_request_id,
                status="error",
                latency_ms=round(elapsed, 2),
                error_type=type(exc).__name__,
                write_state="persistence_failed",
                explicit_save_requested=explicit_story_save,
                explicit_save_committed=False,
                explicit_save_reason=f"{type(exc).__name__}: {exc}",
            )
