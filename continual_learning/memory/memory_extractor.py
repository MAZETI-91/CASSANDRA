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
    MemoryCandidate,
    MemoryManager,
    MemorySaveOutcome,
)
from continual_learning.memory.memory_policy import MemoryCategory, MemoryPolicy
from continual_learning.user_profiles import name_tokens
from core.attribution import (
    ClauseSubject,
    StatementAttribution,
    asks_for_a_fact,
    attribute_statement,
    find_clause_subject,
    split_by_subject,
)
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


def _split_clauses_with_question_flag(text: str) -> list[tuple[str, bool]]:
    """Split utterance into clauses while tracking whether a clause is a question."""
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
        sub_parts = [s.strip() for s in core.split(",") if s and s.strip()]
        for idx, sub in enumerate(sub_parts):
            # Only the final sub-clause inherits a trailing '?' unless the sub-clause itself has an interrogative
            clauses.append((sub, is_q and idx == len(sub_parts) - 1))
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
    r"\b(?:aku|saya|namaku|jurusanku|prodiku|program\s+studiku|i|i'm|my)\b",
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
        r"\b(?:nama\s+lengkap(?:ku|\s+(?:saya|aku))|my\s+full\s+name)\s*"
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
    # Explicit self-introductions (Indonesian + English) — excludes "nama lengkap" & "nama panggilan"
    re.compile(
        r"\b(?:nama(?!\s+(?:lengkap|panggilan))(?:ku|\s+(?:saya|aku))"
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
        r"(?=$|[,!?.;]|\s+(?:dan|serta|dengan|mengambil|ambil|jurusan|prodi|program\s+studi|semester|untuk|karena)\b)",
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

# --- M5.2 Longitudinal patterns: People, Transitions, Episodes, Threads, Explicit Sensitive Address ---

_EXPLICIT_SAVE_INTENT_RE = re.compile(
    r"\b(?:(?:tolong\s+|bisa\s+)?(?:ingat(?:in)?|simpan(?:kan)?|catat(?:kan)?|jangan\s+lupa\s+(?:ingat|simpan))|please\s+(?:remember|save)|remember\s+my|save\s+my)\b",
    re.IGNORECASE,
)

_SENSITIVE_ADDRESS_EXTRACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:alamat(?:\s+rumah)?(?:ku|\s+(?:saya|aku))?|rumah(?:ku|\s+(?:saya|aku))|my\s+(?:home\s+)?address)"
        r"\s*(?:(?:ada\s+)?di|adalah|yaitu|:|is)?\s*"
        r"((?:jl\.?|jalan|gang|gg\.?|perum(?:ahan)?|komplek(?:s)?|blok|[A-Z0-9])[^\n!?;]{5,160})",
        re.IGNORECASE,
    ),
)

_RELATIONSHIP_TRANSITION_PATTERNS: tuple[tuple[re.Pattern[str], str, str, str], ...] = (
    (
        re.compile(
            r"\b(?i:aku|saya|gue)\s+(?i:sama|dan|dengan)\s+([A-Z][a-zA-Z'\-]{1,22})\s+"
            r"(?i:sudah|udah|baru(?:\s+saja)?)\s+(?i:putus)\b",
        ),
        "ex_partner",
        "ended",
        "Hubungan berakhir (putus)",
    ),
    (
        re.compile(
            r"\b(?i:aku|saya|gue)\s+(?i:sudah|udah|baru(?:\s+saja)?)\s+(?i:putus)\s+(?i:sama|dari|dengan)\s+"
            r"([A-Z][a-zA-Z'\-]{1,22})\b",
        ),
        "ex_partner",
        "ended",
        "Hubungan berakhir (putus)",
    ),
    (
        re.compile(
            r"\b([A-Z][a-zA-Z'\-]{1,22})\s+(?i:sekarang\s+)?(?i:sudah|udah)\s+(?i:jadi\s+)?(?i:mantan(?:ku|\s+(?:saya|aku))?)\b",
        ),
        "ex_partner",
        "ended",
        "Sekarang menjadi mantan pasangan",
    ),
    (
        re.compile(
            r"\b(?i:aku|saya|gue)\s+(?i:baru\s+|sudah\s+|udah\s+)?(?i:jadian)\s+(?i:sama|dengan)\s+([A-Z][a-zA-Z'\-]{1,22})\b",
        ),
        "partner",
        "active",
        "Mulai berpacaran",
    ),
)

_PERSON_ROLE_BEFORE_NAME_PATTERNS: tuple[tuple[re.Pattern[str], str, Optional[str]], ...] = (
    (re.compile(r"\b(?i:(?:nama\s+)?mantan(?:\s+pacar)?(?:ku|\s+(?:saya|aku|gue))(?:\s+namanya|\s+bernama|\s+adalah|\s+itu)?)\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "ex_partner", None),
    (re.compile(r"\b(?i:(?:nama\s+)?(?:pacar|pasangan)(?:ku|\s+(?:saya|aku|gue))(?:\s+namanya|\s+bernama|\s+adalah|\s+itu)?)\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "partner", None),
    (re.compile(r"\b(?i:(?:punya\s+pacar|pacar)\s+namanya)\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "partner", None),
    (re.compile(r"\b(?i:my\s+(?:partner|girlfriend|boyfriend)(?:'s\s+name)?\s+is)\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "partner", None),
    (re.compile(r"\b(?i:(?:nama\s+)?(?:ibu|mama|bunda)(?:ku|\s+(?:saya|aku))(?:\s+namanya|\s+adalah)?)\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "mother", None),
    (re.compile(r"\b(?i:(?:nama\s+)?(?:ayah|bapak|papa)(?:ku|\s+(?:saya|aku))(?:\s+namanya|\s+adalah)?)\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "father", None),
    (re.compile(r"\b(?i:(?:nama\s+)?(?:kakak|adik|adek)(?:ku|\s+(?:saya|aku))(?:\s+namanya|\s+adalah)?)\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "sibling", None),
    (re.compile(r"\b(?i:(?:nama\s+)?sahabat(?:ku|\s+(?:saya|aku|gue))(?:\s+namanya|\s+adalah)?)\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "best_friend", None),
    (re.compile(r"\b(?i:(?:nama\s+)?teman\s+(?:kampus|kuliah|sekelas|kelas)(?:ku|\s+(?:saya|aku|gue))(?:\s+namanya|\s+adalah)?)\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "classmate", "teman kampus"),
    (re.compile(r"\b(?i:(?:nama\s+)?(?:rekan\s+kerja|teman\s+(?:kerja|kantor))(?:ku|\s+(?:saya|aku|gue))(?:\s+namanya|\s+adalah)?)\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "colleague", "rekan kerja"),
    (re.compile(r"\b(?i:(?:nama\s+)?(?:teman|temen)(?:ku|\s+(?:saya|aku|gue))(?:\s+namanya|\s+bernama|\s+adalah)?)\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "friend", None),
    (re.compile(r"\b(?i:(?:nama\s+)?dosen(?:\s+pembimbing)?(?:ku|\s+(?:saya|aku))(?:\s+namanya|\s+adalah)?)\s+((?:(?:Pak|Bu|Prof\.?)\s+)?[A-Z][a-zA-Z'\-]{1,22})\b"), "lecturer", None),
    (re.compile(r"\b(?i:(?:nama\s+)?mentor(?:ku|\s+(?:saya|aku))(?:\s+namanya|\s+adalah)?)\s+((?:(?:Mas|Mbak|Pak|Bu)\s+)?[A-Z][a-zA-Z'\-]{1,22})\b"), "mentor", None),
    (re.compile(r"\b(?i:punya\s+(?:seorang\s+)?(?:mantan)(?:\s+(?:baik|dekat|lama))?\s*,?\s+(?:yang\s+)?(?:namanya|bernama))\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "ex_partner", None),
    (re.compile(r"\b(?i:punya\s+(?:seorang\s+)?(?:pacar|pasangan)(?:\s+(?:baik|dekat|lama))?\s*,?\s+(?:yang\s+)?(?:namanya|bernama))\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "partner", None),
    (re.compile(r"\b(?i:punya\s+(?:seorang\s+)?(?:kakak|adik|adek)(?:\s+(?:baik|dekat|lama))?\s*,?\s+(?:yang\s+)?(?:namanya|bernama))\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "sibling", None),
    (re.compile(r"\b(?i:punya\s+(?:seorang\s+)?sahabat(?:\s+(?:baik|dekat|lama))?\s*,?\s+(?:yang\s+)?(?:namanya|bernama))\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "best_friend", None),
    (re.compile(r"\b(?i:punya\s+(?:seorang\s+)?(?:teman|temen)\s+(?:kampus|kuliah|sekelas|kelas)(?:\s+(?:baik|dekat|lama))?\s*,?\s+(?:yang\s+)?(?:namanya|bernama))\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "classmate", "teman kampus"),
    (re.compile(r"\b(?i:punya\s+(?:seorang\s+)?(?:rekan\s+kerja|(?:teman|temen)\s+(?:kerja|kantor))(?:\s+(?:baik|dekat|lama))?\s*,?\s+(?:yang\s+)?(?:namanya|bernama))\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "colleague", "rekan kerja"),
    (re.compile(r"\b(?i:punya\s+(?:seorang\s+)?(?:teman|temen)(?:\s+(?:baik|dekat|lama))?\s*,?\s+(?:yang\s+)?(?:namanya|bernama))\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "friend", None),
    (re.compile(r"\b(?i:punya\s+kenalan\s*,?\s+(?:yang\s+)?(?:namanya|bernama))\s+([A-Z][a-zA-Z'\-]{1,22})\b"), "acquaintance", None),
)

_PERSON_NAME_BEFORE_ROLE_PATTERNS: tuple[tuple[re.Pattern[str], str, Optional[str]], ...] = (
    (re.compile(r"\b([A-Z][a-zA-Z'\-]{1,22})\s*(?:,\s*|\s+(?i:itu|adalah)\s+)?(?i:mantan(?:\s+pacar)?(?:ku|\s+(?:saya|aku|gue)))\b"), "ex_partner", None),
    (re.compile(r"\b([A-Z][a-zA-Z'\-]{1,22})\s*(?:,\s*|\s+(?i:itu|adalah)\s+)?(?i:(?:pacar|pasangan)(?:ku|\s+(?:saya|aku|gue)))\b"), "partner", None),
    (re.compile(r"\b([A-Z][a-zA-Z'\-]{1,22})\s*(?:,\s*|\s+(?i:itu|adalah)\s+)?(?i:teman\s+(?:kampus|kuliah|sekelas|kelas)(?:ku|\s+(?:saya|aku|gue))?)\b"), "classmate", "teman kampus"),
    (re.compile(r"\b([A-Z][a-zA-Z'\-]{1,22})\s*(?:,\s*|\s+(?i:itu|adalah)\s+)?(?i:(?:rekan\s+kerja|teman\s+(?:kerja|kantor))(?:ku|\s+(?:saya|aku|gue))?)\b"), "colleague", "rekan kerja"),
    (re.compile(r"\b([A-Z][a-zA-Z'\-]{1,22})\s*(?:,\s*|\s+(?i:itu|adalah)\s+)?(?i:sahabat(?:ku|\s+(?:saya|aku|gue)))\b"), "best_friend", None),
    (re.compile(r"\b([A-Z][a-zA-Z'\-]{1,22})\s*(?:,\s*|\s+(?i:itu|adalah)\s+)?(?i:(?:teman|temen)(?:ku|\s+(?:saya|aku|gue)))\b"), "friend", None),
)

# Explicit pair-alias patterns: (pattern, target_first_bool, set_preferred_bool)
# e.g., "Cinta itu aku panggil Cici", "Aku biasa manggil Cinta Cici", "Cici itu panggilan untuk Cinta"
_PERSON_EXPLICIT_PAIR_ALIAS_PATTERNS: tuple[tuple[re.Pattern[str], bool, bool], ...] = (
    (
        re.compile(
            r"\b([A-Z][a-zA-Z'\-]{1,22})\s+(?i:(?:itu\s+)?(?:biasa|sering)?\s*(?:aku|saya|gue|ku)?\s*(?:panggil|manggil|kupanggil|manggilnya|panggilnya|dipanggil)(?:\s+(?:dengan|sebagai|itu))?)\s+"
            r"[\"'`“”]?([A-Z][a-zA-Z'\-]{1,20})[\"'`“”]?\b"
        ),
        True,
        True,
    ),
    (
        re.compile(
            r"\b(?i:(?:aku|saya|gue)\s+(?:biasa|sering|suka)?\s*(?:panggil|manggil))\s+"
            r"([A-Z][a-zA-Z'\-]{1,22})\s+(?i:(?:itu|dengan|sebagai|jadi)?\s*)?"
            r"[\"'`“”]?([A-Z][a-zA-Z'\-]{1,20})[\"'`“”]?\b"
        ),
        True,
        True,
    ),
    (
        re.compile(
            r"\b([A-Z][a-zA-Z'\-]{1,20})\s+(?i:(?:itu|adalah)\s+(?:nama\s+)?panggilan(?:\s+(?:untuk|buat|dari|nya))?)\s+"
            r"([A-Z][a-zA-Z'\-]{1,22})\b"
        ),
        False,
        True,
    ),
    (
        re.compile(
            r"\b([A-Z][a-zA-Z'\-]{1,22})\s+(?i:(?:dan|sama)\s+)([A-Z][a-zA-Z'\-]{1,22})\s+"
            r"(?i:(?:itu\s+|adalah\s+)?orang\s+yang\s+sama)\b"
        ),
        True,
        False,
    ),
)

# Inline / anaphoric alias patterns: (pattern, sets_preferred_reference_bool)
_PERSON_ALIAS_PATTERNS: tuple[tuple[re.Pattern[str], bool], ...] = (
    (  # "namanya Cinta, biasa aku panggil Cici"; "aku panggil Budi" alone may be calling out to Budi
        re.compile(
            r"\b(?i:namanya|bernama)\s+[A-Z][a-zA-Z'\-]{1,22}\s*,?\s*"
            r"(?i:(?:tapi|dan|yang)\s+)?(?i:(?:biasa(?:nya)?|sering|suka)\s+)?"
            r"(?i:(?:aku|saya|gue)\s+(?:(?:biasa|sering|suka)\s+)?(?:manggil|panggil)(?:nya|\s+dia)?|dipanggil)\s+"
            r"[\"'`“”]?([A-Z][a-zA-Z'\-]{1,20})[\"'`“”]?\b"
        ),
        True,
    ),
    (
        re.compile(
            r"\b(?i:(?:aku|saya|gue)\s+(?:biasa|sering|suka)?\s*(?:manggil|panggil)\s+(?:dia|orangnya|beliau|nya)|"
            r"(?:aku|saya|gue)\s+(?:biasa|sering)?\s*(?:manggilnya|panggilnya)|"
            r"kupanggil|"
            r"biasa\s+(?:aku|saya|gue)\s+(?:manggil|panggil)\s+dia|"
            r"i\s+(?:usually\s+)?call\s+(?:him|her|them))\s+"
            r"(?i:(?:dengan|itu)\s+)?[\"'`“”]?([A-Z][a-zA-Z'\-]{1,20})[\"'`“”]?\b"
        ),
        True,
    ),
    (
        re.compile(
            r"\b(?i:(?:nama\s+)?panggilannya(?:\s+adalah|\s+itu)?|biasa\s+dipanggil|sering\s+dipanggil|dipanggil(?:\s+nya)?)\s+"
            r"[\"'`“”]?([A-Z][a-zA-Z'\-]{1,20})[\"'`“”]?\b"
        ),
        True,
    ),
)

# Explicit alias correction patterns: "bukan Cici, panggilannya Caca" / "panggilan Cinta bukan Cici tapi Caca"
_PERSON_ALIAS_CORRECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?i:(?:nama\s+)?panggilan(?:nya|\s+[A-Z][a-zA-Z'\-]{1,22})?\s+bukan)\s+([A-Z][a-zA-Z'\-]{1,20})"
        r"\s*(?:,?\s*(?i:tapi|tetapi|melainkan|sebenarnya)\s+)([A-Z][a-zA-Z'\-]{1,20})\b"
    ),
    re.compile(
        r"\b(?i:bukan)\s+([A-Z][a-zA-Z'\-]{1,20})\s*,\s*(?i:(?:nama\s+)?panggilannya|(?:aku|saya|gue)\s+(?:biasa\s+)?(?:manggil|panggil)(?:nya|\s+dia))\s+"
        r"([A-Z][a-zA-Z'\-]{1,20})\b"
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
        r"(?:dulu\s+|aja\s+|dong\s+|deh\s+|ya\s+)?"
        r"(?:cerita(?:\s+penting|\s+aku|\s+saya|\s+ku|\s+ini|\s+tadi)?|curhat(?:an)?(?:ku)?|obrolan(?:\s+ini|\s+kita)?|"
        r"percakapan(?:\s+ini|\s+kita)?|hal(?:\s+ini)?|kisah(?:\s+ini)?|masalah(?:\s+ini)?|pembahasan(?:\s+ini)?|"
        r"pengalaman(?:\s+ini)?|apa\s+yang\s+(?:baru\s+)?(?:aku|saya|gue)\s+cerita(?:in|kan)?|ini|tadi|ya|dulu|dong|aja|ke\s+memori|di\s+memori)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:masukin|masukkan|taruh|simpan)\s+(?:ini\s+|cerita\s+ini\s+|tadi\s+)?(?:ke|di)\s+(?:dalam\s+)?memori\b",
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
        r"\b(?:ini\s+penting\s+(?:buatku|bagiku|untukku|buat\s+aku)|jangan\s+sampai\s+lupa|jangan\s+dilupa(?:in|kan)|"
        r"jangan\s+lupa\s+(?:ya|cerita|hal|pembahasan|obrolan|ini|tadi))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:ingat\s+ya\b|diingat\s+ya\b|simpan\s+ya\b|disimpan\s+ya\b|tolong\s+diingat\b|tolong\s+disimpan\b|"
        r"please\s+(?:remember|save)\s+(?:this\s+)?(?:story|topic|conversation)|save\s+this\s+for\s+(?:later|next\s+session))\b",
        re.IGNORECASE,
    ),
)

_STORY_BACKREF_RE = re.compile(
    r"\b(?:tadi|itu|cerita\s+ini|hal\s+ini|pembahasan\s+ini|masalah\s+ini|obrolan\s+ini|"
    r"percakapan\s+ini|yang\s+baru|sebelumnya|di\s+atas)\b",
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
    r"(?:\b(?:tolong|bisa|ya|dong|deh)\b|\b(?:ingat(?:kan|in)?|simpan(?:kan)?|catat(?:kan)?)\s+(?:cerita(?:\s+penting)?|hal|ini|tadi|ya)\b"
    r"|\b(?:aku|saya|gue)\s+(?:ingin|mau|pengen)\s+kamu\s+(?:mengingat|ingat|menyimpan|simpan)\s+(?:hal\s+ini|cerita\s+ini|ini)\b"
    r"|\b(?:agar|supaya|biar)\s+(?:bisa\s+)?(?:kita\s+)?lanjut(?:kan|in)?\s+(?:nanti|besok|di\s+sesi\s+(?:berikutnya|selanjutnya))\b"
    r"|\b(?:kita\s+)?lanjut(?:kan|in)?\s+(?:pembahasan|cerita|obrolan|topik|ini)\s+(?:nanti|besok|lain\s+kali|di\s+sesi\s+(?:berikutnya|selanjutnya|lain))\b"
    r"|\b(?:ini\s+penting\s+(?:buatku|bagiku|untukku)|jangan\s+sampai\s+lupa|jangan\s+lupa\s+(?:cerita|hal|pembahasan|ini|tadi))\b)",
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
    """Return True when the user explicitly asks CASSANDRA to remember/save a story or topic."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    # Pure address-only save requests are handled by the sensitive address vault
    if any(p.search(cleaned) for p in _SENSITIVE_ADDRESS_EXTRACT_PATTERNS) and not re.search(
        r"\b(?:cerita|kisah|masalah|pembahasan|pengalaman|lanjut(?:kan|in)?)\b",
        cleaned,
        re.IGNORECASE,
    ):
        return False
    return any(pat.search(cleaned) for pat in _EXPLICIT_STORY_SAVE_PATTERNS)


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
        "punya", "ada", "bisa", "harus", "belum", "sudah", "tired", "sad",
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
    }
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
    if any(tok in ("bukan", "namamu", "namaku", "lengkap", "panggilan") for tok in tokens):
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

    def extract_candidates(
        self,
        user_message: str,
        *,
        source_request_id: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> list[MemoryCandidate]:
        """Extract structured memory candidates from a single user message."""
        text = (user_message or "").strip()
        if len(text) < 4:
            return []

        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        candidates: list[MemoryCandidate] = []
        seen_keys: set[tuple[str, str]] = set()
        own_names = self._manager.active_profile.known_names
        known_names = self._known_people_names()
        previous_subject: Optional[ClauseSubject] = None
        attribution: Optional[str] = None

        def _add(cand: MemoryCandidate) -> None:
            # "Cici mengambil jurusan Psikologi" is not a fact about the person speaking
            about_other = previous_subject is not None and not previous_subject.is_speaker
            if about_other and cand.category != MemoryCategory.TEMPORARY_CONTEXT.value:
                return
            cand = replace(cand, attribution=attribution)
            sig = (cand.category, cand.memory_key)
            if sig not in seen_keys:
                seen_keys.add(sig)
                candidates.append(cand)

        utterance_has_first_person = bool(_FIRST_PERSON_UTTERANCE_RE.search(text))

        explicit_preferred_seen = False

        for clause, is_question in (
            (part, is_question)
            for sentence, is_question in _split_clauses_with_question_flag(text)
            for part in split_by_subject(sentence)
        ):
            # Never extract declarative facts from direct questions (e.g. "aku kuliah di mana?", "namaku siapa?")
            if is_question:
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

            # 3. Education — structured major + institution extraction
            has_major_in_clause = False
            has_inst_in_clause = False
            clause_third_person = bool(_THIRD_PERSON_SUBJECT_RE.search(clause))

            if not clause_third_person:
                for pat in _EDUCATION_MAJOR_INSTITUTION_PATTERNS:
                    m = pat.search(clause)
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
                        m = pat.search(clause)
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

                if not has_major_in_clause and utterance_has_first_person:
                    for pat in _EDUCATION_MAJOR_ONLY_PATTERNS:
                        m = pat.search(clause)
                        if m:
                            major_val = _format_major_label(m.group(1))
                            if len(major_val) >= 3 and _is_valid_declarative_value(major_val):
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
                        m = pat.search(clause)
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

            # 5. Ongoing Projects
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

        # Optional local LLM-assisted structured extraction (same sequential model only)
        if self._llm_extract_fn is not None and not candidates:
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
        for item in entries[:4]:
            if not isinstance(item, dict):
                continue
            cat = str(item.get("category", "")).strip().lower()
            key = str(item.get("memory_key", "")).strip().lower()
            val = _clean_phrase(str(item.get("memory_value", "")), max_len=160)
            try:
                conf = float(item.get("confidence", 0.0))
                imp = float(item.get("importance", 0.5))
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

        # 2. People & Relationship extraction (transitions, explicit introductions, aliases)
        touched_people = []
        touched_ids: set[str] = set()

        def _valid_third_party_name(raw_name: str) -> bool:
            cleaned = _clean_phrase(raw_name, max_len=50)
            if len(cleaned) < 2:
                return False
            low_tokens = [t.lower() for t in cleaned.split()]
            if not low_tokens or low_tokens[-1] in _NAME_BLACKLIST:
                return False
            if "cassandra" in low_tokens:
                return False
            return True

        own_names = {n.lower() for n in self._manager.active_profile.known_names}
        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)

        # Build synthetic recent-turn history for multi-turn pronoun & alias resolution
        recent_history: list[dict[str, str]] = [
            {"role": "user", "content": str(m)}
            for m in (recent_user_messages or ())
            if str(m or "").strip() and str(m).strip() != text
        ]

        # Extract any inline alias hints ("Aku biasa manggil dia Cici", "biasa dipanggil Din")
        inline_aliases: list[tuple[str, bool]] = []
        seen_inline_norms: set[str] = set()
        for a_pat, sets_pref in _PERSON_ALIAS_PATTERNS:
            for am in a_pat.finditer(text):
                alias_cand = _clean_phrase(am.group(1), max_len=30)
                if _valid_third_party_name(alias_cand) and alias_cand.lower() not in seen_inline_norms:
                    seen_inline_norms.add(alias_cand.lower())
                    inline_aliases.append((alias_cand, sets_pref))

        # 2A-0. Explicit alias correction ("Panggilan X bukan Y, tapi Z" / "Bukan Y, panggilannya Z")
        for corr_pat in _PERSON_ALIAS_CORRECTION_PATTERNS:
            cm = corr_pat.search(text)
            if cm:
                wrong_alias = _clean_phrase(cm.group(1), max_len=30)
                right_alias = _clean_phrase(cm.group(2), max_len=30)
                if _valid_third_party_name(wrong_alias) and _valid_third_party_name(right_alias):
                    res_corr = store.resolve_person_references(text, history=recent_history)
                    target_corr = res_corr.matched_people[0] if len(res_corr.matched_people) == 1 else None
                    if target_corr is None:
                        # Try resolving directly by the wrong alias
                        res_wrong = store.resolve_person_references(wrong_alias)
                        if len(res_wrong.matched_people) == 1:
                            target_corr = res_wrong.matched_people[0]
                    if target_corr is not None:
                        try:
                            store.remove_person_alias(target_corr.person_id, wrong_alias)
                            updated_p = store.add_person_alias(
                                target_corr.person_id,
                                right_alias,
                                set_as_preferred=True,
                                source="explicit_user_alias_correction",
                                source_request_id=source_request_id,
                            )
                            if updated_p.person_id not in touched_ids:
                                touched_ids.add(updated_p.person_id)
                                touched_people.append(updated_p)
                                people_count += 1
                        except Exception as exc:
                            logger.debug("Alias correction skipped: %s", exc)
                break

        # 2A. Relationship transitions ("aku sama Nabila sudah putus")
        for pat, new_rel, new_status, note in _RELATIONSHIP_TRANSITION_PATTERNS:
            for m in pat.finditer(text):
                nm = _clean_phrase(m.group(1), max_len=50)
                if _valid_third_party_name(nm):
                    try:
                        p, _act = store.upsert_person(
                            canonical_name=nm,
                            relationship_to_user=new_rel,
                            relationship_status=new_status,
                            context_note=note,
                            source_request_id=source_request_id,
                            confidence=0.92,
                            now_utc=now_utc,
                        )
                        if p.person_id not in touched_ids:
                            touched_ids.add(p.person_id)
                            touched_people.append(p)
                            people_count += 1
                    except Exception as exc:
                        logger.debug("Person transition skipped: %s", exc)

        # 2B. Explicit role + name introductions
        for pattern_group in (_PERSON_ROLE_BEFORE_NAME_PATTERNS, _PERSON_NAME_BEFORE_ROLE_PATTERNS):
            for pat, rel, disamb in pattern_group:
                for m in pat.finditer(text):
                    nm = _clean_phrase(m.group(1), max_len=50)
                    if not _valid_third_party_name(nm):
                        continue
                    # "Aku Cici pacarnya Aris": the active user is not a third party
                    if pattern_group is _PERSON_NAME_BEFORE_ROLE_PATTERNS and nm.lower() in own_names:
                        continue
                    aliases_for_person = [
                        a for a, _sp in inline_aliases if a.lower() != nm.lower()
                    ]
                    pref_ref = next(
                        (a for a, sp in inline_aliases if sp and a.lower() != nm.lower()),
                        None,
                    )
                    try:
                        p, _act = store.upsert_person(
                            canonical_name=nm,
                            relationship_to_user=rel,
                            aliases=aliases_for_person,
                            preferred_reference=pref_ref,
                            alias_source="explicit_user_alias",
                            relationship_status="ended" if rel == "ex_partner" else "active",
                            disambiguator=disamb,
                            source_request_id=source_request_id,
                            confidence=0.88,
                            now_utc=now_utc,
                        )
                        if p.person_id not in touched_ids:
                            touched_ids.add(p.person_id)
                            touched_people.append(p)
                            people_count += 1
                    except Exception as exc:
                        logger.debug("Person introduction skipped: %s", exc)

        # 2B-2. Explicit pair-alias statements ("Cinta itu aku panggil Cici", "Cinta dan Cici itu orang yang sama")
        for pair_pat, target_first, sets_pref in _PERSON_EXPLICIT_PAIR_ALIAS_PATTERNS:
            for pm in pair_pat.finditer(text):
                name_a = _clean_phrase(pm.group(1), max_len=40)
                name_b = _clean_phrase(pm.group(2), max_len=40)
                if not (_valid_third_party_name(name_a) and _valid_third_party_name(name_b)):
                    continue
                if name_a.lower() == name_b.lower() or own_names & {name_a.lower(), name_b.lower()}:
                    continue
                target_nm = name_a if target_first else name_b
                alias_nm = name_b if target_first else name_a
                res_t = store.resolve_person_references(target_nm)
                res_a = store.resolve_person_references(alias_nm)
                # If both already exist as separate active records, merge non-destructively!
                if (
                    len(res_t.matched_people) == 1
                    and len(res_a.matched_people) == 1
                    and res_t.matched_people[0].person_id != res_a.matched_people[0].person_id
                ):
                    try:
                        merged = store.merge_people(
                            res_t.matched_people[0].person_id,
                            res_a.matched_people[0].person_id,
                        )
                        if sets_pref:
                            merged = store.set_preferred_reference(
                                merged.person_id,
                                alias_nm,
                                source="explicit_user_alias",
                                source_request_id=source_request_id,
                            )
                        if merged.person_id not in touched_ids:
                            touched_ids.add(merged.person_id)
                            touched_people.append(merged)
                            people_count += 1
                    except Exception as exc:
                        logger.debug("Pair alias merge skipped: %s", exc)
                elif len(res_t.matched_people) == 1:
                    try:
                        updated_p = store.add_person_alias(
                            res_t.matched_people[0].person_id,
                            alias_nm,
                            set_as_preferred=sets_pref,
                            source="explicit_user_alias",
                            source_request_id=source_request_id,
                        )
                        if updated_p.person_id not in touched_ids:
                            touched_ids.add(updated_p.person_id)
                            touched_people.append(updated_p)
                            people_count += 1
                    except Exception as exc:
                        logger.debug("Pair alias link skipped: %s", exc)
                elif len(res_a.matched_people) == 1:
                    try:
                        updated_p = store.add_person_alias(
                            res_a.matched_people[0].person_id,
                            target_nm,
                            set_as_preferred=False,
                            source="explicit_user_alias",
                            source_request_id=source_request_id,
                        )
                        if updated_p.person_id not in touched_ids:
                            touched_ids.add(updated_p.person_id)
                            touched_people.append(updated_p)
                            people_count += 1
                    except Exception as exc:
                        logger.debug("Reverse pair alias link skipped: %s", exc)

        # 2C. If inline/anaphoric alias was stated ("Aku biasa manggil dia Cici") for a known person
        if inline_aliases and not touched_people:
            resolved = store.resolve_person_references(text, history=recent_history)
            if len(resolved.matched_people) == 1 and not resolved.ambiguous:
                target_p = resolved.matched_people[0]
                for alias_val, sets_pref in inline_aliases:
                    if alias_val.lower() != target_p.canonical_name.lower():
                        try:
                            target_p = store.add_person_alias(
                                target_p.person_id,
                                alias_val,
                                set_as_preferred=sets_pref,
                                source="explicit_user_alias",
                                source_request_id=source_request_id,
                            )
                            if target_p.person_id not in touched_ids:
                                touched_ids.add(target_p.person_id)
                                touched_people.append(target_p)
                                people_count += 1
                        except Exception as exc:
                            logger.debug("Inline alias update skipped: %s", exc)

        # Resolve existing people mentioned in this message (with multi-turn history!) for episode/thread linking
        linked_people = list(touched_people)
        if not linked_people:
            resolved = store.resolve_person_references(text, history=recent_history)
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
            # Also resolve people mentioned in recovered prior story context
            if not linked_people and story_source_text != text:
                resolved_prev = store.resolve_person_references(story_source_text)
                if resolved_prev.matched_people and not resolved_prev.ambiguous:
                    linked_people = list(resolved_prev.matched_people)
                    linked_pids = [p.person_id for p in linked_people]
                    linked_names = [p.canonical_name for p in linked_people]

        detected_topic: Optional[str] = None
        importance = "high" if explicit_story_save else "medium"
        sensitive_for_greeting = False

        for topic_name, pat, imp, is_sens in _EPISODE_TOPIC_RULES:
            if pat.search(story_source_text):
                detected_topic = topic_name
                importance = "high" if explicit_story_save else imp
                sensitive_for_greeting = is_sens
                break

        # If a known person is discussed with substantial narrative (>= 8 words) even without keyword
        if detected_topic is None and linked_people and len(story_source_text.split()) >= 8:
            has_story_verb = bool(
                re.search(
                    r"\b(?:kemarin|tadi|barusan|minggu\s+lalu|chat|nelpon|ketemu|bilang|ngajak|minta|cerita|bikin|buat|kepikiran|kangen|kesel|kecewa|senang|bantu)\b",
                    story_source_text,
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
            and len(story_source_text.split()) >= 14
            and _FIRST_PERSON_SUBSTANTIVE_NARRATIVE_RE.search(story_source_text)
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
        if detected_topic is None and explicit_story_save:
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

    def process_turn(
        self,
        *,
        user_message: str,
        assistant_response: Optional[str] = None,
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
        try:
            from continual_learning.memory.interaction_rules import (
                extract_interaction_rule_command,
                extract_interaction_rule_delete_command,
            )

            if (
                extract_interaction_rule_command(user_message) is not None
                or extract_interaction_rule_delete_command(user_message) is not None
            ):
                elapsed = (time.perf_counter() - start_ts) * 1000.0
                return ExtractionBatchResult(
                    source_request_id=source_request_id,
                    status="no_candidates",
                    latency_ms=round(elapsed, 2),
                    write_state="committed",
                )
        except Exception:
            pass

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

        # The app settles who is talking before a message gets here. Other callers do not, so
        # a message that says "aku Cici" must not be stored as the active person's own.
        from core.speaker_identity import names_someone_else

        if self._manager.profile_context.speaker is None and names_someone_else(
            user_message, self._manager
        ):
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

            # 4. Longitudinal M5.2/M5.3.2 Extraction (People, Episodes, Threads, Explicit Sensitive Address)
            people_saved, episodes_saved, threads_updated, sensitive_saved = (
                self._extract_and_persist_longitudinal(
                    user_message=user_message,
                    source_request_id=source_request_id,
                    now_utc=now_utc,
                    recent_user_messages=recent_user_messages,
                    explicit_story_save=explicit_story_save,
                    write_meta=write_meta,
                )
            )

            candidates = (
                self.extract_candidates(
                    user_message,
                    source_request_id=source_request_id,
                    now_utc=now_utc,
                )
                if self._manager.is_auto_memory_enabled()
                else []
            )

            if not candidates and (people_saved + episodes_saved + threads_updated + sensitive_saved) == 0:
                elapsed = (time.perf_counter() - start_ts) * 1000.0
                final_state = str(write_meta.get("write_state") or "cancelled")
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
                )

            saved: list[MemorySaveOutcome] = []
            updated: list[MemorySaveOutcome] = []
            duplicates = 0
            rejected_policy = 0
            rejected_low_conf = 0
            method_used = (
                "explicit_user_save"
                if explicit_story_save
                else (candidates[0].extraction_method if candidates else "rule_longitudinal")
            )

            for cand in candidates:
                outcome = self._manager.save_candidate(cand, now_utc=now_utc)
                if outcome.action == "created":
                    saved.append(outcome)
                elif outcome.action == "updated":
                    updated.append(outcome)
                elif outcome.action == "duplicate":
                    duplicates += 1
                elif outcome.action == "rejected_low_confidence":
                    rejected_low_conf += 1
                else:
                    rejected_policy += 1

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
            )
            return ExtractionBatchResult(
                source_request_id=source_request_id,
                status="completed",
                saved_items=tuple(saved),
                updated_items=tuple(updated),
                duplicate_count=duplicates,
                rejected_policy_count=rejected_policy,
                rejected_low_confidence_count=rejected_low_conf,
                candidates_found=total_found,
                latency_ms=round(elapsed, 2),
                people_saved=people_saved,
                episodes_saved=episodes_saved,
                threads_updated=threads_updated,
                sensitive_saved=sensitive_saved,
                write_state=str(write_meta.get("write_state") or "committed"),
                write_event_id=write_meta.get("write_event_id"),
                explicit_save_requested=explicit_story_save,
                explicit_save_committed=bool(write_meta.get("explicit_save_committed", False)),
                explicit_save_topic=write_meta.get("explicit_save_topic"),
                explicit_save_episode_id=write_meta.get("explicit_save_episode_id"),
                explicit_save_thread_id=write_meta.get("explicit_save_thread_id"),
                explicit_save_reason=write_meta.get("explicit_save_reason"),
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
