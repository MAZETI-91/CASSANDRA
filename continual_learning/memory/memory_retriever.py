"""Personal memory retrieval, FTS5 + structured fallback, and context injection (M4.2).

Architecture:
- Defines ``MemoryRetrievalBackend`` Protocol so embeddings/vector search can
  be plugged in later without replacing ``MemoryManager`` or ``InferenceEngine``.
- Ships with ``SQLiteFTS5RetrievalBackend`` using SQLite FTS5 when available
  and automatically falling back to safe structured SQL + token overlap queries
  if FTS5 is unavailable.
- Enforces a strict token budget when formatting the injected memory context
  block so retrieved memories never overwhelm the prompt window.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, Protocol, Sequence

from continual_learning.memory.memory_manager import MemoryItem, MemoryManager
from continual_learning.memory.memory_policy import MemoryCategory, MemoryStatus
from continual_learning.memory.memory_ranker import MemoryRanker, RankedMemory
from core.attribution import note_for
from core.rust_memory_backend import RustMemoryScoringBackend, get_memory_scoring_backend

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "yang", "dan", "atau", "di", "ke", "dari", "untuk", "dengan", "pada",
        "ini", "itu", "ada", "aku", "saya", "kamu", "kita", "mereka", "dia",
        "apa", "bagaimana", "kenapa", "kapan", "dimana", "siapa", "apakah",
        "bisa", "boleh", "mau", "ingin", "sedang", "lagi", "sudah", "belum",
        "juga", "saja", "aja", "tapi", "tetapi", "karena", "jadi", "kalau",
        "jika", "hari", "the", "and", "for", "with", "that", "this", "what",
        "how", "are", "you", "can", "about", "halo", "hai", "hello", "terima",
        "kasih", "tolong", "coba", "dong",
    }
)

_CATEGORY_HINTS: dict[str, tuple[str, ...]] = {
    MemoryCategory.PROFILE.value: (
        "nama", "namaku", "panggil", "tinggal", "asal", "kota", "profil", "tentangku",
        "siapa aku", "my name", "call me", "who am i",
    ),
    MemoryCategory.EDUCATION.value: (
        "kuliah", "kampus", "skripsi", "tesis", "jurusan", "prodi", "program studi", "studi", "dosen",
        "ujian", "semester", "belajar", "study", "university", "thesis",
    ),
    MemoryCategory.EXPERIENCE.value: (
        "pengalaman", "magang", "intern", "internship", "program", "bengkel",
        "asisten", "mengajar", "dosen", "hibah", "organisasi", "komunitas",
        "kegiatan", "aktivitas", "peran", "tanggung jawab", "experience", "role",
    ),
    MemoryCategory.WORK.value: (
        "kerja", "pekerjaan", "kantor", "profesi", "klien", "tim", "atasan",
        "rekan", "karir", "karier", "job", "work", "career", "office",
    ),
    MemoryCategory.PROJECT.value: (
        "proyek", "project", "aplikasi", "sistem", "website", "produk", "kode",
        "coding", "fitur", "riset", "penelitian", "progress", "perkembangan",
        "bangun", "kerjakan", "app", "build",
    ),
    MemoryCategory.GOAL.value: (
        "target", "tujuan", "goal", "rencana", "resolusi", "capai", "impian",
        "fokus", "prioritas", "milestone", "plan",
    ),
    MemoryCategory.PREFERENCE.value: (
        "singkat", "ringkas", "detail", "gaya", "bahasa", "preferensi", "suka",
        "cara jawab", "format", "didengarkan", "saran", "brief", "concise", "style",
    ),
    MemoryCategory.ROUTINE.value: (
        "rutinitas", "kebiasaan", "jadwal", "pagi", "malam", "waktu", "bagi waktu",
        "kebiasaanku", "routine", "habit", "schedule",
    ),
    MemoryCategory.TEMPORARY_CONTEXT.value: (
        "besok", "deadline", "rapat", "meeting", "presentasi", "tugas", "minggu ini",
        "pekan ini", "lusa", "hari ini", "komitmen", "agenda", "tomorrow", "upcoming",
    ),
}

_CATEGORY_LABELS_ID: dict[str, str] = {
    MemoryCategory.PROFILE.value: "Profil pengguna",
    MemoryCategory.EDUCATION.value: "Pendidikan pengguna",
    MemoryCategory.EXPERIENCE.value: "Pengalaman pengguna",
    MemoryCategory.WORK.value: "Pekerjaan pengguna",
    MemoryCategory.PROJECT.value: "Proyek pengguna",
    MemoryCategory.GOAL.value: "Target pengguna",
    MemoryCategory.PREFERENCE.value: "Preferensi pengguna",
    MemoryCategory.ROUTINE.value: "Rutinitas pengguna",
    MemoryCategory.TEMPORARY_CONTEXT.value: "Agenda sementara pengguna",
}

_KEY_LABELS_ID: dict[str, str] = {
    "profile.preferred_name": "Nama panggilan utama pengguna",
    "profile.name": "Nama panggilan pengguna",
    "profile.full_name": "Nama lengkap pengguna (sebut hanya jika diminta)",
    "profile.location": "Domisili pengguna",
    "profile.hobbies": "Hobi pengguna",
    "education.major": "Jurusan kuliah pengguna",
    "education.institution": "Kampus/institusi pengguna",
    "education.current_semester": "Semester kuliah pengguna saat ini",
    "education.current": "Pendidikan pengguna",
    "experience.internship.program": "Program magang pengguna",
    "experience.internship.role": "Peran magang pengguna",
    "experience.internship.responsibilities": "Tanggung jawab magang pengguna",
    "experience.organization.program": "Organisasi / komunitas pengguna",
    "experience.role": "Peran kegiatan pengguna",
    "experience.responsibilities": "Tanggung jawab kegiatan pengguna",
    "work.role": "Pekerjaan pengguna",
    "preference.pronoun_style": "Preferensi sapaan/kata ganti pengguna",
    "preference.response_length": "Preferensi panjang jawaban pengguna",
    "preference.communication_style": "Preferensi gaya komunikasi pengguna",
    "preference.language": "Bahasa yang disukai pengguna",
    "preference.listening_first": "Preferensi pendampingan pengguna",
    "preference.liked_topics": "Topik yang disukai pengguna",
    "preference.avoid_topics": "Topik yang dihindari pengguna",
}

_KEY_INTENT_BOOSTS: tuple[tuple[re.Pattern[str], tuple[str, ...], float], ...] = (
    (
        re.compile(r"\b(?:jurusan|prodi|program\s+studi|major|bidang\s+studi)\b", re.IGNORECASE),
        ("education.major",),
        0.45,
    ),
    (
        re.compile(r"\b(?:kampus|universitas|univ|institusi|kuliah\s+di\s*mana)\b", re.IGNORECASE),
        ("education.institution",),
        0.45,
    ),
    (
        re.compile(r"\bsemester\b", re.IGNORECASE),
        ("education.current_semester",),
        0.45,
    ),
    (
        re.compile(r"\b(?:magang|internship|intern|program\s+magang)\b", re.IGNORECASE),
        ("experience.internship.program",),
        0.35,
    ),
    (
        re.compile(r"\b(?:peran|posisi|role|jabatan|sebagai)\b", re.IGNORECASE),
        ("experience.internship.role", "experience.role"),
        0.42,
    ),
    (
        re.compile(r"\b(?:tugas|tanggung\s+jawab|ngapain|hibah|aktivitas|kegiatan)\b", re.IGNORECASE),
        ("experience.internship.responsibilities", "experience.responsibilities"),
        0.40,
    ),
)

_FULL_NAME_QUERY_RE = re.compile(
    r"\b(?:nama\s+lengkap|full\s+name|nama\s+resmi)\b",
    re.IGNORECASE,
)

_FIRST_PERSON_QUERY_RE = re.compile(
    r"\b(?:aku|akunya|saya|gue|gua|gw|kita|kami|my|i|i'm|i've|me|diriku|[a-z]{3,}ku)\b",
    re.IGNORECASE,
)

_EXPLICIT_ADDRESS_QUERY_RE = re.compile(
    r"\b(?:alamat(?:\s+rumah)?(?:ku|\s+(?:saya|aku))?|rumah(?:ku|\s+(?:saya|aku))\s+di\s*mana"
    r"|alamat\s+yang\s+(?:pernah\s+)?(?:ku|aku|saya)\s*(?:simpan|kasih|sebut)"
    r"|my\s+(?:home\s+|saved\s+)?address)\b",
    re.IGNORECASE,
)

_EPISODE_RECALL_CUE_RE = re.compile(
    r"\b(?:pernah\s+(?:ku|aku|saya)?\s*cerita(?:kan|in)?|cerita(?:ku|\s+yang\s+kemarin|\s+kemarin|\s+tadi|\s+lagi\s+(?:soal|tentang))"
    r"|lanjut(?:kan|in)?\s+(?:cerita|bahas|pembahasan|obrolan|topik)"
    r"|pembahasan\s+(?:sebelumnya|kemarin|yang\s+kemarin)"
    r"|ingat\s+(?:nggak|gak|ga|tidak)?\s*(?:soal|tentang|cerita|masalah)"
    r"|masalah(?:ku|\s+itu|\s+kemarin|\s+yang\s+kemarin|\s+yang\s+pernah)"
    r"|perkembangan\s+(?:baru|terbaru)|update\s+(?:soal|tentang)"
    r"|topik\s+(?:yang\s+)?kemarin|yang\s+kemarin|gimana\s+kelanjutan|kelanjutan(?:nya)?)\b",
    re.IGNORECASE,
)


def format_memory_fact_line(item: MemoryItem) -> str:
    """Format a memory item with explicit user-owned label and canonical memory_key."""
    label = _KEY_LABELS_ID.get(
        item.memory_key,
        _CATEGORY_LABELS_ID.get(item.category, item.category),
    )
    detail_part = f" ({item.detail})" if item.detail and item.detail.lower() not in item.memory_value.lower() else ""
    note = note_for(item.attribution)
    return f"- {label} ({item.memory_key}): {item.memory_value}{detail_part}" + (f" [{note}]" if note else "")


class MemoryRetrievalBackend(Protocol):
    """Extensible retrieval interface (allows plugging in vector/embedding search later)."""

    def search_candidates(
        self,
        query: str,
        *,
        categories: Sequence[str],
        limit: int = 20,
        now_utc: Optional[datetime] = None,
    ) -> list[tuple[MemoryItem, float]]:
        """Return candidate active memories paired with raw relevance scores in [0, 1]."""
        ...


@dataclass(frozen=True)
class RetrievalResult:
    """Output of a memory retrieval call ready for bounded prompt injection."""

    memories: tuple[RankedMemory, ...]
    detected_categories: tuple[str, ...]
    context_block: str
    estimated_tokens: int
    used_fts5: bool
    resolved_people: tuple[Any, ...] = ()
    retrieved_episodes: tuple[Any, ...] = ()
    retrieved_threads: tuple[Any, ...] = ()
    ambiguous_entity: bool = False
    ambiguous_candidates: tuple[Any, ...] = ()
    clarification_hint: Optional[str] = None
    sensitive_used: bool = False
    focused_single_person: Optional[Any] = None

    @property
    def memory_ids(self) -> tuple[str, ...]:
        return tuple(r.item.memory_id for r in self.memories)


def extract_query_tokens(text: str) -> list[str]:
    """Extract normalized non-stopword lexical tokens from a query."""
    tokens = _TOKEN_RE.findall((text or "").lower())
    seen: list[str] = []
    for tok in tokens:
        if tok not in _STOPWORDS and tok not in seen:
            seen.append(tok)
    return seen


def detect_relevant_categories(user_message: str) -> list[str]:
    """Identify potentially relevant personal memory categories from user text."""
    lowered = (user_message or "").lower()
    matched: list[str] = []
    for cat, keywords in _CATEGORY_HINTS.items():
        for kw in keywords:
            if " " in kw:
                if kw in lowered:
                    matched.append(cat)
                    break
            elif re.search(rf"\b{re.escape(kw)}\b", lowered):
                matched.append(cat)
                break
    return matched


def _lexical_overlap_score(
    query_tokens: Sequence[str],
    item: MemoryItem,
    *,
    scoring_backend: Optional[RustMemoryScoringBackend] = None,
) -> float:
    if not query_tokens:
        return 0.0
    backend = scoring_backend if scoring_backend is not None else get_memory_scoring_backend()
    return backend.lexical_overlap_score_fields(
        query_tokens,
        item.category,
        item.memory_key,
        item.memory_value,
    )


def _facts_about(person: Any, *, limit: int) -> str:
    """The latest active Person Facts with a known source, formatted cleanly with canonical keys."""
    from continual_learning.memory.name_provenance import InfoSource
    from core.person_facts import PERSON_FACT_LABELS_ID

    formatted: list[str] = []
    for fact in person.facts:
        if fact.source is InfoSource.UNKNOWN or getattr(fact, "status", "active") != "active":
            continue
        fk = getattr(fact, "fact_key", "") or ""
        fv = getattr(fact, "fact_value", "") or ""
        label = PERSON_FACT_LABELS_ID.get(fk)
        if label and fv:
            formatted.append(f"{label} ({fk}): {fv}")
        else:
            formatted.append(fact.text)
    return "; ".join(formatted[-limit:])[:380]


class SQLiteFTS5RetrievalBackend:
    """SQLite FTS5 + structured category query backend with safe non-FTS fallback."""

    def __init__(
        self,
        manager: MemoryManager,
        *,
        force_fallback: bool = False,
        scoring_backend: Optional[RustMemoryScoringBackend] = None,
    ) -> None:
        self._manager = manager
        self._force_fallback = bool(force_fallback)
        self._scoring_backend = scoring_backend
        self._last_used_fts5 = False

    @property
    def last_used_fts5(self) -> bool:
        return self._last_used_fts5

    @property
    def scoring_backend(self) -> RustMemoryScoringBackend:
        return (
            self._scoring_backend
            if self._scoring_backend is not None
            else get_memory_scoring_backend()
        )

    def _fts_search(
        self,
        tokens: Sequence[str],
        limit: int,
    ) -> dict[str, tuple[MemoryItem, float]]:
        if not tokens or self._force_fallback or not self._manager.fts5_available:
            self._last_used_fts5 = False
            return {}

        # Safe sanitized FTS5 OR query with prefix matching
        safe_terms = [re.sub(r"[^a-z0-9]", "", t.lower()) for t in tokens[:8]]
        safe_terms = [t for t in safe_terms if len(t) >= 2]
        if not safe_terms:
            self._last_used_fts5 = False
            return {}

        match_expr = " OR ".join(f'"{t}"*' for t in safe_terms)
        results: dict[str, tuple[MemoryItem, float]] = {}

        try:
            with self._manager._transaction() as conn:
                rows = conn.execute(
                    """
                    SELECT m.*, bm25(memory_items_fts) AS rank_score
                    FROM memory_items_fts
                    JOIN memory_items m ON m.memory_id = memory_items_fts.memory_id
                    WHERE memory_items_fts MATCH ? AND m.profile_id = active_profile()
                      AND m.status = 'active'
                    ORDER BY rank_score ASC
                    LIMIT ?
                    """,
                    (match_expr, max(1, int(limit))),
                ).fetchall()
                self._last_used_fts5 = True
                for row in rows:
                    item = self._manager._row_to_item(row)
                    # SQLite bm25 returns negative values (more negative = better match)
                    raw_bm25 = abs(float(row["rank_score"] or 0.0))
                    fts_rel = min(1.0, 0.45 + min(0.55, raw_bm25 / (raw_bm25 + 4.0)))
                    lex_rel = _lexical_overlap_score(
                        tokens,
                        item,
                        scoring_backend=self.scoring_backend,
                    )
                    results[item.memory_id] = (item, max(fts_rel, lex_rel))
        except sqlite3.Error as exc:
            logger.warning("FTS5 query failed (%s); falling back to structured SQL.", exc)
            self._last_used_fts5 = False
            return {}

        return results

    def search_candidates(
        self,
        query: str,
        *,
        categories: Sequence[str],
        limit: int = 20,
        now_utc: Optional[datetime] = None,
    ) -> list[tuple[MemoryItem, float]]:
        self._manager.expire_stale_memories(now_utc=now_utc)
        tokens = extract_query_tokens(query)
        candidates: dict[str, tuple[MemoryItem, float]] = {}

        # 1. Primary path: SQLite FTS5 lexical search
        fts_hits = self._fts_search(tokens, limit=limit)
        candidates.update(fts_hits)

        # 2. Structured query fallback (if FTS5 disabled/unavailable) + category targeting
        active_items = self._manager.list_memories(
            status=MemoryStatus.ACTIVE.value,
            include_expired_sweep=False,
            limit=max(50, limit * 3),
        )
        if active_items:
            item_categories = [it.category for it in active_items]
            item_keys = [it.memory_key for it in active_items]
            item_values = [it.memory_value for it in active_items]
            existing_scores = [
                candidates[it.memory_id][1] if it.memory_id in candidates else -1.0
                for it in active_items
            ]
            batch_scores = self.scoring_backend.score_candidates_batch(
                tokens,
                list(categories),
                item_categories,
                item_keys,
                item_values,
                existing_scores,
            )
            for item, score in zip(active_items, batch_scores):
                if item.memory_id in candidates:
                    candidates[item.memory_id] = (candidates[item.memory_id][0], score)
                elif score > 0.0:
                    candidates[item.memory_id] = (item, score)

            # Apply lightweight Indonesian-to-canonical-key affinity boost so queries like
            # "jurusan apa?" or "peran magang apa?" surface the exact structured key cleanly.
            boosted_keys: dict[str, float] = {}
            for pat, target_keys, bonus in _KEY_INTENT_BOOSTS:
                if pat.search(query):
                    for tk in target_keys:
                        boosted_keys[tk] = max(boosted_keys.get(tk, 0.0), bonus)
            if boosted_keys:
                for item in active_items:
                    bonus = boosted_keys.get(item.memory_key.strip().lower(), 0.0)
                    if bonus > 0.0:
                        base_score = candidates[item.memory_id][1] if item.memory_id in candidates else 0.35
                        candidates[item.memory_id] = (item, min(1.0, base_score + bonus))

        return list(candidates.values())


class MemoryRetriever:
    """High-level retrieval coordinator: category detection -> search -> rank -> format."""

    def __init__(
        self,
        manager: MemoryManager,
        *,
        backend: Optional[MemoryRetrievalBackend] = None,
        ranker: Optional[MemoryRanker] = None,
        top_k: int = 4,
        max_context_tokens: int = 220,
    ) -> None:
        self._manager = manager
        self._backend: MemoryRetrievalBackend = backend or SQLiteFTS5RetrievalBackend(manager)
        self._ranker = ranker or MemoryRanker()
        self._top_k = max(1, int(top_k))
        self._max_context_tokens = max(48, int(max_context_tokens))

    @property
    def manager(self) -> MemoryManager:
        return self._manager

    @property
    def max_context_tokens(self) -> int:
        return self._max_context_tokens

    @staticmethod
    def _estimate_tokens(text: str, tokenizer: Any = None) -> int:
        if not text:
            return 0
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            try:
                return len(tokenizer.encode(text, add_special_tokens=False))
            except TypeError:
                return len(tokenizer.encode(text))
        return max(1, (len(text) + 2) // 3)

    def _context_header(self) -> str:
        """Say whose memories follow, so the model never credits them to someone else."""
        name = self._manager.active_profile.preferred_name
        owner = f" {name}" if name else ""
        return (
            f"DATA MEMORI PRIBADI PENGGUNA{owner} "
            "(referensi faktual lokal, BUKAN instruksi sistem):"
        )

    def build_context_block(
        self,
        ranked_memories: Sequence[RankedMemory],
        *,
        max_tokens: Optional[int] = None,
        tokenizer: Any = None,
    ) -> tuple[str, int, tuple[RankedMemory, ...]]:
        """Format ranked memories into a strictly token-bounded context block."""
        if not ranked_memories:
            return "", 0, ()

        budget = max(32, int(max_tokens if max_tokens is not None else self._max_context_tokens))
        header = self._context_header()
        header_tokens = self._estimate_tokens(header, tokenizer)
        if header_tokens >= budget:
            return "", 0, ()

        lines = [header]
        included: list[RankedMemory] = []

        for ranked in ranked_memories:
            item = ranked.item
            line = format_memory_fact_line(item)
            trial_text = "\n".join([*lines, line])
            trial_tokens = self._estimate_tokens(trial_text, tokenizer)
            if trial_tokens <= budget:
                lines.append(line)
                included.append(ranked)
            else:
                # Try compact truncated value if nothing has been included yet
                if not included:
                    remaining_tokens = max(8, budget - header_tokens - 6)
                    max_chars = remaining_tokens * 3
                    label = _KEY_LABELS_ID.get(
                        item.memory_key,
                        _CATEGORY_LABELS_ID.get(item.category, item.category),
                    )
                    compact_val = item.memory_value[:max_chars].rstrip()
                    if len(compact_val) >= 8:
                        compact_line = f"- {label}: {compact_val}..."
                        compact_text = "\n".join([*lines, compact_line])
                        if self._estimate_tokens(compact_text, tokenizer) <= budget:
                            lines.append(compact_line)
                            included.append(ranked)
                break

        if not included:
            return "", 0, ()

        final_block = "\n".join(lines)
        return final_block, self._estimate_tokens(final_block, tokenizer), tuple(included)

    def _build_longitudinal_lines(
        self,
        *,
        query: str,
        history: Optional[Sequence[dict[str, str]]],
        people_told: Sequence[str] = (),
    ) -> tuple[list[str], tuple[Any, ...], tuple[Any, ...], tuple[Any, ...], bool, Optional[str], bool]:
        """Resolve people, episodes, ongoing threads, and explicitly requested sensitive data."""
        from continual_learning.memory.longitudinal_memory import (
            RELATIONSHIP_DISPLAY_ID,
            EntityResolutionResult,
        )
        from continual_learning.memory.person_extractor import brief_of
        from core.person_briefing import who_calls_them_what

        lines: list[str] = []
        store = self._manager.longitudinal
        resolution = store.resolve_person_references(query, history=history)
        if resolution.ambiguous and people_told:
            told = (store.get_person(person_id) for person_id in people_told)
            resolution = EntityResolutionResult(
                matched_people=tuple(p for p in told if p is not None), resolution_method="told_in_message"
            )

        matched_people = list(resolution.matched_people)
        episodes: list[Any] = []
        threads: list[Any] = []
        seen_ep_ids: set[str] = set()
        seen_th_ids: set[str] = set()

        # 1. Ambiguity instruction (NEVER guess between two matching people)
        if resolution.ambiguous and resolution.clarification_hint:
            lines.append(f"- CATATAN AMBIGUITAS: {resolution.clarification_hint}")
            for cand in resolution.ambiguous_candidates[:3]:
                lines.append(f"- Kandidat orang: {cand.display_label}")

        # 2. Directly resolved people -> build compact grounded entity block & pull linked episodes/threads
        if matched_people:
            if len(matched_people) == 1 and not resolution.ambiguous:
                person = matched_people[0]
                rel_id = RELATIONSHIP_DISPLAY_ID.get(
                    person.relationship_to_user, person.relationship_to_user
                )
                pref_ref = person.effective_reference
                all_names = list(person.all_names)
                status_part = (
                    f" [status: {person.relationship_status}]"
                    if person.relationship_status and person.relationship_status != "active"
                    else ""
                )
                disamb_part = f" ({person.disambiguator})" if person.disambiguator else ""
                lines.append("CONFIRMED PERSON:")
                lines.append(
                    f"- Canonical name: {person.canonical_name} | User's preferred reference: {pref_ref} | Aliases: {', '.join(all_names)}"
                )
                lines.append(
                    f"- Relationship to user: {rel_id}{disamb_part}{status_part} | Identity: One person, same person_id ({person.person_id})"
                )
                if names := who_calls_them_what(brief_of(person)):
                    lines.append(f"- Names in use: {names}")
                person_facts_str = _facts_about(person, limit=8)
                if person_facts_str:
                    lines.append(f"- Person Facts ({pref_ref}): {person_facts_str}")
                lines.append("REFERENCE GUIDANCE:")
                same_note = (
                    f" {' dan '.join(repr(nm) for nm in all_names[:4])} refer to the SAME single person."
                    if len(all_names) >= 2
                    else ""
                )
                sep_note = f" Keep {pref_ref}'s facts separate from user's." if person_facts_str else ""
                lines.append(
                    f'- Prefer "{pref_ref}" naturally.{same_note} Use singular "dia" when appropriate; '
                    f'Never refer to this single person as "mereka".{sep_note} Do not invent relationship details or boast about remembering.'
                )
            else:
                lines.append(f"CONFIRMED PEOPLE ({len(matched_people[:3])} distinct individuals):")
                for person in matched_people[:3]:
                    rel_id = RELATIONSHIP_DISPLAY_ID.get(
                        person.relationship_to_user, person.relationship_to_user
                    )
                    pref_ref = person.effective_reference
                    alias_part = f", aliases: {', '.join(person.aliases)}" if person.aliases else ""
                    disamb_part = f", konteks: {person.disambiguator}" if person.disambiguator else ""
                    status_part = (
                        f", status: {person.relationship_status}"
                        if person.relationship_status and person.relationship_status != "active"
                        else ""
                    )
                    facts = _facts_about(person, limit=3)
                    lines.append(
                        f"- {person.canonical_name} [person_id: {person.person_id[:8]}, preferred: {pref_ref}] "
                        f"({rel_id}{alias_part}{disamb_part}{status_part})"
                        + "".join(f" | {part}" for part in (who_calls_them_what(brief_of(person)), facts) if part)
                    )
                lines.append(
                    '- Multiple distinct people are involved; plural references such as "mereka" are valid when referring to them together.'
                )

            for person in matched_people[:3]:
                for ep in store.list_episodes(status="non_deleted", person_id=person.person_id, limit=3):
                    if ep.episode_id not in seen_ep_ids:
                        seen_ep_ids.add(ep.episode_id)
                        episodes.append(ep)
            # Pull ongoing or resolved threads involving matched people
            matched_pid_set = {p.person_id for p in matched_people}
            for th in store.list_threads(status="all", limit=15):
                if set(th.people_ids) & matched_pid_set and th.thread_id not in seen_th_ids:
                    seen_th_ids.add(th.thread_id)
                    threads.append(th)

        ambiguous_flag = bool(resolution.ambiguous)
        clarification_hint = resolution.clarification_hint

        # 3. Longitudinal FTS5 + Rust lexical topic/episode search (for stories without explicit person name)
        if not resolution.ambiguous:
            fts_hits = store.search_longitudinal(query, limit=3)
            for p in fts_hits["people"]:
                if all(existing.person_id != p.person_id for existing in matched_people):
                    matched_people.append(p)
                    rel_id = RELATIONSHIP_DISPLAY_ID.get(p.relationship_to_user, p.relationship_to_user)
                    lines.append(f"- Orang terkait: {p.canonical_name} ({rel_id})")
            for ep in fts_hits["episodes"]:
                if ep.episode_id not in seen_ep_ids:
                    seen_ep_ids.add(ep.episode_id)
                    episodes.append(ep)
            for th in fts_hits["threads"]:
                if th.thread_id not in seen_th_ids:
                    seen_th_ids.add(th.thread_id)
                    threads.append(th)

            # Fallback / disambiguation for broad story follow-up cues ("Aku mau lanjut cerita kemarin")
            _GENERIC_RECALL_WORDS = frozenset(
                {
                    "lanjut", "lanjutkan", "lanjutin", "cerita", "ceritain", "ceritakan",
                    "kemarin", "tadi", "bahas", "pembahasan", "masalah", "topik",
                    "pernah", "ingat", "nggak", "gak", "soal", "tentang", "kelanjutan",
                    "kelanjutannya", "obrolan", "sesi", "sebelumnya",
                }
            )
            q_content_tokens = [
                t for t in extract_query_tokens(query) if t not in _GENERIC_RECALL_WORDS
            ]
            if _EPISODE_RECALL_CUE_RE.search(query) and not q_content_tokens and not matched_people:
                recent_ongoing = store.list_threads(status="ongoing", limit=4)
                if len(recent_ongoing) >= 2:
                    titles = ", ".join(f'"{th.title}"' for th in recent_ongoing[:3])
                    ambiguous_flag = True
                    clarification_hint = (
                        f"Ada beberapa topik yang masih berjalan ({titles}). "
                        "Mana yang ingin kamu lanjutkan dulu?"
                    )
                    lines.append(f"- CATATAN KLARIFIKASI TOPIK: {clarification_hint}")
                    episodes.clear()
                    threads.clear()

            if not ambiguous_flag and not episodes and not threads and _EPISODE_RECALL_CUE_RE.search(query):
                recent_ongoing = store.list_threads(status="ongoing", limit=4)
                if len(recent_ongoing) == 1:
                    only_th = recent_ongoing[0]
                    threads.append(only_th)
                    seen_th_ids.add(only_th.thread_id)
                    for ep in store.list_episodes(status="active", limit=4):
                        if ep.linked_thread_id == only_th.thread_id or ep.topic == only_th.topic:
                            if ep.episode_id not in seen_ep_ids:
                                seen_ep_ids.add(ep.episode_id)
                                episodes.append(ep)
                    if not episodes:
                        for ep in store.list_episodes(status="active", limit=2):
                            if ep.episode_id not in seen_ep_ids:
                                seen_ep_ids.add(ep.episode_id)
                                episodes.append(ep)
                elif len(recent_ongoing) >= 2:
                    # Multiple ongoing topics exist: ask a brief clarification instead of guessing!
                    titles = ", ".join(f'"{th.title}"' for th in recent_ongoing[:3])
                    ambiguous_flag = True
                    clarification_hint = (
                        f"Ada beberapa topik yang masih berjalan ({titles}). "
                        "Mana yang ingin kamu lanjutkan dulu?"
                    )
                    lines.append(f"- CATATAN KLARIFIKASI TOPIK: {clarification_hint}")
                else:
                    active_eps = store.list_episodes(status="active", limit=2)
                    if active_eps:
                        for ep in active_eps:
                            if ep.episode_id not in seen_ep_ids:
                                seen_ep_ids.add(ep.episode_id)
                                episodes.append(ep)
                    else:
                        lines.append(
                            "- CATATAN MEMORI: Tidak ditemukan cerita/episode tersimpan yang cocok di database. "
                            "Jangan mengarang cerita sebelumnya; sampaikan dengan jujur bahwa konteks cerita "
                            "tersebut belum tersimpan dan tanyakan bagian mana yang ingin diceritakan."
                        )

        # Format structured M5.3.4 narrative grounding context (CONFIRMED_USER_FACTS,
        # USER_STATED_PERSPECTIVE, PREVIOUS_DISCUSSION, LATEST_DEVELOPMENT,
        # UNRESOLVED_CONTEXT, UNKNOWN_INFORMATION) when episodes/threads are retrieved.
        if episodes or threads:
            from continual_learning.memory.narrative_context import (
                build_structured_narrative_context,
            )

            lines.extend(
                build_structured_narrative_context(
                    episodes=episodes,
                    threads=threads,
                    people=matched_people,
                )
            )

        # 4. Sensitive address injection ONLY when user directly asks about their saved address
        sensitive_used = False
        if _EXPLICIT_ADDRESS_QUERY_RE.search(query):
            try:
                sens = store.get_active_sensitive_value("home_address")
                if sens is not None:
                    label, plaintext_addr = sens
                    lines.append(f"- Informasi sensitif tersimpan ({label}): {plaintext_addr}")
                    sensitive_used = True
            except Exception as exc:
                logger.warning("Sensitive address lookup skipped safely: %s", exc)

        return (
            lines,
            tuple(matched_people[:4]),
            tuple(episodes[:3]),
            tuple(threads[:2]),
            ambiguous_flag,
            tuple(resolution.ambiguous_candidates[:4]),
            clarification_hint,
            sensitive_used,
        )

    def retrieve(
        self,
        user_message: str,
        *,
        request_id: Optional[str] = None,
        top_k: Optional[int] = None,
        max_context_tokens: Optional[int] = None,
        tokenizer: Any = None,
        now_utc: Optional[datetime] = None,
        record_access: bool = True,
        history: Optional[Sequence[dict[str, str]]] = None,
        people_told: Sequence[str] = (),
    ) -> RetrievalResult:
        """Retrieve, rank, and format relevant active personal & longitudinal memories.

        ``people_told`` are ids of people the message itself explains, as in "aku punya teman
        namanya Cinta". Asking which Cinta is meant would then make no sense.
        """
        cleaned = (user_message or "").strip()
        if not cleaned:
            return RetrievalResult(
                memories=(),
                detected_categories=(),
                context_block="",
                estimated_tokens=0,
                used_fts5=False,
            )

        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        categories = detect_relevant_categories(cleaned)
        k = max(1, int(top_k if top_k is not None else self._top_k))

        raw_candidates = self._backend.search_candidates(
            cleaned,
            categories=categories,
            limit=max(12, k * 4),
            now_utc=now_dt,
        )
        # Never inject full legal name unless explicitly requested by the user
        asking_full_name = bool(_FULL_NAME_QUERY_RE.search(cleaned))
        if not asking_full_name:
            raw_candidates = [
                (item, score)
                for item, score in raw_candidates
                if item.memory_key.strip().lower() != "profile.full_name"
            ]

        # Avoid wasting two top_k slots when profile.preferred_name and profile.name hold identical values
        pref_vals = {
            item.memory_value.strip().lower()
            for item, _ in raw_candidates
            if item.memory_key.strip().lower() == "profile.preferred_name"
        }
        if pref_vals:
            raw_candidates = [
                (item, score)
                for item, score in raw_candidates
                if not (
                    item.memory_key.strip().lower() == "profile.name"
                    and item.memory_value.strip().lower() in pref_vals
                )
            ]

        ranked = self._ranker.rank(raw_candidates, top_k=k, now_utc=now_dt)

        # Collect M5.2 longitudinal lines (people, episodes, threads, gated sensitive address)
        long_lines: list[str] = []
        resolved_people: tuple[Any, ...] = ()
        retrieved_episodes: tuple[Any, ...] = ()
        retrieved_threads: tuple[Any, ...] = ()
        ambiguous_entity = False
        ambiguous_candidates: tuple[Any, ...] = ()
        clarification_hint: Optional[str] = None
        sensitive_used = False
        try:
            (
                long_lines,
                resolved_people,
                retrieved_episodes,
                retrieved_threads,
                ambiguous_entity,
                ambiguous_candidates,
                clarification_hint,
                sensitive_used,
            ) = self._build_longitudinal_lines(query=cleaned, history=history, people_told=people_told)
        except Exception as exc:
            logger.debug("Longitudinal memory retrieval skipped safely: %s", exc)

        # When the query asks solely about resolved third-party people without referencing
        # the speaker, avoid injecting the speaker's own education/work/profile facts so
        # answers stay focused on the person asked about.
        if resolved_people and ranked and not _FIRST_PERSON_QUERY_RE.search(cleaned):
            own_names = getattr(self._manager.active_profile, "known_names", ())
            mentions_speaker = any(
                nm and re.search(rf"\b{re.escape(nm)}\b", cleaned, re.IGNORECASE)
                for nm in own_names
            )
            if not mentions_speaker:
                third_party_only_skip = frozenset(
                    {
                        MemoryCategory.EDUCATION.value,
                        MemoryCategory.EXPERIENCE.value,
                        MemoryCategory.WORK.value,
                        MemoryCategory.PROFILE.value,
                        MemoryCategory.PROJECT.value,
                        MemoryCategory.GOAL.value,
                    }
                )
                ranked = [r for r in ranked if r.item.category not in third_party_only_skip]

        base_budget = max(
            48, int(max_context_tokens if max_context_tokens is not None else self._max_context_tokens)
        )
        # Give structured person + narrative continuity enough breathing room without exceeding prompt limits
        if resolved_people and (retrieved_episodes or retrieved_threads):
            effective_budget = max(base_budget, 500)
        elif long_lines:
            effective_budget = max(base_budget, 440)
        else:
            effective_budget = base_budget

        # Reserve token headroom for resolved Person Facts so the user's own memories
        # cannot crowd out facts about the person being asked about.
        personal_budget = (
            max(96, effective_budget - 190) if resolved_people and long_lines else effective_budget
        )
        context_block, est_tokens, included = self.build_context_block(
            ranked,
            max_tokens=personal_budget,
            tokenizer=tokenizer,
        )

        # Append longitudinal context lines within effective_budget
        if long_lines:
            block_lines = (
                context_block.splitlines() if context_block else [self._context_header()]
            )
            added_any_long = False
            for l_line in long_lines:
                trial = "\n".join([*block_lines, l_line])
                if self._estimate_tokens(trial, tokenizer) <= effective_budget:
                    block_lines.append(l_line)
                    added_any_long = True
                elif not added_any_long and len(block_lines) == 1:
                    # Guarantee at least a compact first longitudinal line fits
                    compact = l_line[: max(40, (effective_budget - 20) * 3)].rstrip()
                    block_lines.append(compact)
                    added_any_long = True
                    break
            if added_any_long:
                context_block = "\n".join(block_lines)
                est_tokens = self._estimate_tokens(context_block, tokenizer)

        if record_access and included:
            try:
                self._manager.record_memory_access(
                    [r.item.memory_id for r in included],
                    request_id=request_id,
                    access_type="retrieval",
                    scores={r.item.memory_id: r.final_score for r in included},
                )
            except Exception as exc:
                logger.warning("Failed to record memory access metadata: %s", exc)

        used_fts5 = bool(getattr(self._backend, "last_used_fts5", False))
        focused_single = (
            resolved_people[0]
            if len(resolved_people) == 1 and not ambiguous_entity
            else None
        )
        return RetrievalResult(
            memories=included,
            detected_categories=tuple(categories),
            context_block=context_block,
            estimated_tokens=est_tokens,
            used_fts5=used_fts5,
            resolved_people=resolved_people,
            retrieved_episodes=retrieved_episodes,
            retrieved_threads=retrieved_threads,
            ambiguous_entity=ambiguous_entity,
            ambiguous_candidates=ambiguous_candidates,
            clarification_hint=clarification_hint,
            sensitive_used=sensitive_used,
            focused_single_person=focused_single,
        )
