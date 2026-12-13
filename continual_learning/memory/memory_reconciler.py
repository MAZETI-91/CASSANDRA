"""Historical Memory Reconciliation engine for CASSANDRA (M5.7.1).

Scans legacy and longitudinal memory sources (Topic Threads, Episodic Memory,
existing Person Facts, and Personal Memories) to promote verified, unambiguous
factual information into the canonical structured storage without parallel
schemas, without destructive migrations, and without deleting source records.

Modes:
- ``DRY_RUN``: Read-only inspection; classifies every candidate with reasons.
- ``SAFE_APPLY``: Creates a verified SQLite backup first, promotes only safe
  verified candidates with per-item SAVEPOINT isolation, verifies DB integrity
  and foreign keys, and is strictly idempotent on repeated execution.
- ``REVIEW_REQUIRED``: Read-only filter returning only candidates that require
  human review (ambiguous subject, conflicting value, or unverified provenance).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from continual_learning.memory.fact_records import PersonFact, PersonFacts
from continual_learning.memory.longitudinal_memory import (
    EpisodeRecord,
    PersonRecord,
    ThreadRecord,
)
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import (
    MemoryCandidate,
    MemoryItem,
    MemoryManager,
    verify_database_integrity,
)
from continual_learning.memory.name_provenance import InfoSource, name_key
from continual_learning.memory.person_extractor import PersonExtractor
from core.attribution import StatementAttribution, asks_for_a_fact
from core.person_facts import (
    SINGLETON_PERSON_FACT_KEYS,
    FactStatement,
    canonical_person_fact,
    read_facts,
)
from core.person_names import is_part_of_name, mention_spans, who_is_named

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")

_NON_FACTUAL_CONJECTURE_RE = re.compile(
    r"\b(?:kayaknya|kayanya|sepertinya|mungkin|barangkali|jangan-jangan|aku\s+kira|"
    r"katanya|gosipnya|kabarnya|dengar-dengar|denger-denger|kata\s+(?:si\s+)?[A-Za-z]{2,20}|"
    r"menurut\s+(?:si\s+)?[A-Za-z]{2,20})\b",
    re.IGNORECASE,
)
_HYPOTHETICAL_RE = re.compile(
    r"^\s*(?:kalau|kalo|klo|jika|seandainya|andai|misal|misalnya|umpama|semoga)\b",
    re.IGNORECASE,
)
_TEMPORARY_MEDICAL_RE = re.compile(
    r"\b(?:fraktur|dislokasi|disokasi|patah\s+tulang|pemulihan|dirawat|opname|"
    r"rumah\s+sakit|dokter|sakit|demam|flu|alergi|penyakit|operasi|cedera|luka|obat)\b",
    re.IGNORECASE,
)
_QUESTION_FACT_CUE_RE = re.compile(
    r"\b(?:kuliah|kampus|universitas|univ|jurusan|prodi|program\s+studi|semester|"
    r"magang|kerja|pekerjaan|tinggal|asal|ulang\s*tahun|ultah|umur|usia)\b",
    re.IGNORECASE,
)
_OWNER_SELF_LABEL_RE = re.compile(r"\bpengguna\b", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_HISTORICAL_TYPO_FIXES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bbernaka\b", re.IGNORECASE), "bernama"),
    (re.compile(r"\bassis+tensi\b", re.IGNORECASE), "asisten"),
    (re.compile(r"\b(?:projek|proyek)2\b", re.IGNORECASE), "proyek-proyek"),
)
_TITLE_CASE_KEYS: frozenset[str] = frozenset({"experience.internship.program"})
_OWNER_SINGLETON_KEYS: frozenset[str] = frozenset(
    {
        "profile.name",
        "profile.preferred_name",
        "profile.full_name",
        "profile.location",
        "education.institution",
        "education.major",
        "education.current_semester",
        "work.role",
        "experience.internship.program",
        "experience.internship.role",
    }
)


class ReconciliationMode(str, Enum):
    DRY_RUN = "dry_run"
    SAFE_APPLY = "safe_apply"
    REVIEW_REQUIRED = "review_required"


class ReconciliationDecision(str, Enum):
    PROMOTE_NEW = "promote_new"
    UPDATE_EXISTING = "update_existing"
    NORMALIZE_LEGACY = "normalize_legacy"
    SKIP_DUPLICATE = "skip_duplicate"
    SKIP_OLDER_THAN_ACTIVE = "skip_older_than_active"
    REVIEW_CONFLICT = "review_conflict"
    REVIEW_AMBIGUOUS_SUBJECT = "review_ambiguous_subject"
    REVIEW_UNVERIFIED_PROVENANCE = "review_unverified_provenance"
    REJECT_NON_FACTUAL = "reject_non_factual"


@dataclass(frozen=True)
class ReconciliationCandidate:
    """Single candidate fact discovered during historical reconciliation."""

    candidate_id: str
    target_storage: str  # "person_facts" | "memory_items"
    subject_type: str  # "person" | "owner"
    subject_id: Optional[str]
    subject_name: str
    owner_id: str
    category: str
    fact_key: str
    fact_value: str
    raw_text: str
    detail: Optional[str]
    topic: str
    source_table: str
    source_record_id: str
    source_field: str
    source_request_id: Optional[str]
    source_timestamp: Optional[str]
    provenance: str
    provenance_verified: bool
    confidence: float
    decision: ReconciliationDecision
    reason_code: str
    reason_detail: str
    existing_value: Optional[str] = None
    applied_status: Optional[str] = None
    applied_error: Optional[str] = None

    @property
    def is_eligible_for_safe_apply(self) -> bool:
        return self.decision in (
            ReconciliationDecision.PROMOTE_NEW,
            ReconciliationDecision.UPDATE_EXISTING,
            ReconciliationDecision.NORMALIZE_LEGACY,
        )

    @property
    def needs_review(self) -> bool:
        return self.decision in (
            ReconciliationDecision.REVIEW_CONFLICT,
            ReconciliationDecision.REVIEW_AMBIGUOUS_SUBJECT,
            ReconciliationDecision.REVIEW_UNVERIFIED_PROVENANCE,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "target_storage": self.target_storage,
            "subject_type": self.subject_type,
            "subject_id": self.subject_id,
            "subject_name": self.subject_name,
            "owner_id": self.owner_id,
            "category": self.category,
            "fact_key": self.fact_key,
            "fact_value": self.fact_value,
            "raw_text": self.raw_text,
            "detail": self.detail,
            "topic": self.topic,
            "source_table": self.source_table,
            "source_record_id": self.source_record_id,
            "source_field": self.source_field,
            "source_request_id": self.source_request_id,
            "source_timestamp": self.source_timestamp,
            "provenance": self.provenance,
            "provenance_verified": self.provenance_verified,
            "confidence": self.confidence,
            "decision": self.decision.value,
            "reason_code": self.reason_code,
            "reason_detail": self.reason_detail,
            "existing_value": self.existing_value,
            "applied_status": self.applied_status,
            "applied_error": self.applied_error,
        }


@dataclass(frozen=True)
class ReconciliationReport:
    """Structured outcome of a reconciliation pass."""

    mode: ReconciliationMode
    db_path: str
    backup_path: Optional[str]
    integrity_ok: Optional[bool]
    foreign_key_ok: Optional[bool]
    scanned_counts: dict[str, int]
    candidates: tuple[ReconciliationCandidate, ...]
    promoted_count: int
    updated_count: int
    normalized_count: int
    skipped_duplicate_count: int
    skipped_older_count: int
    rejected_count: int
    review_required_count: int
    conflict_count: int
    failed_count: int
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "db_path": self.db_path,
            "backup_path": self.backup_path,
            "integrity_ok": self.integrity_ok,
            "foreign_key_ok": self.foreign_key_ok,
            "scanned_counts": dict(self.scanned_counts),
            "total_candidates": len(self.candidates),
            "promoted_count": self.promoted_count,
            "updated_count": self.updated_count,
            "normalized_count": self.normalized_count,
            "skipped_duplicate_count": self.skipped_duplicate_count,
            "skipped_older_count": self.skipped_older_count,
            "rejected_count": self.rejected_count,
            "review_required_count": self.review_required_count,
            "conflict_count": self.conflict_count,
            "failed_count": self.failed_count,
            "status": self.status,
            "candidates": [c.to_dict() for c in self.candidates],
        }


def _norm(value: Optional[str]) -> str:
    return _WS_RE.sub(" ", (value or "").strip().lower())


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    raw = (ts or "").strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _make_candidate_id(*parts: str) -> str:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return f"rec_{digest[:12]}"


def _category_for_key(fact_key: str) -> str:
    prefix = (fact_key or "").split(".", 1)[0].strip().lower()
    if prefix in ("education", "experience", "work", "profile", "preference", "project", "goal", "routine"):
        return prefix
    return "profile"


def _normalize_historical_value(fact_key: str, value: str) -> str:
    cleaned = _WS_RE.sub(" ", (value or "").strip())
    if not cleaned:
        return ""
    if fact_key in _TITLE_CASE_KEYS:
        words = cleaned.split()
        # Preserve acronyms (e.g. UDINUS, UNNES, ITB) while title-casing plain words like "Bengkel koding"
        return " ".join(w if w.isupper() else (w[:1].upper() + w[1:]) for w in words)
    return cleaned


def _sanitize_historical_text_for_extraction(text: str) -> str:
    """Gentle read-only cleanup for parsing archived text; never mutates stored threads/episodes."""
    out = text or ""
    for pat, repl in _HISTORICAL_TYPO_FIXES:
        out = pat.sub(repl, out)
    return out


def _restore_owner_first_person(text: str) -> str:
    """Restore ``pengguna`` -> ``aku`` for extracting owner facts from perspective-normalized summaries."""
    out = _sanitize_historical_text_for_extraction(text)
    out = _OWNER_SELF_LABEL_RE.sub("aku", out)
    out = re.sub(r"\bdirinya\b", "diriku", out, flags=re.IGNORECASE)
    return out


def _is_non_factual_clause(text: str) -> Optional[tuple[str, str]]:
    """Return ``(reason_code, reason_detail)`` if a clause is not eligible as a permanent fact."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ("empty_text", "Teks kosong.")
    if cleaned.endswith("?") or asks_for_a_fact(cleaned):
        return ("question_not_fact", "Kalimat berupa pertanyaan, bukan pernyataan faktual.")
    if _TEMPORARY_MEDICAL_RE.search(cleaned):
        return (
            "temporary_medical_context",
            "Informasi medis/kesehatan sementara tetap di memori episodik/topik, bukan fakta permanen.",
        )
    if _HYPOTHETICAL_RE.search(cleaned):
        return ("hypothetical_not_fact", "Kalimat bersifat hipotesis/pengandaian.")
    if _NON_FACTUAL_CONJECTURE_RE.search(cleaned):
        return ("conjecture_or_hearsay", "Kalimat berisi dugaan, opini, atau kabar dari pihak lain.")
    return None


def _split_sentences(text: str) -> list[str]:
    raw = (text or "").strip()
    if not raw:
        return []
    # Also split on slash-used-as-question-mark typo like "ambil prodi apa/ betul, ..."
    raw = re.sub(r"\b(apa|siapa|mana|dimana|berapa|kapan)/\s+", r"\1? ", raw, flags=re.IGNORECASE)
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(raw) if p and p.strip()]
    return parts


def create_reconciliation_backup(db_path: Path) -> Path:
    """Create and integrity-verify a SQLite online backup before SAFE_APPLY reconciliation."""
    backup_dir = db_path.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    backup_path = backup_dir / f"{db_path.stem}_pre_reconcile_{ts}.db"

    src = sqlite3.connect(str(db_path), timeout=10.0)
    dst = sqlite3.connect(str(backup_path), timeout=10.0)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()

    ok, detail = verify_database_integrity(backup_path)
    if not ok:
        raise RuntimeError(f"Backup pra-rekonsiliasi gagal verifikasi integritas: {detail}")
    return backup_path


class HistoricalMemoryReconciler:
    """Reconciles historical Topic Threads, Episodes, Person Facts, and Personal Memories."""

    def __init__(
        self,
        manager: MemoryManager,
        *,
        allow_historical_updates: bool = True,
    ) -> None:
        self._manager = manager
        self._store = manager.longitudinal
        self._extractor = MemoryExtractor(manager=manager, policy=manager.policy)
        self._people_extractor = PersonExtractor(manager=manager)
        self._allow_historical_updates = bool(allow_historical_updates)

    def reconcile(
        self,
        *,
        mode: ReconciliationMode = ReconciliationMode.DRY_RUN,
        create_backup: bool = True,
        now_utc: Optional[datetime] = None,
    ) -> ReconciliationReport:
        """Scan historical sources and optionally apply verified promotions safely."""
        if isinstance(mode, str):
            mode = ReconciliationMode(mode.strip().lower())

        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
        now_iso = now_dt.isoformat(timespec="microseconds")
        owner = self._manager.profiles.get_owner()
        owner_id = owner.profile_id
        owner_name = owner.preferred_name or owner.display_name or "Pemilik"

        # Bind active profile to owner so all scoped queries operate cleanly on owner's space
        with self._manager.profile_context.bound(owner_id):
            threads = [
                th
                for th in self._store.list_threads(status="all", limit=500)
                if th.status != "deleted"
            ]
            episodes = [
                ep
                for ep in self._store.list_episodes(status="non_deleted", limit=500)
                if ep.status != "deleted"
            ]
            people = self._store.list_people(status="active", limit=500)
            active_items = self._manager.list_memories(status="active", limit=500, include_expired_sweep=False)
            provenance_ctx = self._load_provenance_context(owner_id)

            scanned_counts = {
                "threads": len(threads),
                "episodes": len(episodes),
                "people": len(people),
                "memory_items": len(active_items),
            }

            raw_candidates: list[ReconciliationCandidate] = []

            # 1. Existing Person Facts: check legacy records needing structured normalization
            raw_candidates.extend(self._scan_existing_people_facts(people, owner_id))

            # 2. Existing Personal Memories: audit for misplaced third-party facts
            raw_candidates.extend(self._scan_existing_memory_items(active_items, people, owner_id, owner_name))

            # 3. Topic Threads (last_known_context + already_explained)
            for th in threads:
                raw_candidates.extend(
                    self._scan_thread(th, people, owner_id, owner_name, provenance_ctx)
                )

            # 4. Episodic Memories (summary, background_context, key_facts, latest_development)
            for ep in episodes:
                raw_candidates.extend(
                    self._scan_episode(ep, people, owner_id, owner_name, provenance_ctx)
                )

            # 5. Intra-run deduplication + conflict/existing DB classification
            classified = self._classify_and_deduplicate(
                raw_candidates,
                people=people,
                active_items=active_items,
            )

            if mode is ReconciliationMode.DRY_RUN:
                return self._build_report(
                    mode=mode,
                    backup_path=None,
                    integrity_ok=None,
                    foreign_key_ok=None,
                    scanned_counts=scanned_counts,
                    candidates=classified,
                    status="dry_run",
                )

            if mode is ReconciliationMode.REVIEW_REQUIRED:
                review_only = [c for c in classified if c.needs_review]
                return self._build_report(
                    mode=mode,
                    backup_path=None,
                    integrity_ok=None,
                    foreign_key_ok=None,
                    scanned_counts=scanned_counts,
                    candidates=review_only,
                    status="review_required",
                )

            # SAFE_APPLY: create verified backup BEFORE any write
            eligible = [c for c in classified if c.is_eligible_for_safe_apply]
            backup_path_str: Optional[str] = None
            if eligible and create_backup:
                backup_path_str = str(create_reconciliation_backup(self._manager.db_path))

            applied_candidates: list[ReconciliationCandidate] = []
            for cand in classified:
                if not cand.is_eligible_for_safe_apply:
                    applied_candidates.append(cand)
                    continue
                applied_candidates.append(self._apply_candidate(cand, now_dt=now_dt, now_iso=now_iso))

            integrity_ok, fk_ok = self._verify_db_post_apply()
            failed_cnt = sum(1 for c in applied_candidates if c.applied_status == "failed")
            changed_cnt = sum(
                1 for c in applied_candidates if c.applied_status in ("created", "updated", "normalized")
            )
            if not integrity_ok or not fk_ok:
                status = "failed"
            elif failed_cnt > 0:
                status = "partial_failure"
            elif changed_cnt > 0:
                status = "applied"
            else:
                status = "no_changes"

            return self._build_report(
                mode=mode,
                backup_path=backup_path_str,
                integrity_ok=integrity_ok,
                foreign_key_ok=fk_ok,
                scanned_counts=scanned_counts,
                candidates=applied_candidates,
                status=status,
            )

    # ------------------------------------------------------------------
    # Provenance verification (read-only metadata inspection)
    # ------------------------------------------------------------------

    def _load_provenance_context(self, owner_id: str) -> dict[str, Any]:
        write_events_by_req: dict[str, dict[str, Any]] = {}
        write_events_by_target: dict[str, list[dict[str, Any]]] = {}
        episode_revs_by_ep: dict[str, list[dict[str, Any]]] = {}
        episode_meta: dict[str, dict[str, Any]] = {}
        episode_people: dict[str, list[str]] = {}
        owner_launch_windows: list[tuple[datetime, Optional[datetime]]] = []
        raw_people_json: dict[str, str] = {}

        with self._manager._transaction() as conn:
            for row in conn.execute(
                "SELECT source_request_id, intent_type, target_type, target_id, state, created_at "
                "FROM memory_write_events WHERE profile_id = active_profile()"
            ).fetchall():
                d = dict(row)
                req = d.get("source_request_id")
                if req:
                    write_events_by_req[str(req)] = d
                tid = d.get("target_id")
                if tid:
                    write_events_by_target.setdefault(str(tid), []).append(d)

            for row in conn.execute(
                "SELECT episode_id, source_request_id, change_type, created_at "
                "FROM memory_episode_revisions WHERE profile_id = active_profile() ORDER BY version_number ASC"
            ).fetchall():
                d = dict(row)
                episode_revs_by_ep.setdefault(str(d["episode_id"]), []).append(d)

            for row in conn.execute(
                "SELECT episode_id, linked_thread_id, extraction_provenance, source_request_id, "
                "attribution_json, created_at, updated_at "
                "FROM memory_episodes WHERE profile_id = active_profile() AND status != 'deleted'"
            ).fetchall():
                d = dict(row)
                episode_meta[str(d["episode_id"])] = d

            for row in conn.execute(
                "SELECT episode_id, person_id FROM memory_episode_people WHERE profile_id = active_profile()"
            ).fetchall():
                episode_people.setdefault(str(row["episode_id"]), []).append(str(row["person_id"]))

            for row in conn.execute(
                "SELECT person_id, relevant_context_json FROM memory_people "
                "WHERE profile_id = active_profile() AND status = 'active'"
            ).fetchall():
                raw_people_json[str(row["person_id"])] = str(row["relevant_context_json"] or "[]")

            for row in conn.execute(
                "SELECT started_at, ended_at, identity_evidence, identity_confidence "
                "FROM conversation_sessions WHERE profile_id = active_profile()"
            ).fetchall():
                ev = str(row["identity_evidence"] or "").strip().lower()
                conf = float(row["identity_confidence"] or 0.0)
                if ev == "launch" and conf >= 0.90:
                    st = _parse_iso(row["started_at"])
                    en = _parse_iso(row["ended_at"])
                    if st is not None:
                        owner_launch_windows.append((st, en))

        return {
            "owner_id": owner_id,
            "write_events_by_req": write_events_by_req,
            "write_events_by_target": write_events_by_target,
            "episode_revs_by_ep": episode_revs_by_ep,
            "episode_meta": episode_meta,
            "episode_people": episode_people,
            "owner_launch_windows": owner_launch_windows,
            "raw_people_json": raw_people_json,
        }

    def _in_owner_launch_session(self, ts: Optional[str], ctx: Mapping[str, Any]) -> bool:
        dt = _parse_iso(ts)
        if dt is None:
            return False
        for start, end in ctx.get("owner_launch_windows", ()):
            if dt >= start and (end is None or dt <= end):
                return True
        return False

    def _verify_source_provenance(
        self,
        *,
        owner_id: str,
        source_request_id: Optional[str],
        source_timestamp: Optional[str],
        attribution_json: Optional[str],
        extraction_provenance: Optional[str],
        episode_id: Optional[str],
        thread_id: Optional[str],
        ctx: Mapping[str, Any],
    ) -> tuple[str, bool, Optional[str], Optional[str]]:
        """Return ``(provenance_label, verified_owner, effective_request_id, effective_ts)``.

        Never fabricates ``OWNER_STATEMENT`` if origin cannot be proven from local audit trails.
        """
        eff_req = source_request_id
        eff_ts = source_timestamp

        # 1. Reject explicitly non-owner or hearsay/conjecture attribution
        attr = StatementAttribution.from_json(attribution_json)
        if attr is not None:
            if attr.speaker_id and attr.speaker_id != owner_id:
                return (InfoSource.SPEAKER_STATEMENT.value, False, eff_req, eff_ts)
            if attr.basis.value == "hearsay" or attr.stance.value in ("conjecture", "opinion"):
                return (InfoSource.RECONCILED_MEMORY.value, False, eff_req, eff_ts)
            if attr.speaker_id == owner_id and attr.speaker_confidence >= 0.85:
                return (InfoSource.OWNER_STATEMENT.value, True, eff_req, eff_ts)

        # 2. Check direct committed write event for source_request_id
        we_by_req = ctx.get("write_events_by_req", {})
        if eff_req and eff_req in we_by_req:
            ev = we_by_req[eff_req]
            if ev.get("state") == "committed" and ev.get("intent_type") in (
                "explicit_story_save",
                "explicit_memory_save",
                "automatic_extraction",
            ):
                return (InfoSource.OWNER_STATEMENT.value, True, eff_req, eff_ts or ev.get("created_at"))

        # 3. Check linked episode provenance & revisions (for threads linked to an episode)
        ep_meta = ctx.get("episode_meta", {})
        linked_eps: list[dict[str, Any]] = []
        if episode_id and episode_id in ep_meta:
            linked_eps.append(ep_meta[episode_id])
        elif thread_id:
            linked_eps = [m for m in ep_meta.values() if m.get("linked_thread_id") == thread_id]

        for em in linked_eps:
            em_attr = StatementAttribution.from_json(em.get("attribution_json"))
            if em_attr is not None:
                if em_attr.speaker_id and em_attr.speaker_id != owner_id:
                    return (InfoSource.SPEAKER_STATEMENT.value, False, eff_req, eff_ts)
                if em_attr.basis.value == "hearsay" or em_attr.stance.value in ("conjecture", "opinion"):
                    return (InfoSource.RECONCILED_MEMORY.value, False, eff_req, eff_ts)
                if em_attr.speaker_id == owner_id and em_attr.speaker_confidence >= 0.85:
                    return (
                        InfoSource.OWNER_STATEMENT.value,
                        True,
                        eff_req or em.get("source_request_id"),
                        eff_ts or em.get("created_at"),
                    )

            ep_id_cur = str(em.get("episode_id") or "")
            we_list = ctx.get("write_events_by_target", {}).get(ep_id_cur, [])
            committed_we = [w for w in we_list if w.get("state") == "committed"]
            if em.get("extraction_provenance") == "explicit_user_save" and (
                committed_we or em.get("source_request_id")
            ):
                best_req = eff_req or (committed_we[0].get("source_request_id") if committed_we else em.get("source_request_id"))
                best_ts = eff_ts or (committed_we[0].get("created_at") if committed_we else em.get("created_at"))
                return (InfoSource.OWNER_STATEMENT.value, True, best_req, best_ts)

        # 4. Direct explicit_user_save on episode with source_request_id
        if extraction_provenance == "explicit_user_save" and eff_req:
            return (InfoSource.OWNER_STATEMENT.value, True, eff_req, eff_ts)

        # 5. Verified owner launch session window + non-empty source_request_id
        if eff_req and self._in_owner_launch_session(eff_ts, ctx):
            return (InfoSource.OWNER_STATEMENT.value, True, eff_req, eff_ts)

        # Cannot prove origin came from owner -> NEVER fabricate OWNER_STATEMENT!
        return (InfoSource.RECONCILED_MEMORY.value, False, eff_req, eff_ts)

    # ------------------------------------------------------------------
    # Source Scanners
    # ------------------------------------------------------------------

    def _scan_existing_people_facts(
        self, people: Sequence[PersonRecord], owner_id: str
    ) -> list[ReconciliationCandidate]:
        """Detect legacy PersonFact JSON items missing explicit canonical fact_key/fact_value."""
        found: list[ReconciliationCandidate] = []
        with self._manager._transaction() as conn:
            raw_map = {
                str(r["person_id"]): str(r["relevant_context_json"] or "[]")
                for r in conn.execute(
                    "SELECT person_id, relevant_context_json FROM memory_people "
                    "WHERE profile_id = active_profile() AND status = 'active'"
                ).fetchall()
            }
        for person in people:
            raw_json = raw_map.get(person.person_id, "[]")
            try:
                raw_entries = json.loads(raw_json)
            except (TypeError, ValueError, json.JSONDecodeError):
                raw_entries = []
            if not isinstance(raw_entries, list):
                continue
            for idx, entry in enumerate(raw_entries):
                fact = PersonFact.of(entry)
                if fact is None or not fact.fact_key:
                    continue
                needs_struct = isinstance(entry, str) or (
                    isinstance(entry, dict)
                    and (not entry.get("fact_key") or not entry.get("fact_value") or not entry.get("status"))
                )
                if needs_struct:
                    found.append(
                        ReconciliationCandidate(
                            candidate_id=_make_candidate_id(
                                "norm", person.person_id, fact.fact_key, _norm(fact.fact_value)
                            ),
                            target_storage="person_facts",
                            subject_type="person",
                            subject_id=person.person_id,
                            subject_name=person.canonical_name,
                            owner_id=owner_id,
                            category=_category_for_key(fact.fact_key),
                            fact_key=fact.fact_key,
                            fact_value=fact.fact_value or fact.text,
                            raw_text=fact.text,
                            detail=None,
                            topic=fact.topic,
                            source_table="memory_people",
                            source_record_id=person.person_id,
                            source_field=f"relevant_context_json[{idx}]",
                            source_request_id=fact.source_request_id,
                            source_timestamp=fact.told_at,
                            provenance=fact.source.value,
                            provenance_verified=fact.source.is_owner,
                            confidence=fact.confidence,
                            decision=ReconciliationDecision.NORMALIZE_LEGACY,
                            reason_code="legacy_person_fact_normalization",
                            reason_detail="Fakta orang lama belum memiliki field fact_key/fact_value/status eksplisit di JSON.",
                            existing_value=fact.fact_value or fact.text,
                        )
                    )
        return found

    def _scan_existing_memory_items(
        self,
        active_items: Sequence[MemoryItem],
        people: Sequence[PersonRecord],
        owner_id: str,
        owner_name: str,
    ) -> list[ReconciliationCandidate]:
        """Flag any active owner memory_item whose recorded attribution points to another person."""
        found: list[ReconciliationCandidate] = []
        owner_key = name_key(owner_name)
        for item in active_items:
            attr = StatementAttribution.from_json(item.attribution)
            if attr is None or not attr.subjects:
                continue
            subj_keys = {name_key(s) for s in attr.subjects if s}
            if owner_key in subj_keys:
                continue
            matched_others = [
                p for p in people if any(name_key(n) in subj_keys for n in p.all_names)
            ]
            if matched_others:
                target = matched_others[0] if len(matched_others) == 1 else None
                found.append(
                    ReconciliationCandidate(
                        candidate_id=_make_candidate_id(
                            "misplaced", item.memory_id, item.memory_key, _norm(item.memory_value)
                        ),
                        target_storage="person_facts",
                        subject_type="person",
                        subject_id=target.person_id if target else None,
                        subject_name=target.canonical_name if target else ", ".join(attr.subjects),
                        owner_id=owner_id,
                        category=item.category,
                        fact_key=item.memory_key,
                        fact_value=item.memory_value,
                        raw_text=item.memory_value,
                        detail=item.detail,
                        topic="",
                        source_table="memory_items",
                        source_record_id=item.memory_id,
                        source_field="memory_value",
                        source_request_id=item.source_request_id,
                        source_timestamp=item.updated_at,
                        provenance=InfoSource.RECONCILED_MEMORY.value,
                        provenance_verified=False,
                        confidence=item.confidence,
                        decision=ReconciliationDecision.REVIEW_AMBIGUOUS_SUBJECT,
                        reason_code="misplaced_third_party_memory_item",
                        reason_detail=(
                            f"Item {item.memory_key} berada di memory_items pemilik namun "
                            f"attribution menunjuk subjek lain ({', '.join(attr.subjects)})."
                        ),
                        existing_value=item.memory_value,
                    )
                )
        return found

    def _scan_thread(
        self,
        thread: ThreadRecord,
        people: Sequence[PersonRecord],
        owner_id: str,
        owner_name: str,
        ctx: Mapping[str, Any],
    ) -> list[ReconciliationCandidate]:
        provenance, verified, eff_req, eff_ts = self._verify_source_provenance(
            owner_id=owner_id,
            source_request_id=thread.source_request_id,
            source_timestamp=thread.first_discussed_at or thread.created_at,
            attribution_json=None,
            extraction_provenance=None,
            episode_id=None,
            thread_id=thread.thread_id,
            ctx=ctx,
        )
        snippets: list[tuple[str, str, Optional[str], Optional[str]]] = []
        seen_snips: set[str] = set()
        last_norm = _norm(thread.last_known_context)
        # Prefer original revision request_id for earlier already_explained items when available
        early_req = eff_req
        linked_eps = [
            m for m in ctx.get("episode_meta", {}).values() if m.get("linked_thread_id") == thread.thread_id
        ]
        if linked_eps:
            ep_id0 = str(linked_eps[0].get("episode_id") or "")
            revs = ctx.get("episode_revs_by_ep", {}).get(ep_id0, [])
            first_ts_dt = _parse_iso(thread.first_discussed_at or thread.created_at)
            if first_ts_dt is not None:
                for rev in revs:
                    rdt = _parse_iso(rev.get("created_at"))
                    if rdt is not None and abs((rdt - first_ts_dt).total_seconds()) <= 5 and rev.get("source_request_id"):
                        early_req = str(rev["source_request_id"])
                        break

        for idx, explained in enumerate(thread.already_explained):
            clean = (explained or "").strip()
            cnorm = _norm(clean)
            if not clean or cnorm in seen_snips:
                continue
            # Skip 180-char truncated prefix copies of last_known_context (full text is scanned below)
            if last_norm and last_norm.startswith(cnorm) and len(last_norm) > len(cnorm):
                continue
            seen_snips.add(cnorm)
            item_req = early_req if idx == 0 else eff_req
            item_ts = (thread.first_discussed_at or thread.created_at) if idx == 0 else (thread.last_discussed_at or thread.updated_at)
            snippets.append((f"already_explained_json[{idx}]", clean, item_ts, item_req))
        if thread.last_known_context and last_norm not in seen_snips:
            snippets.append(
                (
                    "last_known_context",
                    thread.last_known_context.strip(),
                    thread.last_discussed_at or thread.updated_at,
                    eff_req,
                )
            )

        out: list[ReconciliationCandidate] = []
        for field_name, snippet, snip_ts, snip_req in snippets:
            out.extend(
                self._extract_candidates_from_snippet(
                    snippet=snippet,
                    people=people,
                    linked_person_ids=thread.people_ids,
                    owner_id=owner_id,
                    owner_name=owner_name,
                    source_table="memory_threads",
                    source_record_id=thread.thread_id,
                    source_field=field_name,
                    source_request_id=snip_req,
                    source_timestamp=snip_ts or eff_ts,
                    provenance=provenance,
                    provenance_verified=verified,
                )
            )
        return out

    def _scan_episode(
        self,
        episode: EpisodeRecord,
        people: Sequence[PersonRecord],
        owner_id: str,
        owner_name: str,
        ctx: Mapping[str, Any],
    ) -> list[ReconciliationCandidate]:
        ep_meta = ctx.get("episode_meta", {}).get(episode.episode_id, {})
        provenance, verified, eff_req, eff_ts = self._verify_source_provenance(
            owner_id=owner_id,
            source_request_id=episode.source_request_id,
            source_timestamp=episode.created_at,
            attribution_json=ep_meta.get("attribution_json"),
            extraction_provenance=episode.extraction_provenance,
            episode_id=episode.episode_id,
            thread_id=episode.linked_thread_id,
            ctx=ctx,
        )
        linked_pids = tuple(ctx.get("episode_people", {}).get(episode.episode_id, ()))

        # Build ordered snippet list: join key_facts with newline so each item stays its own sentence
        # while preserving Q -> "dia ..." sequential context via prior_sentences.
        snippets: list[tuple[str, str]] = []
        seen_snips: set[str] = set()
        if episode.key_facts:
            joined_kf = "\n".join(k.strip() for k in episode.key_facts if k and k.strip())
            if joined_kf:
                seen_snips.add(_norm(joined_kf))
                snippets.append(("key_facts_json", joined_kf))
        for field_name, text in (
            ("summary", episode.summary),
            ("background_context", episode.background_context or ""),
            ("latest_development", episode.latest_development or ""),
        ):
            clean = (text or "").strip()
            if clean and _norm(clean) not in seen_snips:
                seen_snips.add(_norm(clean))
                snippets.append((field_name, clean))

        out: list[ReconciliationCandidate] = []
        for field_name, snippet in snippets:
            out.extend(
                self._extract_candidates_from_snippet(
                    snippet=snippet,
                    people=people,
                    linked_person_ids=linked_pids,
                    owner_id=owner_id,
                    owner_name=owner_name,
                    source_table="memory_episodes",
                    source_record_id=episode.episode_id,
                    source_field=field_name,
                    source_request_id=eff_req,
                    source_timestamp=eff_ts or episode.created_at,
                    provenance=provenance,
                    provenance_verified=verified,
                )
            )
        return out

    # ------------------------------------------------------------------
    # Snippet Extraction & Strict Subject Attribution
    # ------------------------------------------------------------------

    def _extract_candidates_from_snippet(
        self,
        *,
        snippet: str,
        people: Sequence[PersonRecord],
        linked_person_ids: Sequence[str],
        owner_id: str,
        owner_name: str,
        source_table: str,
        source_record_id: str,
        source_field: str,
        source_request_id: Optional[str],
        source_timestamp: Optional[str],
        provenance: str,
        provenance_verified: bool,
    ) -> list[ReconciliationCandidate]:
        results: list[ReconciliationCandidate] = []
        sentences = _split_sentences(snippet)
        if not sentences:
            return results

        # Collect all known person names (canonical + aliases + unambiguous first names)
        all_known_names: list[str] = []
        seen_kn: set[str] = set()
        for p in people:
            for nm in p.all_names:
                nk = name_key(nm)
                if nk and nk not in seen_kn:
                    seen_kn.add(nk)
                    all_known_names.append(nm)
                if " " in nm:
                    first = nm.split()[0]
                    fk = first.lower()
                    if len(first) >= 2 and fk not in seen_kn:
                        seen_kn.add(fk)
                        all_known_names.append(first)

        prior_sentences: list[str] = []
        for sent in sentences:
            # 1. Check hard safety policy first
            policy_violation = self._manager.policy.contains_sensitive_or_prohibited_content(sent)
            if policy_violation is not None:
                results.append(
                    ReconciliationCandidate(
                        candidate_id=_make_candidate_id(
                            "pol", source_table, source_record_id, source_field, _norm(sent)
                        ),
                        target_storage="memory_items",
                        subject_type="owner",
                        subject_id=None,
                        subject_name="",
                        owner_id=owner_id,
                        category="policy",
                        fact_key="",
                        fact_value="",
                        raw_text=sent[:140],
                        detail=None,
                        topic="",
                        source_table=source_table,
                        source_record_id=source_record_id,
                        source_field=source_field,
                        source_request_id=source_request_id,
                        source_timestamp=source_timestamp,
                        provenance=provenance,
                        provenance_verified=provenance_verified,
                        confidence=0.0,
                        decision=ReconciliationDecision.REJECT_NON_FACTUAL,
                        reason_code=policy_violation[0],
                        reason_detail=policy_violation[1],
                    )
                )
                prior_sentences.append(sent)
                continue

            # 2. Check non-factual eligibility (questions, conjecture, hearsay, hypothetical, temporary medical)
            non_fact = _is_non_factual_clause(sent)
            if non_fact is not None:
                # Only log non-factual rejection for snippets that mention an attribute/fact cue (keeps audit readable)
                if _QUESTION_FACT_CUE_RE.search(sent) or non_fact[0] in (
                    "temporary_medical_context",
                    "conjecture_or_hearsay",
                    "hypothetical_not_fact",
                ):
                    results.append(
                        ReconciliationCandidate(
                            candidate_id=_make_candidate_id(
                                "rej", source_table, source_record_id, source_field, _norm(sent)
                            ),
                            target_storage="person_facts" if linked_person_ids else "memory_items",
                            subject_type="person" if linked_person_ids else "owner",
                            subject_id=linked_person_ids[0] if len(linked_person_ids) == 1 else None,
                            subject_name="",
                            owner_id=owner_id,
                            category="non_factual",
                            fact_key="",
                            fact_value="",
                            raw_text=sent[:140],
                            detail=None,
                            topic="",
                            source_table=source_table,
                            source_record_id=source_record_id,
                            source_field=source_field,
                            source_request_id=source_request_id,
                            source_timestamp=source_timestamp,
                            provenance=provenance,
                            provenance_verified=provenance_verified,
                            confidence=0.0,
                            decision=ReconciliationDecision.REJECT_NON_FACTUAL,
                            reason_code=non_fact[0],
                            reason_detail=non_fact[1],
                        )
                    )
                prior_sentences.append(sent)
                continue

            # 3. Extract Person Facts (strict entity resolution & ambiguity check)
            if people:
                results.extend(
                    self._extract_person_facts_from_sentence(
                        sent=sent,
                        prior_sentences=prior_sentences,
                        people=people,
                        all_known_names=all_known_names,
                        linked_person_ids=linked_person_ids,
                        owner_id=owner_id,
                        source_table=source_table,
                        source_record_id=source_record_id,
                        source_field=source_field,
                        source_request_id=source_request_id,
                        source_timestamp=source_timestamp,
                        provenance=provenance,
                        provenance_verified=provenance_verified,
                    )
                )

            # 4. Extract Owner Personal Facts (restoring "pengguna" -> "aku" for owner-owned records)
            results.extend(
                self._extract_owner_facts_from_sentence(
                    sent=sent,
                    prior_sentences=prior_sentences,
                    owner_id=owner_id,
                    owner_name=owner_name,
                    source_table=source_table,
                    source_record_id=source_record_id,
                    source_field=source_field,
                    source_request_id=source_request_id,
                    source_timestamp=source_timestamp,
                    provenance=provenance,
                    provenance_verified=provenance_verified,
                )
            )
            prior_sentences.append(sent)

        return results

    def _extract_person_facts_from_sentence(
        self,
        *,
        sent: str,
        prior_sentences: Sequence[str],
        people: Sequence[PersonRecord],
        all_known_names: Sequence[str],
        linked_person_ids: Sequence[str],
        owner_id: str,
        source_table: str,
        source_record_id: str,
        source_field: str,
        source_request_id: Optional[str],
        source_timestamp: Optional[str],
        provenance: str,
        provenance_verified: bool,
    ) -> list[ReconciliationCandidate]:
        out: list[ReconciliationCandidate] = []
        raw_facts = read_facts(sent, known_names=all_known_names)
        if not raw_facts:
            return out

        # Run PersonExtractor.read() for high-precision resolution
        resolved_news = self._people_extractor.read(sent, recent_user_messages=list(prior_sentences)[-4:])
        resolved_map: dict[tuple[int, int, str], PersonRecord] = {}
        people_by_id = {p.person_id: p for p in people}
        for news in resolved_news:
            if news.person_id and news.person_id in people_by_id:
                p_obj = people_by_id[news.person_id]
                for f in news.facts:
                    resolved_map[(f.start, f.end, f.topic)] = p_obj

        for fact in raw_facts:
            fact_key, fact_value = fact.fact_key, fact.fact_value
            if not fact_key:
                fact_key, fact_value = canonical_person_fact(fact.topic, fact.text)
            if not fact_key or not fact_value:
                continue

            # Skip nuanced traits extracted from truncated narrative summaries
            if fact_key == "profile.trait" and "…" in sent:
                continue

            target_person = resolved_map.get((fact.start, fact.end, fact.topic))
            ambiguous_reason: Optional[str] = None

            if target_person is None:
                # Inspect WHY PersonExtractor did not resolve it:
                if fact.about:
                    matches = [
                        p
                        for p in people
                        if any(
                            name_key(n) == name_key(fact.about) or is_part_of_name(fact.about, n)
                            for n in p.all_names
                        )
                    ]
                    if len(matches) > 1:
                        ambiguous_reason = (
                            f"Nama '{fact.about}' cocok dengan {len(matches)} profil berbeda "
                            f"({', '.join(p.canonical_name for p in matches)})."
                        )
                    elif len(matches) == 1:
                        target_person = matches[0]
                elif fact.about_relation:
                    matches = [p for p in people if p.relationship_to_user == fact.about_relation]
                    if len(matches) > 1:
                        ambiguous_reason = (
                            f"Relasi '{fact.about_relation}' cocok dengan {len(matches)} orang berbeda."
                        )
                    elif len(matches) == 1:
                        target_person = matches[0]
                else:
                    # Pronoun "dia": check if multiple people appeared in snippet or prior context!
                    context_text = " ".join([*prior_sentences[-2:], sent])
                    mentioned_indices = who_is_named(context_text, [p.all_names for p in people])
                    mentioned_people = [people[idx] for idx, _ in mentioned_indices]
                    if len(mentioned_people) > 1:
                        ambiguous_reason = (
                            "Kata ganti 'dia' ambigu karena lebih dari satu orang disebut "
                            f"({', '.join(p.canonical_name for p in mentioned_people)})."
                        )
                    elif len(mentioned_people) == 1:
                        target_person = mentioned_people[0]
                    elif len(linked_person_ids) == 1 and linked_person_ids[0] in people_by_id:
                        target_person = people_by_id[linked_person_ids[0]]
                    else:
                        ambiguous_reason = "Subjek kata ganti 'dia' tidak dapat dipastikan."

            # Additional safety: if multiple people share a first name used in fact.about
            if target_person is not None and fact.about:
                name_matches = [
                    p
                    for p in people
                    if any(
                        name_key(n) == name_key(fact.about) or is_part_of_name(fact.about, n)
                        for n in p.all_names
                    )
                ]
                if len(name_matches) > 1:
                    target_person = None
                    ambiguous_reason = (
                        f"Nama '{fact.about}' ambigu antara "
                        f"{', '.join(p.canonical_name for p in name_matches)}."
                    )

            clean_val = _normalize_historical_value(fact_key, fact_value)

            if target_person is None:
                out.append(
                    ReconciliationCandidate(
                        candidate_id=_make_candidate_id(
                            "ambig", source_table, source_record_id, fact_key, _norm(clean_val)
                        ),
                        target_storage="person_facts",
                        subject_type="person",
                        subject_id=None,
                        subject_name=fact.about or fact.about_relation or "unknown",
                        owner_id=owner_id,
                        category=_category_for_key(fact_key),
                        fact_key=fact_key,
                        fact_value=clean_val,
                        raw_text=fact.text,
                        detail=None,
                        topic=fact.topic,
                        source_table=source_table,
                        source_record_id=source_record_id,
                        source_field=source_field,
                        source_request_id=source_request_id,
                        source_timestamp=source_timestamp,
                        provenance=provenance,
                        provenance_verified=provenance_verified,
                        confidence=0.0,
                        decision=ReconciliationDecision.REVIEW_AMBIGUOUS_SUBJECT,
                        reason_code="ambiguous_subject",
                        reason_detail=ambiguous_reason or "Subjek fakta tidak dapat dipastikan.",
                    )
                )
                continue

            if not provenance_verified:
                out.append(
                    ReconciliationCandidate(
                        candidate_id=_make_candidate_id(
                            "unver", target_person.person_id, fact_key, _norm(clean_val)
                        ),
                        target_storage="person_facts",
                        subject_type="person",
                        subject_id=target_person.person_id,
                        subject_name=target_person.canonical_name,
                        owner_id=owner_id,
                        category=_category_for_key(fact_key),
                        fact_key=fact_key,
                        fact_value=clean_val,
                        raw_text=fact.text,
                        detail=None,
                        topic=fact.topic,
                        source_table=source_table,
                        source_record_id=source_record_id,
                        source_field=source_field,
                        source_request_id=source_request_id,
                        source_timestamp=source_timestamp,
                        provenance=provenance,
                        provenance_verified=False,
                        confidence=0.70,
                        decision=ReconciliationDecision.REVIEW_UNVERIFIED_PROVENANCE,
                        reason_code="unverified_provenance",
                        reason_detail=(
                            "Sumber asli pernyataan pemilik tidak dapat dibuktikan; "
                            "tidak boleh dipromosikan otomatis sebagai OWNER_STATEMENT."
                        ),
                    )
                )
                continue

            out.append(
                ReconciliationCandidate(
                    candidate_id=_make_candidate_id(
                        "pf", target_person.person_id, fact_key, _norm(clean_val)
                    ),
                    target_storage="person_facts",
                    subject_type="person",
                    subject_id=target_person.person_id,
                    subject_name=target_person.canonical_name,
                    owner_id=owner_id,
                    category=_category_for_key(fact_key),
                    fact_key=fact_key,
                    fact_value=clean_val,
                    raw_text=fact.text,
                    detail=None,
                    topic=fact.topic,
                    source_table=source_table,
                    source_record_id=source_record_id,
                    source_field=source_field,
                    source_request_id=source_request_id,
                    source_timestamp=source_timestamp,
                    provenance=provenance,
                    provenance_verified=True,
                    confidence=0.90,
                    decision=ReconciliationDecision.PROMOTE_NEW,
                    reason_code="verified_person_fact",
                    reason_detail=(
                        f"Fakta terverifikasi milik {target_person.canonical_name} "
                        f"({fact_key} = {clean_val}) dari {source_table}."
                    ),
                )
            )
        return out

    def _extract_owner_facts_from_sentence(
        self,
        *,
        sent: str,
        prior_sentences: Sequence[str],
        owner_id: str,
        owner_name: str,
        source_table: str,
        source_record_id: str,
        source_field: str,
        source_request_id: Optional[str],
        source_timestamp: Optional[str],
        provenance: str,
        provenance_verified: bool,
    ) -> list[ReconciliationCandidate]:
        out: list[ReconciliationCandidate] = []
        restored = _restore_owner_first_person(sent)
        restored_prior = [_restore_owner_first_person(p) for p in prior_sentences[-4:]]
        extracted = self._extractor.extract_candidates(
            restored,
            source_request_id=source_request_id,
            recent_user_messages=restored_prior,
        )
        for cand in extracted:
            # Never promote temporary_context from old historical threads/episodes
            if cand.category == "temporary_context":
                continue
            # Never promote clipped/ellipsis-truncated values from old episode summaries
            if "…" in cand.memory_value or cand.memory_value.endswith("..."):
                continue
            clean_val = _normalize_historical_value(cand.memory_key, cand.memory_value)
            if not clean_val:
                continue

            # Validate against MemoryPolicy before accepting
            policy_dec = self._manager.policy.evaluate(
                category=cand.category,
                memory_key=cand.memory_key,
                memory_value=clean_val,
                confidence=cand.confidence,
                source_utterance=restored,
            )
            if not policy_dec.allowed:
                out.append(
                    ReconciliationCandidate(
                        candidate_id=_make_candidate_id(
                            "pol_own", owner_id, cand.memory_key, _norm(clean_val)
                        ),
                        target_storage="memory_items",
                        subject_type="owner",
                        subject_id=owner_id,
                        subject_name=owner_name,
                        owner_id=owner_id,
                        category=cand.category,
                        fact_key=cand.memory_key,
                        fact_value=clean_val,
                        raw_text=sent[:140],
                        detail=cand.detail,
                        topic="",
                        source_table=source_table,
                        source_record_id=source_record_id,
                        source_field=source_field,
                        source_request_id=source_request_id,
                        source_timestamp=source_timestamp,
                        provenance=provenance,
                        provenance_verified=provenance_verified,
                        confidence=cand.confidence,
                        decision=ReconciliationDecision.REJECT_NON_FACTUAL,
                        reason_code=policy_dec.reason_code,
                        reason_detail=policy_dec.reason_detail,
                    )
                )
                continue

            if not provenance_verified:
                out.append(
                    ReconciliationCandidate(
                        candidate_id=_make_candidate_id(
                            "unver_own", owner_id, cand.memory_key, _norm(clean_val)
                        ),
                        target_storage="memory_items",
                        subject_type="owner",
                        subject_id=owner_id,
                        subject_name=owner_name,
                        owner_id=owner_id,
                        category=cand.category,
                        fact_key=cand.memory_key,
                        fact_value=clean_val,
                        raw_text=sent[:140],
                        detail=cand.detail,
                        topic="",
                        source_table=source_table,
                        source_record_id=source_record_id,
                        source_field=source_field,
                        source_request_id=source_request_id,
                        source_timestamp=source_timestamp,
                        provenance=provenance,
                        provenance_verified=False,
                        confidence=cand.confidence,
                        decision=ReconciliationDecision.REVIEW_UNVERIFIED_PROVENANCE,
                        reason_code="unverified_provenance",
                        reason_detail=(
                            "Sumber asli fakta pemilik tidak dapat dibuktikan; "
                            "perlu peninjauan sebelum dipromosikan."
                        ),
                    )
                )
                continue

            out.append(
                ReconciliationCandidate(
                    candidate_id=_make_candidate_id("own", owner_id, cand.memory_key, _norm(clean_val)),
                    target_storage="memory_items",
                    subject_type="owner",
                    subject_id=owner_id,
                    subject_name=owner_name,
                    owner_id=owner_id,
                    category=cand.category,
                    fact_key=cand.memory_key,
                    fact_value=clean_val,
                    raw_text=sent[:140],
                    detail=cand.detail,
                    topic="",
                    source_table=source_table,
                    source_record_id=source_record_id,
                    source_field=source_field,
                    source_request_id=source_request_id,
                    source_timestamp=source_timestamp,
                    provenance=provenance,
                    provenance_verified=True,
                    confidence=cand.confidence,
                    decision=ReconciliationDecision.PROMOTE_NEW,
                    reason_code="verified_owner_fact",
                    reason_detail=(
                        f"Fakta terverifikasi milik {owner_name} "
                        f"({cand.memory_key} = {clean_val}) dari {source_table}."
                    ),
                )
            )
        return out

    # ------------------------------------------------------------------
    # Deduplication & Conflict Resolution
    # ------------------------------------------------------------------

    def _classify_and_deduplicate(
        self,
        raw_candidates: Sequence[ReconciliationCandidate],
        *,
        people: Sequence[PersonRecord],
        active_items: Sequence[MemoryItem],
    ) -> list[ReconciliationCandidate]:
        people_by_id = {p.person_id: p for p in people}
        active_items_by_key: dict[str, MemoryItem] = {
            item.memory_key.strip().lower(): item for item in active_items
        }

        # 1. Deduplicate identical (target_storage, subject_id, fact_key, normalized_fact_value) across sources
        # Prefer verified provenance, non-empty detail, richer value, and newer timestamp.
        deduped: list[ReconciliationCandidate] = []
        seen_sig: dict[tuple[str, Optional[str], str, str, str], int] = {}

        for cand in raw_candidates:
            if cand.decision in (
                ReconciliationDecision.REJECT_NON_FACTUAL,
                ReconciliationDecision.REVIEW_AMBIGUOUS_SUBJECT,
            ):
                sig = (cand.decision.value, cand.subject_id, cand.fact_key, _norm(cand.fact_value), _norm(cand.raw_text))
                if sig in seen_sig:
                    continue
                seen_sig[sig] = len(deduped)
                deduped.append(cand)
                continue

            if cand.decision is ReconciliationDecision.NORMALIZE_LEGACY:
                sig = ("normalize", cand.subject_id, cand.fact_key, _norm(cand.fact_value), "")
                if sig not in seen_sig:
                    seen_sig[sig] = len(deduped)
                    deduped.append(cand)
                continue

            sig = (cand.target_storage, cand.subject_id, cand.fact_key.lower(), _norm(cand.fact_value), "")
            if sig in seen_sig:
                prev_idx = seen_sig[sig]
                prev = deduped[prev_idx]
                # Keep the candidate with stronger provenance / detail / newer timestamp
                better_prov = cand.provenance_verified and not prev.provenance_verified
                better_detail = bool(cand.detail and not prev.detail)
                prev_dt = _parse_iso(prev.source_timestamp)
                cand_dt = _parse_iso(cand.source_timestamp)
                newer = cand_dt is not None and (prev_dt is None or cand_dt > prev_dt)
                if better_prov or (cand.provenance_verified == prev.provenance_verified and (better_detail or newer)):
                    merged = replace(cand, detail=cand.detail or prev.detail)
                    deduped[prev_idx] = merged
                elif prev.detail is None and cand.detail is not None:
                    deduped[prev_idx] = replace(prev, detail=cand.detail)
                continue

            seen_sig[sig] = len(deduped)
            deduped.append(cand)

        # 2. Detect intra-run conflicting candidates for the same singleton (target_storage, subject_id, fact_key)
        slot_groups: dict[tuple[str, str, str], list[int]] = {}
        for idx, cand in enumerate(deduped):
            if cand.decision is not ReconciliationDecision.PROMOTE_NEW or not cand.subject_id:
                continue
            fk = cand.fact_key.lower()
            is_singleton = (
                fk in SINGLETON_PERSON_FACT_KEYS
                if cand.target_storage == "person_facts"
                else fk in _OWNER_SINGLETON_KEYS
            )
            if is_singleton:
                slot_groups.setdefault((cand.target_storage, cand.subject_id, fk), []).append(idx)

        for _slot, indices in slot_groups.items():
            if len(indices) <= 1:
                continue
            # If a generic unnamed fallback (value == detail) coexists with a named program
            # carrying the same detail, subsume the generic fallback cleanly rather than flagging conflict.
            richer_details = {
                _norm(deduped[i].detail)
                for i in indices
                if deduped[i].detail and _norm(deduped[i].fact_value) != _norm(deduped[i].detail)
            }
            active_indices: list[int] = []
            for idx in indices:
                c = deduped[idx]
                if richer_details and _norm(c.fact_value) in richer_details:
                    deduped[idx] = replace(
                        c,
                        decision=ReconciliationDecision.SKIP_DUPLICATE,
                        reason_code="subsumed_by_richer_named_fact",
                        reason_detail="Label generik tercakup oleh kandidat bernama lengkap yang lebih spesifik.",
                    )
                else:
                    active_indices.append(idx)
            if len(active_indices) <= 1:
                continue
            indices = active_indices
            # Sort by timestamp: if one is strictly newer and verified, older ones skip; if tied/missing -> conflict!
            timed = [(idx, _parse_iso(deduped[idx].source_timestamp)) for idx in indices]
            if any(dt is None for _, dt in timed):
                for idx in indices:
                    c = deduped[idx]
                    others = [deduped[j].fact_value for j in indices if j != idx]
                    deduped[idx] = replace(
                        c,
                        decision=ReconciliationDecision.REVIEW_CONFLICT,
                        reason_code="conflicting_historical_values",
                        reason_detail=f"Nilai historis bertentangan ({c.fact_value} vs {', '.join(others)}) tanpa urutan waktu pasti.",
                    )
                continue
            timed.sort(key=lambda pair: pair[1])  # type: ignore[arg-type,return-value]
            newest_idx, newest_dt = timed[-1]
            second_dt = timed[-2][1]
            if newest_dt == second_dt:
                for idx in indices:
                    c = deduped[idx]
                    others = [deduped[j].fact_value for j in indices if j != idx]
                    deduped[idx] = replace(
                        c,
                        decision=ReconciliationDecision.REVIEW_CONFLICT,
                        reason_code="conflicting_same_timestamp",
                        reason_detail=f"Konflik nilai pada timestamp yang sama ({c.fact_value} vs {', '.join(others)}).",
                    )
            else:
                for idx, _dt in timed[:-1]:
                    c = deduped[idx]
                    deduped[idx] = replace(
                        c,
                        decision=ReconciliationDecision.SKIP_OLDER_THAN_ACTIVE,
                        reason_code="superseded_by_newer_historical_fact",
                        reason_detail=f"Terdapat fakta historis yang lebih baru ({deduped[newest_idx].fact_value}).",
                        existing_value=deduped[newest_idx].fact_value,
                    )

        # 3. Compare against existing active DB records (dedup + conflict protection)
        final: list[ReconciliationCandidate] = []
        for cand in deduped:
            if cand.decision is not ReconciliationDecision.PROMOTE_NEW:
                final.append(cand)
                continue

            if cand.target_storage == "person_facts" and cand.subject_id in people_by_id:
                person = people_by_id[cand.subject_id]
                final.append(self._resolve_against_person(cand, person))
            elif cand.target_storage == "memory_items":
                existing = active_items_by_key.get(cand.fact_key.lower())
                final.append(self._resolve_against_memory_item(cand, existing))
            else:
                final.append(cand)

        return final

    def _resolve_against_person(
        self, cand: ReconciliationCandidate, person: PersonRecord
    ) -> ReconciliationCandidate:
        fk = cand.fact_key.lower()
        # Check exact duplicate on (person_id, fact_key, normalized_fact_value) or raw text
        for existing in person.facts:
            if existing.status != "active":
                continue
            if (
                existing.fact_key.lower() == fk and _norm(existing.fact_value or existing.text) == _norm(cand.fact_value)
            ) or _norm(existing.text) == _norm(cand.raw_text):
                return replace(
                    cand,
                    decision=ReconciliationDecision.SKIP_DUPLICATE,
                    reason_code="already_exists_in_person_facts",
                    reason_detail=f"Fakta {cand.fact_key} = {cand.fact_value} sudah tersimpan aktif pada {person.canonical_name}.",
                    existing_value=existing.fact_value or existing.text,
                )

        if fk not in SINGLETON_PERSON_FACT_KEYS:
            return cand

        existing_slot = person.get_fact(fk)
        if existing_slot is None:
            return cand

        existing_val = existing_slot.fact_value or existing_slot.text
        # Never overwrite manual OWNER_EDIT automatically
        if existing_slot.source is InfoSource.OWNER_EDIT:
            return replace(
                cand,
                decision=ReconciliationDecision.REVIEW_CONFLICT,
                reason_code="conflict_with_owner_manual_edit",
                reason_detail=(
                    f"Fakta aktif '{existing_val}' diedit manual oleh pemilik; "
                    f"nilai historis '{cand.fact_value}' ditandai untuk pemeriksaan."
                ),
                existing_value=existing_val,
            )

        src_dt = _parse_iso(cand.source_timestamp)
        ex_dt = _parse_iso(existing_slot.told_at)

        if src_dt is not None and ex_dt is not None:
            if src_dt < ex_dt:
                return replace(
                    cand,
                    decision=ReconciliationDecision.SKIP_OLDER_THAN_ACTIVE,
                    reason_code="older_than_active_person_fact",
                    reason_detail=(
                        f"Nilai historis '{cand.fact_value}' lebih lama dibanding fakta aktif '{existing_val}'."
                    ),
                    existing_value=existing_val,
                )
            if src_dt > ex_dt and self._allow_historical_updates and cand.provenance_verified:
                return replace(
                    cand,
                    decision=ReconciliationDecision.UPDATE_EXISTING,
                    reason_code="newer_verified_person_fact",
                    reason_detail=(
                        f"Memperbarui {cand.fact_key} dari '{existing_val}' ke '{cand.fact_value}' "
                        "(riwayat lama tetap dipertahankan)."
                    ),
                    existing_value=existing_val,
                )

        return replace(
            cand,
            decision=ReconciliationDecision.REVIEW_CONFLICT,
            reason_code="conflicting_active_person_fact",
            reason_detail=(
                f"Konflik nilai untuk {cand.fact_key}: aktif='{existing_val}' vs historis='{cand.fact_value}'."
            ),
            existing_value=existing_val,
        )

    def _resolve_against_memory_item(
        self, cand: ReconciliationCandidate, existing: Optional[MemoryItem]
    ) -> ReconciliationCandidate:
        if existing is None:
            return cand
        if _norm(existing.memory_value) == _norm(cand.fact_value):
            return replace(
                cand,
                decision=ReconciliationDecision.SKIP_DUPLICATE,
                reason_code="already_exists_in_memory_items",
                reason_detail=f"Memori {cand.fact_key} = {cand.fact_value} sudah tersimpan aktif.",
                existing_value=existing.memory_value,
            )

        if existing.privacy_class == "user_edited_local":
            return replace(
                cand,
                decision=ReconciliationDecision.REVIEW_CONFLICT,
                reason_code="conflict_with_user_edited_memory",
                reason_detail=(
                    f"Memori aktif '{existing.memory_value}' diedit manual pengguna; "
                    f"nilai historis '{cand.fact_value}' perlu pemeriksaan."
                ),
                existing_value=existing.memory_value,
            )

        src_dt = _parse_iso(cand.source_timestamp)
        ex_dt = _parse_iso(existing.updated_at or existing.created_at)
        if src_dt is not None and ex_dt is not None:
            if src_dt < ex_dt:
                return replace(
                    cand,
                    decision=ReconciliationDecision.SKIP_OLDER_THAN_ACTIVE,
                    reason_code="older_than_active_memory_item",
                    reason_detail=(
                        f"Nilai historis '{cand.fact_value}' lebih lama dibanding memori aktif '{existing.memory_value}'."
                    ),
                    existing_value=existing.memory_value,
                )
            if src_dt > ex_dt and self._allow_historical_updates and cand.provenance_verified:
                return replace(
                    cand,
                    decision=ReconciliationDecision.UPDATE_EXISTING,
                    reason_code="newer_verified_owner_memory",
                    reason_detail=(
                        f"Memperbarui {cand.fact_key} dari '{existing.memory_value}' ke '{cand.fact_value}'."
                    ),
                    existing_value=existing.memory_value,
                )

        return replace(
            cand,
            decision=ReconciliationDecision.REVIEW_CONFLICT,
            reason_code="conflicting_active_memory_item",
            reason_detail=(
                f"Konflik nilai untuk {cand.fact_key}: aktif='{existing.memory_value}' vs historis='{cand.fact_value}'."
            ),
            existing_value=existing.memory_value,
        )

    # ------------------------------------------------------------------
    # Safe Application & Post-Apply Verification
    # ------------------------------------------------------------------

    def _apply_candidate(
        self,
        cand: ReconciliationCandidate,
        *,
        now_dt: datetime,
        now_iso: str,
    ) -> ReconciliationCandidate:
        try:
            if cand.decision is ReconciliationDecision.NORMALIZE_LEGACY and cand.subject_id:
                changed = self._store.normalize_person_facts(cand.subject_id, now_utc=now_dt)
                return replace(cand, applied_status="normalized" if changed else "skipped")

            if cand.target_storage == "person_facts" and cand.subject_id:
                src_enum = (
                    InfoSource.OWNER_STATEMENT
                    if cand.provenance == InfoSource.OWNER_STATEMENT.value
                    else InfoSource.RECONCILED_MEMORY
                )
                reconciled_meta = {
                    "source_table": cand.source_table,
                    "source_record_id": cand.source_record_id,
                    "source_field": cand.source_field,
                    "source_request_id": cand.source_request_id,
                    "provenance_verified": cand.provenance_verified,
                    "reconciled_at": now_iso,
                }
                action = self._store.note_reconciled_fact(
                    cand.subject_id,
                    text=cand.raw_text,
                    topic=cand.topic,
                    fact_key=cand.fact_key,
                    fact_value=cand.fact_value,
                    source=src_enum,
                    source_request_id=cand.source_request_id,
                    told_at=cand.source_timestamp or now_iso,
                    confidence=cand.confidence,
                    reconciled_from=reconciled_meta,
                    now_utc=now_dt,
                )
                return replace(cand, applied_status="skipped" if action == "duplicate" else action)

            if cand.target_storage == "memory_items":
                attr = StatementAttribution(
                    speaker=cand.subject_name,
                    speaker_id=cand.owner_id,
                    subjects=(cand.subject_name,),
                    said_at=cand.source_timestamp or now_iso,
                    speaker_confidence=1.0 if cand.provenance_verified else 0.7,
                )
                batch_res = self._manager.save_candidates_batch(
                    [
                        MemoryCandidate(
                            category=cand.category,
                            memory_key=cand.fact_key,
                            memory_value=cand.fact_value,
                            detail=cand.detail,
                            confidence=cand.confidence,
                            importance=0.80,
                            source_request_id=cand.source_request_id,
                            extraction_method="historical_reconciliation",
                            source_utterance=cand.raw_text,
                            attribution=attr.to_json(),
                        )
                    ],
                    now_utc=now_dt,
                )
                if batch_res.failed_count > 0 or batch_res.rejected_count > 0:
                    first_err = batch_res.failed_items[0] if batch_res.failed_items else None
                    err_msg = first_err.reason_detail if first_err else "Gagal menyimpan item rekonsiliasi."
                    return replace(cand, applied_status="failed", applied_error=err_msg)
                if batch_res.created_count > 0:
                    return replace(cand, applied_status="created")
                if batch_res.updated_count > 0:
                    return replace(cand, applied_status="updated")
                return replace(cand, applied_status="skipped")

            return replace(cand, applied_status="skipped")
        except Exception as exc:
            logger.warning(
                "Historical reconciliation item failed safely (id=%s, key=%s): %s",
                cand.candidate_id,
                cand.fact_key,
                exc,
            )
            return replace(cand, applied_status="failed", applied_error=f"{type(exc).__name__}: {exc}")

    def _verify_db_post_apply(self) -> tuple[bool, bool]:
        ok_int, _ = verify_database_integrity(self._manager.db_path)
        fk_ok = False
        conn = sqlite3.connect(str(self._manager.db_path), timeout=10.0)
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            fk_rows = conn.execute("PRAGMA foreign_key_check").fetchall()
            fk_ok = len(fk_rows) == 0
        finally:
            conn.close()
        return ok_int, fk_ok

    def _build_report(
        self,
        *,
        mode: ReconciliationMode,
        backup_path: Optional[str],
        integrity_ok: Optional[bool],
        foreign_key_ok: Optional[bool],
        scanned_counts: dict[str, int],
        candidates: Sequence[ReconciliationCandidate],
        status: str,
    ) -> ReconciliationReport:
        if mode is ReconciliationMode.SAFE_APPLY:
            promoted = sum(1 for c in candidates if c.applied_status == "created")
            updated = sum(1 for c in candidates if c.applied_status == "updated")
            normalized = sum(1 for c in candidates if c.applied_status == "normalized")
            failed = sum(1 for c in candidates if c.applied_status == "failed")
        else:
            promoted = sum(1 for c in candidates if c.decision is ReconciliationDecision.PROMOTE_NEW)
            updated = sum(1 for c in candidates if c.decision is ReconciliationDecision.UPDATE_EXISTING)
            normalized = sum(1 for c in candidates if c.decision is ReconciliationDecision.NORMALIZE_LEGACY)
            failed = 0

        return ReconciliationReport(
            mode=mode,
            db_path=str(self._manager.db_path),
            backup_path=backup_path,
            integrity_ok=integrity_ok,
            foreign_key_ok=foreign_key_ok,
            scanned_counts=scanned_counts,
            candidates=tuple(candidates),
            promoted_count=promoted,
            updated_count=updated,
            normalized_count=normalized,
            skipped_duplicate_count=sum(
                1 for c in candidates if c.decision is ReconciliationDecision.SKIP_DUPLICATE
            ),
            skipped_older_count=sum(
                1 for c in candidates if c.decision is ReconciliationDecision.SKIP_OLDER_THAN_ACTIVE
            ),
            rejected_count=sum(
                1 for c in candidates if c.decision is ReconciliationDecision.REJECT_NON_FACTUAL
            ),
            review_required_count=sum(1 for c in candidates if c.needs_review),
            conflict_count=sum(
                1 for c in candidates if c.decision is ReconciliationDecision.REVIEW_CONFLICT
            ),
            failed_count=failed,
            status=status,
        )


def _cli(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="CASSANDRA Historical Memory Reconciler (M5.7.1)")
    parser.add_argument("--db", default="data/cassandra.db", help="Path to SQLite database.")
    parser.add_argument(
        "--mode",
        choices=[m.value for m in ReconciliationMode],
        default=ReconciliationMode.DRY_RUN.value,
        help="Reconciliation execution mode.",
    )
    parser.add_argument("--no-backup", action="store_true", help="Skip backup creation (testing only).")
    args = parser.parse_args(argv)

    mgr = MemoryManager(db_path=Path(args.db))
    reconciler = HistoricalMemoryReconciler(mgr)
    report = reconciler.reconcile(
        mode=ReconciliationMode(args.mode),
        create_backup=not args.no_backup,
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.status != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(_cli())
