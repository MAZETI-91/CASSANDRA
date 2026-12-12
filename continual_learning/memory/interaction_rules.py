"""Persistent deterministic interaction rules and pre-inference InteractionRuleEngine (M5.3.4).

Stores user-configured behavioral rules in SQLite (``interaction_rules`` table,
schema v6) so they load reliably across complete desktop restarts and execute
deterministically BEFORE LLM generation without appending commentary.

Zero hardcoded trigger/response phrases exist in this module.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Optional

from continual_learning.memory.memory_policy import MemoryPolicy

if TYPE_CHECKING:
    from continual_learning.memory.memory_manager import MemoryManager

logger = logging.getLogger("cassandra.interaction_rules")

RULE_CREATE_LIFECYCLE: tuple[str, ...] = (
    "received",
    "extracting",
    "validated",
    "saving",
    "committed",
    "loaded",
)
RULE_DELETE_LIFECYCLE: tuple[str, ...] = (
    "delete_requested",
    "database_deleted",
    "runtime_cache_invalidated",
    "deletion_confirmed",
)

_WS_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"[^\w\s]", re.UNICODE)

_HYPOTHETICAL_PREFIX_RE = re.compile(
    r"^\s*(?:misalnya|contohnya|seandainya|umpamanya|for\s+example|hypothetically)\b",
    re.IGNORECASE,
)

_EXPLICIT_PERSIST_CUE_RE = re.compile(
    r"\b(?:simpan|ingat|wajib|harus|selalu|setiap\s+kali|tiap\s+kali|tiap\b|mulai\s+sekarang|"
    r"sesi\s+(?:berikutnya|selanjutnya)|save|remember|must|always|whenever)\b",
    re.IGNORECASE,
)

# Quoted-first patterns (most accurate: handles multi-sentence instructions cleanly)
_RULE_CREATE_QUOTED_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Indonesian: "tiap aku kirim prompt 'X' kamu wajib jawab 'Y'..."
    re.compile(
        r"\b(?:kalau|kalo|jika|apabila|setiap\s+kali|tiap\s+kali|setiap|tiap)\s+"
        r"(?:aku|saya|gue|pengguna)\s+"
        r"(?:bilang|ketik|mengetik|kirim|mengirim|ngomong|sebut|tulis|menulis)\s+"
        r"(?:(?:prompt|pesan|kata|frasa|kalimat|teks)\s+)?"
        r"[\"'`“”‘’]([^\"'`“”‘’\n]{1,80})[\"'`“”‘’]\s*"
        r"(?:[,:;]|\s+maka)?\s*(?:kamu\s+)?(?:(?:wajib|harus|mesti|tolong)\s+)?"
        r"(?:jawab(?:lah)?|menjawab|balas(?:lah)?|membalas|respon(?:s)?)\s+"
        r"(?:(?:dengan|persis|tepat)\s+)*"
        r"[\"'`“”‘’]([^\"'`“”‘’\n]{1,160})[\"'`“”‘’]",
        re.IGNORECASE,
    ),
    # English: "Whenever I send the prompt 'X', you must respond 'Y'..."
    re.compile(
        r"\b(?:when|if|whenever)\s+i\s+"
        r"(?:say|type|send|write)\s+"
        r"(?:(?:the\s+)?(?:prompt|message|phrase|word|text)\s+)?"
        r"[\"'`“”‘’]([^\"'`“”‘’\n]{1,80})[\"'`“”‘’]\s*"
        r"(?:[,:;]|\s+then)?\s*(?:you\s+)?(?:(?:must|should|always)\s+)?"
        r"(?:respond|reply|answer)\s+"
        r"(?:(?:with|exactly)\s+)*"
        r"[\"'`“”‘’]([^\"'`“”‘’\n]{1,160})[\"'`“”‘’]",
        re.IGNORECASE,
    ),
)

# Unquoted fallback patterns (stops cleanly before trailing save/continuation clause)
_RULE_CREATE_UNQUOTED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:kalau|kalo|jika|apabila|setiap\s+kali|tiap\s+kali|setiap|tiap)\s+"
        r"(?:aku|saya|gue|pengguna)\s+"
        r"(?:bilang|ketik|mengetik|kirim|mengirim|ngomong|sebut|tulis|menulis)\s+"
        r"(?:(?:prompt|pesan|kata|frasa|kalimat|teks)\s+)?"
        r"([^\"'`\n,.;:!?]{1,60}?)\s*"
        r"(?:[,:;]|\s+maka)\s*(?:kamu\s+)?(?:(?:wajib|harus|mesti|tolong)\s+)?"
        r"(?:jawab(?:lah)?|menjawab|balas(?:lah)?|membalas|respon(?:s)?)\s+"
        r"(?:(?:dengan|persis|tepat)\s+)*"
        r"([^\"'`\n,.;!?]{1,100})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:when|if|whenever)\s+i\s+"
        r"(?:say|type|send|write)\s+"
        r"(?:(?:the\s+)?(?:prompt|message|phrase|word|text)\s+)?"
        r"([^\"'`\n,.;:!?]{1,60}?)\s*"
        r"(?:[,:;]|\s+then)\s*(?:you\s+)?(?:(?:must|should|always)\s+)?"
        r"(?:respond|reply|answer)\s+"
        r"(?:(?:with|exactly)\s+)*"
        r"([^\"'`\n,.;!?]{1,100})",
        re.IGNORECASE,
    ),
)

_RULE_DELETE_RE = re.compile(
    r"\b(?:hapus|lupakan|nonaktifkan|matikan)\s+(?:aturan|rule)\s+(?:kalau\s+aku\s+bilang\s+)?"
    r"[\"'`“”‘’]?([^\"'`“”‘’\n]{1,80}?)[\"'`“”‘’]?\s*[.!]?$",
    re.IGNORECASE,
)


def _utc_now_iso(now_utc: Optional[datetime] = None) -> str:
    dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)
    return dt.isoformat(timespec="microseconds")


def normalize_rule_trigger(text: str, *, normalize_punctuation: bool = True) -> str:
    """Normalize a trigger or user message for whole-message deterministic matching."""
    cleaned = (text or "").strip().lower()
    if normalize_punctuation:
        cleaned = _PUNCT_STRIP_RE.sub(" ", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def extract_interaction_rule_command(text: str) -> Optional[tuple[str, str]]:
    """Parse an explicit user instruction defining a phrase_response interaction rule.

    Handles both quoted multi-sentence instructions (e.g., trailing "Save this
    instruction for the next session.") and clean unquoted instructions, while
    ignoring hypothetical examples. Returns ``(trigger_text, response_text)`` or ``None``.
    """
    cleaned = (text or "").strip()
    if len(cleaned) < 8:
        return None
    if _HYPOTHETICAL_PREFIX_RE.search(cleaned) and not _EXPLICIT_PERSIST_CUE_RE.search(cleaned):
        return None

    for pat in _RULE_CREATE_QUOTED_PATTERNS:
        m = pat.search(cleaned)
        if m:
            trigger = _WS_RE.sub(" ", (m.group(1) or "").strip())
            response = _WS_RE.sub(" ", (m.group(2) or "").strip())
            if trigger and response:
                return (trigger, response)

    for pat in _RULE_CREATE_UNQUOTED_PATTERNS:
        m = pat.search(cleaned)
        if m:
            trigger = _WS_RE.sub(" ", (m.group(1) or "").strip()).strip("\"'` .,!?")
            response = _WS_RE.sub(" ", (m.group(2) or "").strip()).strip("\"'` ")
            if trigger and response:
                return (trigger, response)

    return None


def extract_interaction_rule_delete_command(text: str) -> Optional[str]:
    """Parse an explicit user instruction removing/disabling an interaction rule."""
    m = _RULE_DELETE_RE.search((text or "").strip())
    if not m:
        return None
    target = _WS_RE.sub(" ", (m.group(1) or "").strip()).strip("\"'`“”‘’ .,!?")
    return target or None


@dataclass(frozen=True)
class InteractionRule:
    """A persistent deterministic interaction rule stored in SQLite."""

    rule_id: str
    rule_type: str
    trigger_text: str
    normalized_trigger: str
    response_text: str
    match_mode: str
    normalize_punctuation: bool
    enabled: bool
    source_request_id: Optional[str]
    created_at: str
    updated_at: str
    user_scope: str = "default"
    trigger_mode: str = "exact"
    action_type: str = "fixed_response"
    priority: int = 100
    scope: str = "global"
    source_provenance: str = "explicit_user_instruction"
    last_triggered_at: Optional[str] = None
    trigger_count: int = 0
    persistence_status: str = "committed"


@dataclass(frozen=True)
class RuleEvaluationResult:
    """Outcome of running InteractionRuleEngine before LLM generation."""

    matched: bool
    rule: Optional[InteractionRule] = None
    response_text: Optional[str] = None
    llm_skipped: bool = False
    execution_path: str = "normal_llm"
    active_rule_count: int = 0
    conflict: bool = False
    conflicting_rules: tuple[InteractionRule, ...] = ()
    diagnostics: dict[str, Any] = None  # type: ignore[assignment]


class InteractionRuleStore:
    """SQLite-backed single source of truth for persistent deterministic interaction rules."""

    def __init__(self, memory_manager: "MemoryManager") -> None:
        self._mm = memory_manager
        self._change_listeners: list[Callable[[str, Optional[str]], None]] = []

    def register_change_listener(
        self, listener: Callable[[str, Optional[str]], None]
    ) -> None:
        if listener not in self._change_listeners:
            self._change_listeners.append(listener)

    def _notify_changed(self, event: str, rule_id: Optional[str] = None) -> None:
        for listener in list(self._change_listeners):
            try:
                listener(event, rule_id)
            except Exception as exc:
                logger.warning("Rule change listener failed (%s): %s", event, exc)

    def get_db_signature(self) -> tuple[int, str, int, int]:
        """Lightweight SQLite consistency fingerprint for cache validation."""
        with self._mm._transaction() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS cnt,
                    COALESCE(MAX(updated_at), '') AS max_upd,
                    COALESCE(SUM(CASE WHEN enabled = 1 THEN 1 ELSE 0 END), 0) AS enabled_cnt,
                    COALESCE(SUM(COALESCE(trigger_count, 0)), 0) AS trig_sum
                FROM interaction_rules
                WHERE profile_id = active_profile()
                """
            ).fetchone()
        return (
            int(row["cnt"]),
            str(row["max_upd"]),
            int(row["enabled_cnt"]),
            int(row["trig_sum"]),
        )

    @property
    def policy(self) -> MemoryPolicy:
        return self._mm.policy

    @staticmethod
    def _row_to_rule(row: Any) -> InteractionRule:
        keys = set(row.keys()) if hasattr(row, "keys") else set()
        return InteractionRule(
            rule_id=str(row["rule_id"]),
            rule_type=str(row["rule_type"]),
            trigger_text=str(row["trigger_text"]),
            normalized_trigger=str(row["normalized_trigger"]),
            response_text=str(row["response_text"]),
            match_mode=str(row["match_mode"]),
            normalize_punctuation=bool(int(row["normalize_punctuation"])),
            enabled=bool(int(row["enabled"])),
            source_request_id=row["source_request_id"],
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            user_scope=str(row["user_scope"]) if "user_scope" in keys and row["user_scope"] else "default",
            trigger_mode=str(row["trigger_mode"]) if "trigger_mode" in keys and row["trigger_mode"] else "exact",
            action_type=str(row["action_type"]) if "action_type" in keys and row["action_type"] else "fixed_response",
            priority=int(row["priority"]) if "priority" in keys and row["priority"] is not None else 100,
            scope=str(row["scope"]) if "scope" in keys and row["scope"] else "global",
            source_provenance=(
                str(row["source_provenance"])
                if "source_provenance" in keys and row["source_provenance"]
                else "explicit_user_instruction"
            ),
            last_triggered_at=row["last_triggered_at"] if "last_triggered_at" in keys else None,
            trigger_count=int(row["trigger_count"]) if "trigger_count" in keys and row["trigger_count"] is not None else 0,
        )

    def save_rule(
        self,
        *,
        trigger_text: str,
        response_text: str,
        rule_type: str = "phrase_response",
        trigger_mode: str = "exact",
        action_type: str = "fixed_response",
        match_mode: str = "exact_normalized",
        normalize_punctuation: bool = True,
        enabled: bool = True,
        priority: int = 100,
        scope: str = "global",
        user_scope: str = "default",
        source_provenance: str = "explicit_user_instruction",
        source_request_id: Optional[str] = None,
        now_utc: Optional[datetime] = None,
    ) -> InteractionRule:
        """Create or update a persistent deterministic interaction rule in SQLite."""
        from continual_learning.memory.memory_manager import MemoryPolicyRejectedError

        self._mm.require_persistence()
        clean_trigger = _WS_RE.sub(" ", (trigger_text or "").strip())
        clean_response = (response_text or "").strip()
        if not clean_trigger or not clean_response:
            raise MemoryPolicyRejectedError(
                "invalid_interaction_rule",
                "Trigger dan respons aturan interaksi tidak boleh kosong.",
            )

        for field_val in (clean_trigger, clean_response):
            violation = self.policy.contains_sensitive_or_prohibited_content(field_val)
            if violation is not None:
                raise MemoryPolicyRejectedError(violation[0], violation[1])

        norm_trigger = normalize_rule_trigger(
            clean_trigger, normalize_punctuation=normalize_punctuation
        )
        if not norm_trigger:
            raise MemoryPolicyRejectedError(
                "invalid_interaction_rule",
                "Trigger aturan interaksi tidak valid setelah normalisasi.",
            )

        now_iso = _utc_now_iso(now_utc)
        with self._mm._transaction() as conn:
            existing = conn.execute(
                """
                SELECT * FROM interaction_rules
                WHERE profile_id = active_profile() AND normalized_trigger = ? AND action_type = ?
                LIMIT 1
                """,
                (norm_trigger, action_type),
            ).fetchone()
            if existing is not None:
                rule_id = str(existing["rule_id"])
                conn.execute(
                    """
                    UPDATE interaction_rules
                    SET rule_type = ?, trigger_text = ?, response_text = ?,
                        trigger_mode = ?, match_mode = ?, normalize_punctuation = ?,
                        enabled = ?, priority = ?, scope = ?, user_scope = ?,
                        source_provenance = ?,
                        source_request_id = COALESCE(?, source_request_id),
                        updated_at = ?
                    WHERE profile_id = active_profile() AND rule_id = ?
                    """,
                    (
                        rule_type,
                        clean_trigger,
                        clean_response,
                        trigger_mode,
                        match_mode,
                        1 if normalize_punctuation else 0,
                        1 if enabled else 0,
                        int(priority),
                        scope,
                        user_scope,
                        source_provenance,
                        source_request_id,
                        now_iso,
                        rule_id,
                    ),
                )
            else:
                rule_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO interaction_rules (
                        profile_id, rule_id, user_scope, rule_type, trigger_text, normalized_trigger,
                        trigger_mode, action_type, response_text, match_mode,
                        normalize_punctuation, enabled, priority, scope,
                        source_provenance, source_request_id, created_at, updated_at,
                        last_triggered_at, trigger_count
                    ) VALUES (active_profile(), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0)
                    """,
                    (
                        rule_id,
                        user_scope,
                        rule_type,
                        clean_trigger,
                        norm_trigger,
                        trigger_mode,
                        action_type,
                        clean_response,
                        match_mode,
                        1 if normalize_punctuation else 0,
                        1 if enabled else 0,
                        int(priority),
                        scope,
                        source_provenance,
                        source_request_id,
                        now_iso,
                        now_iso,
                    ),
                )
            row = conn.execute(
                "SELECT * FROM interaction_rules "
                "WHERE profile_id = active_profile() AND rule_id = ?", (rule_id,)
            ).fetchone()
            saved = self._row_to_rule(row)
        self._notify_changed("saved", saved.rule_id)
        return saved

    def update_rule(
        self,
        rule_id: str,
        *,
        trigger_text: Optional[str] = None,
        response_text: Optional[str] = None,
        enabled: Optional[bool] = None,
        normalize_punctuation: Optional[bool] = None,
        priority: Optional[int] = None,
    ) -> InteractionRule:
        """Update an existing interaction rule in SQLite (used by Memory Management UI)."""
        from continual_learning.memory.memory_manager import MemoryPolicyRejectedError

        now_iso = _utc_now_iso()
        with self._mm._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM interaction_rules "
                "WHERE profile_id = active_profile() AND rule_id = ?", (rule_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"InteractionRule {rule_id!r} not found.")
            existing = self._row_to_rule(row)

            new_trig = _WS_RE.sub(" ", trigger_text.strip()) if trigger_text is not None else existing.trigger_text
            new_resp = response_text.strip() if response_text is not None else existing.response_text
            new_norm_p = existing.normalize_punctuation if normalize_punctuation is None else bool(normalize_punctuation)
            new_enabled = existing.enabled if enabled is None else bool(enabled)
            new_prio = existing.priority if priority is None else int(priority)

            if not new_trig or not new_resp:
                raise MemoryPolicyRejectedError("invalid_interaction_rule", "Trigger dan respons tidak boleh kosong.")
            for val in (new_trig, new_resp):
                v = self.policy.contains_sensitive_or_prohibited_content(val)
                if v is not None:
                    raise MemoryPolicyRejectedError(v[0], v[1])

            new_norm_trig = normalize_rule_trigger(new_trig, normalize_punctuation=new_norm_p)
            conn.execute(
                """
                UPDATE interaction_rules
                SET trigger_text = ?, normalized_trigger = ?, response_text = ?,
                    normalize_punctuation = ?, enabled = ?, priority = ?, updated_at = ?
                WHERE profile_id = active_profile() AND rule_id = ?
                """,
                (
                    new_trig,
                    new_norm_trig,
                    new_resp,
                    1 if new_norm_p else 0,
                    1 if new_enabled else 0,
                    new_prio,
                    now_iso,
                    rule_id,
                ),
            )
            updated = conn.execute(
                "SELECT * FROM interaction_rules "
                "WHERE profile_id = active_profile() AND rule_id = ?", (rule_id,)
            ).fetchone()
            res = self._row_to_rule(updated)
        self._notify_changed("updated", res.rule_id)
        return res

    def record_activation(self, rule_id: str, *, now_utc: Optional[datetime] = None) -> None:
        """Increment trigger_count and record last_triggered_at atomically in SQLite."""
        now_iso = _utc_now_iso(now_utc)
        with self._mm._transaction() as conn:
            conn.execute(
                """
                UPDATE interaction_rules
                SET trigger_count = COALESCE(trigger_count, 0) + 1,
                    last_triggered_at = ?
                WHERE profile_id = active_profile() AND rule_id = ?
                """,
                (now_iso, rule_id),
            )
        self._notify_changed("activated", rule_id)

    def match_all_rules(self, user_message: str) -> list[InteractionRule]:
        """Return all enabled fixed_response rules whose whole-message trigger matches."""
        raw = (user_message or "").strip()
        if not raw:
            return []

        norm_with_punct = normalize_rule_trigger(raw, normalize_punctuation=True)
        norm_no_punct = normalize_rule_trigger(raw, normalize_punctuation=False)

        with self._mm._transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM interaction_rules
                WHERE profile_id = active_profile() AND enabled = 1 AND action_type = 'fixed_response'
                  AND normalized_trigger IN (?, ?)
                ORDER BY priority DESC, updated_at DESC
                """,
                (norm_with_punct, norm_no_punct),
            ).fetchall()

        matched: list[InteractionRule] = []
        for row in rows:
            rule = self._row_to_rule(row)
            if rule.match_mode == "exact":
                if raw == rule.trigger_text:
                    matched.append(rule)
            elif rule.match_mode == "exact_case_insensitive":
                if raw.lower() == rule.trigger_text.lower():
                    matched.append(rule)
            else:
                candidate = normalize_rule_trigger(
                    raw, normalize_punctuation=rule.normalize_punctuation
                )
                if candidate == rule.normalized_trigger:
                    matched.append(rule)
        return matched

    def match_message(self, user_message: str) -> Optional[InteractionRule]:
        """Return the highest-priority enabled fixed_response rule matching the whole message."""
        matches = self.match_all_rules(user_message)
        return matches[0] if matches else None

    def list_rules(
        self,
        *,
        enabled_only: bool = False,
        search_query: Optional[str] = None,
    ) -> list[InteractionRule]:
        with self._mm._transaction() as conn:
            if enabled_only:
                rows = conn.execute(
                    "SELECT * FROM interaction_rules WHERE profile_id = active_profile() AND enabled = 1 "
                    "ORDER BY priority DESC, updated_at DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM interaction_rules WHERE profile_id = active_profile() "
                    "ORDER BY priority DESC, updated_at DESC"
                ).fetchall()
            rules = [self._row_to_rule(r) for r in rows]
        if search_query and search_query.strip():
            q = search_query.strip().lower()
            rules = [
                r
                for r in rules
                if q in r.trigger_text.lower()
                or q in r.response_text.lower()
                or q in r.rule_type.lower()
            ]
        return rules

    def set_rule_enabled(self, rule_id: str, enabled: bool) -> bool:
        with self._mm._transaction() as conn:
            cur = conn.execute(
                "UPDATE interaction_rules SET enabled = ?, updated_at = ? "
                "WHERE profile_id = active_profile() AND rule_id = ?",
                (1 if enabled else 0, _utc_now_iso(), rule_id),
            )
            ok = cur.rowcount > 0
        if ok:
            self._notify_changed("enabled_toggled", rule_id)
        return ok

    def delete_rule(self, rule_id: str, *, source_request_id: Optional[str] = None) -> bool:
        """Atomically delete a rule from SQLite, invalidate runtime cache, and record audit."""
        with self._mm._transaction() as conn:
            cur = conn.execute(
                "DELETE FROM interaction_rules "
                "WHERE profile_id = active_profile() AND rule_id = ?", (rule_id,)
            )
            deleted = cur.rowcount > 0
        if deleted:
            self._notify_changed("deleted", rule_id)
            self._mm.record_write_event(
                state="committed",
                intent_type="interaction_rule_delete",
                target_type="interaction_rule",
                source_request_id=source_request_id,
                target_id=rule_id,
                topic="phrase_response",
                state_history=list(RULE_DELETE_LIFECYCLE),
                reason_code="deletion_confirmed",
                reason_detail="Aturan interaksi dihapus dari SQLite dan cache runtime diperbarui.",
            )
        return deleted

    def delete_rule_by_trigger(
        self, trigger_text: str, *, source_request_id: Optional[str] = None
    ) -> int:
        norm = normalize_rule_trigger(trigger_text, normalize_punctuation=True)
        if not norm:
            return 0
        with self._mm._transaction() as conn:
            cur = conn.execute(
                "DELETE FROM interaction_rules "
                "WHERE profile_id = active_profile() AND normalized_trigger = ?", (norm,)
            )
            removed = int(cur.rowcount)
        if removed > 0:
            self._notify_changed("deleted", None)
        return removed

    def recover_misclassified_rule_episodes(self) -> list[InteractionRule]:
        """Recover any active personal_story episodes that are actually phrase_response rules.

        Preserves original episodes & audit history (marks them archived with a versioned
        revision rather than deleting them). Zero hardcoded phrases.
        """
        recovered: list[InteractionRule] = []
        longitudinal = self._mm.longitudinal
        active_eps = longitudinal.list_episodes(status="active", limit=100)
        for ep in active_eps:
            if ep.topic != "personal_story":
                continue
            parsed = extract_interaction_rule_command(ep.summary)
            if parsed is None:
                continue
            trig, resp = parsed
            rule = self.save_rule(
                trigger_text=trig,
                response_text=resp,
                rule_type="phrase_response",
                trigger_mode="exact",
                action_type="fixed_response",
                source_provenance="recovered_from_episode",
                source_request_id=ep.source_request_id,
            )
            # Preserve original episode & audit history — mark archived, never delete!
            longitudinal.update_episode(ep.episode_id, status="archived")
            if ep.linked_thread_id:
                try:
                    longitudinal.archive_thread(ep.linked_thread_id)
                except Exception:
                    pass
            self._mm.record_write_event(
                state="committed",
                intent_type="interaction_rule_recovered",
                target_type="interaction_rule",
                target_id=rule.rule_id,
                topic=rule.rule_type,
                reason_code="reclassified_from_episode",
                reason_detail=f"Aturan dipulihkan dari episode {ep.episode_id[:8]} (histori episode dipertahankan).",
            )
            recovered.append(rule)
        return recovered


class InteractionRuleEngine:
    """Pre-inference deterministic rule engine backed by a single-source-of-truth SQLite store.

    Maintains a validated runtime cache that automatically invalidates on any store
    mutation and self-heals if the underlying SQLite signature changes externally.
    """

    def __init__(self, memory_manager: "MemoryManager") -> None:
        self._mm = memory_manager
        self._store = memory_manager.interaction_rules
        self._cached_rules: list[InteractionRule] = []
        self._cache_valid: bool = False
        # (profile_id, *store signature): one profile's rules never satisfy another's cache
        self._cached_db_sig: Optional[tuple[Any, ...]] = None
        self._last_refresh_at: Optional[str] = None
        self._persistence_errors: list[dict[str, str]] = []
        self._inconsistency_refreshes: int = 0
        self._store.register_change_listener(self._on_store_changed)
        if memory_manager.profile_context.active_profile_id is not None:
            self.refresh_cache()

    @property
    def store(self) -> InteractionRuleStore:
        return self._store

    def _on_store_changed(self, event: str, rule_id: Optional[str] = None) -> None:
        """Invalidate and refresh the runtime cache immediately after SQLite commit."""
        self._cache_valid = False
        self.refresh_cache()

    def invalidate_cache(self) -> None:
        """Explicitly mark runtime rule cache stale so the next operation reloads from SQLite."""
        self._cache_valid = False

    def record_persistence_error(self, stage: str, detail: str) -> None:
        """Record a privacy-safe diagnostic error (never include raw user conversation text)."""
        self._persistence_errors.append(
            {
                "timestamp": _utc_now_iso(),
                "stage": stage,
                "detail": detail[:240],
            }
        )
        if len(self._persistence_errors) > 20:
            self._persistence_errors = self._persistence_errors[-20:]

    def _current_signature(self) -> tuple[Any, ...]:
        return (self._mm.profile_context.require(), *self._store.get_db_signature())

    def refresh_cache(self) -> list[InteractionRule]:
        """Reload all rules from persistent SQLite and update consistency fingerprint."""
        try:
            sig = self._current_signature()
            rules = self._store.list_rules(enabled_only=False)
            self._cached_rules = rules
            self._cached_db_sig = sig
            self._cache_valid = True
            self._last_refresh_at = _utc_now_iso()
            return list(self._cached_rules)
        except Exception as exc:
            self._cache_valid = False
            self.record_persistence_error("load_failed", f"{type(exc).__name__}: {exc}")
            logger.error("InteractionRuleEngine failed to load rules from SQLite: %s", exc)
            raise

    def ensure_consistent(self) -> bool:
        """Verify runtime cache matches SQLite; refresh and report if out of sync."""
        current_sig = self._current_signature()
        if not self._cache_valid or self._cached_db_sig != current_sig:
            was_external_drift = (
                self._cache_valid
                and self._cached_db_sig is not None
                and self._cached_db_sig[0] == current_sig[0]
            )
            if was_external_drift:
                self._inconsistency_refreshes += 1
                logger.warning(
                    "RULE_ENGINE_CACHE_DRIFT detected (cached=%s db=%s); refreshing from SQLite.",
                    self._cached_db_sig,
                    current_sig,
                )
            self.refresh_cache()
            return not was_external_drift
        return True

    def get_diagnostics(self) -> dict[str, Any]:
        """Return runtime/UI/SQLite consistency diagnostics (privacy-safe metadata only)."""
        consistent = self.ensure_consistent()
        active_rules = [r for r in self._cached_rules if r.enabled]
        disabled_rules = [r for r in self._cached_rules if not r.enabled]
        return {
            "resolved_db_path": str(self._mm.db_path.resolve()),
            "total_rules": len(self._cached_rules),
            "total_active_rules": len(active_rules),
            "total_disabled_rules": len(disabled_rules),
            "loaded_rule_ids": [r.rule_id for r in active_rules],
            "all_loaded_rule_ids": [r.rule_id for r in self._cached_rules],
            "last_successful_refresh": self._last_refresh_at,
            "cache_consistent": consistent,
            "inconsistency_refreshes": self._inconsistency_refreshes,
            "persistence_errors": list(self._persistence_errors),
        }

    def evaluate(
        self,
        user_message: str,
        *,
        request_id: Optional[str] = None,
    ) -> RuleEvaluationResult:
        """Evaluate an incoming user message against persistent enabled SQLite rules.

        Emits privacy-safe metadata-only diagnostics (never logs raw private text).
        """
        self.ensure_consistent()
        active_rules = [r for r in self._cached_rules if r.enabled]
        active_count = len(active_rules)
        matches = self._store.match_all_rules(user_message)

        if not matches:
            diag = {
                "request_id": request_id,
                "matched_rule_id": None,
                "rule_type": None,
                "active_rule_count": active_count,
                "trigger_matched": False,
                "execution_path": "normal_llm",
                "llm_skipped": False,
                "output_valid": True,
            }
            logger.debug("RULE_ENGINE %s", json.dumps(diag))
            return RuleEvaluationResult(
                matched=False,
                active_rule_count=active_count,
                execution_path="normal_llm",
                llm_skipped=False,
                diagnostics=diag,
            )

        # Explicit conflict detection: multiple distinct responses at the exact same highest priority
        top_priority = matches[0].priority
        top_matches = [r for r in matches if r.priority == top_priority]
        distinct_responses = list(dict.fromkeys(r.response_text for r in top_matches))
        if len(distinct_responses) > 1:
            diag = {
                "request_id": request_id,
                "matched_rule_id": None,
                "rule_type": "conflict",
                "active_rule_count": active_count,
                "trigger_matched": True,
                "execution_path": "rule_conflict_clarification",
                "llm_skipped": True,
                "output_valid": True,
            }
            logger.info("RULE_ENGINE %s", json.dumps(diag))
            opts = " atau ".join(f'"{r}"' for r in distinct_responses[:3])
            return RuleEvaluationResult(
                matched=True,
                conflict=True,
                conflicting_rules=tuple(top_matches),
                response_text=(
                    f"Ada beberapa aturan aktif yang cocok dengan prioritas sama ({opts}). "
                    "Aturan mana yang ingin kamu pakai?"
                ),
                llm_skipped=True,
                execution_path="rule_conflict_clarification",
                active_rule_count=active_count,
                diagnostics=diag,
            )

        chosen = top_matches[0]
        self._store.record_activation(chosen.rule_id)
        output_ok = bool(chosen.response_text)
        diag = {
            "request_id": request_id,
            "matched_rule_id": chosen.rule_id,
            "rule_type": chosen.rule_type,
            "active_rule_count": active_count,
            "trigger_matched": True,
            "execution_path": "deterministic_fixed_response",
            "llm_skipped": True,
            "output_valid": output_ok,
        }
        logger.info("RULE_ENGINE %s", json.dumps(diag))
        return RuleEvaluationResult(
            matched=True,
            rule=chosen,
            response_text=chosen.response_text,
            llm_skipped=True,
            execution_path="deterministic_fixed_response",
            active_rule_count=active_count,
            diagnostics=diag,
        )
