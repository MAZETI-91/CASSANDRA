"""Privacy-safe structured diagnostic instrumentation for CASSANDRA memory lifecycle (M5.3.3).

Logs ONLY metadata (IDs, booleans, counts, states, resolved DB path).
NEVER logs raw private user messages, assistant text, or sensitive personal values.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

logger = logging.getLogger("cassandra.memory_trace")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_TRACE_PATH = _PROJECT_ROOT / "data" / "monitoring" / "memory_forensic_trace.jsonl"


def _resolve_trace_path() -> Optional[Path]:
    env_path = os.environ.get("CASSANDRA_MEMORY_TRACE_PATH", "").strip()
    if env_path:
        if env_path.lower() in ("off", "none", "0", "false"):
            return None
        return Path(env_path)
    return _DEFAULT_TRACE_PATH


def emit_memory_trace_event(
    *,
    stage: str,  # "save" | "retrieve"
    request_id: Optional[str] = None,
    session_id: Optional[str] = None,
    db_path: Optional[Path | str] = None,
    extraction_trigger: Optional[str] = None,
    explicit_save_detected: Optional[bool] = None,
    preceding_user_messages_recovered: Optional[int] = None,
    episodic_candidates_created: Optional[int] = None,
    policy_result: Optional[str] = None,
    write_state: Optional[str] = None,
    transaction_committed: Optional[bool] = None,
    created_episode_id: Optional[str] = None,
    linked_thread_id: Optional[str] = None,
    retrieval_query_category: Optional[Sequence[str]] = None,
    retrieved_episode_ids: Optional[Sequence[str]] = None,
    episode_context_injected: Optional[bool] = None,
) -> dict[str, Any]:
    """Emit a single privacy-safe structured diagnostic record to logger + JSONL."""
    resolved_db = str(Path(db_path).resolve()) if db_path is not None else None
    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "stage": stage,
        "request_id": request_id,
        "session_id": session_id,
        "db_path_id": resolved_db,
        "extraction_trigger": extraction_trigger,
        "explicit_save_detected": explicit_save_detected,
        "preceding_user_messages_recovered": preceding_user_messages_recovered,
        "episodic_candidates_created": episodic_candidates_created,
        "policy_result": policy_result,
        "write_state": write_state,
        "transaction_committed": transaction_committed,
        "created_episode_id": created_episode_id,
        "linked_thread_id": linked_thread_id,
        "retrieval_query_category": (
            list(retrieval_query_category) if retrieval_query_category is not None else None
        ),
        "retrieved_episode_ids": (
            list(retrieved_episode_ids) if retrieved_episode_ids is not None else None
        ),
        "episode_context_injected": episode_context_injected,
    }

    logger.info("MEMORY_TRACE %s", json.dumps(record, ensure_ascii=False))

    trace_path = _resolve_trace_path()
    if trace_path is not None:
        try:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            with trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as exc:
            logger.debug("Memory trace file write skipped safely: %s", exc)

    return record
