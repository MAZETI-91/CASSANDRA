"""Atomic, PID-reuse-safe Runtime Process & Lifecycle Registry for CASSANDRA.

Publishes CASSANDRA's active component PIDs, verified executable paths, Windows
process creation timestamps, active model residency state, and metadata-only
lifecycle events to ``data/runtime_pids.json`` so the standalone
**CASSANDRA Resource Monitor** can accurately attribute memory & GPU usage
without confusing unrelated Antigravity IDE processes or recycled Windows PIDs.

Privacy invariant:
- Strictly metadata only (PIDs, exe paths, model IDs, RAM/VRAM numbers, timestamps).
- NEVER stores user chat messages, memory text, queries, or secrets.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import psutil

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PID_REGISTRY_PATH = PROJECT_ROOT / "data" / "runtime_pids.json"
MAX_LIFECYCLE_EVENTS = 80


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def detect_launch_origin(pid: Optional[int] = None) -> tuple[str, Optional[str]]:
    """Inspect parent process chain to label whether launched standalone vs Antigravity terminal."""
    try:
        proc = psutil.Process(pid or os.getpid())
        parents: list[str] = []
        cur = proc
        for _ in range(8):
            par = cur.parent()
            if par is None or par.pid == cur.pid:
                break
            pname = (par.name() or "").strip()
            if pname:
                parents.append(pname)
            cur = par
        joined = " > ".join(parents)
        low = joined.lower()
        if "antigravity" in low:
            return "antigravity_terminal", joined
        if "code.exe" in low or "cursor" in low or "windsurf" in low:
            return "ide_terminal", joined
        if any(p.lower() in ("explorer.exe", "sihost.exe", "startmenuexperiencehost.exe") for p in parents):
            return "standalone_windows", joined
        if any(p.lower() in ("powershell.exe", "pwsh.exe", "cmd.exe", "windowsterminal.exe") for p in parents):
            return "user_terminal", joined
        return "standalone", joined or None
    except Exception:
        return "unknown", None


def inspect_process_identity(pid: int) -> Optional[dict[str, Any]]:
    """Capture verified executable path, creation timestamp, and parent identity for a live PID."""
    try:
        p = psutil.Process(int(pid))
        if not p.is_running():
            return None
        try:
            exe = str(Path(p.exe()).resolve())
        except Exception:
            exe = p.name() or ""
        try:
            ctime = round(float(p.create_time()), 3)
        except Exception:
            ctime = 0.0
        ppid = None
        pname = None
        try:
            par = p.parent()
            if par is not None:
                ppid = int(par.pid)
                pname = str(par.name() or "")
        except Exception:
            pass
        return {
            "pid": int(pid),
            "name": str(p.name() or ""),
            "exe_path": exe,
            "create_time_unix": ctime,
            "parent_pid": ppid,
            "parent_name": pname,
        }
    except Exception:
        return None


class RuntimeProcessRegistry:
    """Thread-safe atomic publisher for CASSANDRA component PIDs and session lifecycle."""

    def __init__(
        self,
        registry_path: Optional[Path | str] = None,
        *,
        session_id: Optional[str] = None,
    ) -> None:
        self._path = Path(registry_path) if registry_path else DEFAULT_PID_REGISTRY_PATH
        self._lock = threading.RLock()
        self._session_id = session_id or f"sess-{uuid.uuid4().hex[:10]}"
        origin, parent_chain = detect_launch_origin()
        self._state: dict[str, Any] = {
            "schema_version": 1,
            "session_id": self._session_id,
            "started_at_utc": _utc_now_iso(),
            "updated_at_utc": _utc_now_iso(),
            "launch_origin": origin,
            "parent_chain": parent_chain,
            "active_model_id": None,
            "active_model_name": None,
            "residency_mode": "unloaded",  # full_vram | hybrid | unloaded
            "vision_enabled": False,
            "processes": {},
            "session_metrics": {
                "ram_before_load_mb": None,
                "ram_after_load_mb": None,
                "peak_ram_used_mb": None,
                "peak_vram_used_mb": None,
                "rag_count": 0,
                "embedding_count": 0,
                "inference_count": 0,
                "last_rag_at_utc": None,
                "last_embedding_at_utc": None,
                "last_inference_at_utc": None,
            },
            "events": [],
        }

    @property
    def path(self) -> Path:
        return self._path

    def _flush_locked(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._state["updated_at_utc"] = _utc_now_iso()
            tmp = self._path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(self._state, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp, self._path)
        except Exception as exc:
            logger.debug("RuntimeProcessRegistry flush skipped safely: %s", exc)

    def register_process(self, role: str, pid: int, *, label: Optional[str] = None) -> None:
        """Register or update a live CASSANDRA component process with verified exe & create time."""
        ident = inspect_process_identity(pid)
        if ident is None:
            return
        with self._lock:
            self._state["processes"][role] = {
                "role": role,
                "label": label or role,
                **ident,
                "registered_at_utc": _utc_now_iso(),
                "alive": True,
            }
            self._flush_locked()

    def unregister_process(self, role: str) -> None:
        """Remove a stopped CASSANDRA component process from the active PID map."""
        with self._lock:
            if role in self._state["processes"]:
                self._state["processes"].pop(role, None)
                self._flush_locked()

    def set_model_state(
        self,
        *,
        model_id: Optional[str],
        model_name: Optional[str],
        residency_mode: str,
        vision_enabled: bool,
        ram_before_load_mb: Optional[float] = None,
        ram_after_load_mb: Optional[float] = None,
        vram_used_mb: Optional[float] = None,
    ) -> None:
        with self._lock:
            self._state["active_model_id"] = model_id
            self._state["active_model_name"] = model_name
            self._state["residency_mode"] = residency_mode
            self._state["vision_enabled"] = bool(vision_enabled)
            sm = self._state["session_metrics"]
            if ram_before_load_mb is not None:
                sm["ram_before_load_mb"] = round(float(ram_before_load_mb), 1)
            if ram_after_load_mb is not None:
                sm["ram_after_load_mb"] = round(float(ram_after_load_mb), 1)
            if vram_used_mb is not None:
                prev = sm.get("peak_vram_used_mb")
                sm["peak_vram_used_mb"] = round(
                    max(float(prev), float(vram_used_mb)) if prev is not None else float(vram_used_mb),
                    1,
                )
            self._flush_locked()

    def record_event(
        self,
        event_type: str,
        detail: str = "",
        *,
        meta: Optional[dict[str, Any]] = None,
    ) -> None:
        """Append a metadata-only lifecycle event (model_loaded, rag_query, inference_completed, etc.)."""
        with self._lock:
            now = _utc_now_iso()
            sm = self._state["session_metrics"]
            if event_type == "rag_query":
                sm["rag_count"] = int(sm.get("rag_count", 0)) + 1
                sm["last_rag_at_utc"] = now
            elif event_type == "embedding_active":
                sm["embedding_count"] = int(sm.get("embedding_count", 0)) + 1
                sm["last_embedding_at_utc"] = now
            elif event_type == "inference_completed":
                sm["inference_count"] = int(sm.get("inference_count", 0)) + 1
                sm["last_inference_at_utc"] = now
            entry = {
                "ts_utc": now,
                "type": str(event_type),
                "detail": str(detail)[:220],
                "meta": dict(meta or {}),
            }
            evts: list[dict[str, Any]] = self._state["events"]
            evts.append(entry)
            if len(evts) > MAX_LIFECYCLE_EVENTS:
                del evts[: len(evts) - MAX_LIFECYCLE_EVENTS]
            self._flush_locked()

    def mark_shutdown(self) -> None:
        """Mark session cleanly stopped so Resource Monitor sees an orderly exit."""
        with self._lock:
            self._state["active_model_id"] = None
            self._state["active_model_name"] = None
            self._state["residency_mode"] = "unloaded"
            self._state["vision_enabled"] = False
            self._state["processes"] = {}
            self.record_event("shutdown", "CASSANDRA berhenti secara bersih.")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))
