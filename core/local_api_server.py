"""Authenticated Local Loopback IPC Server for CASSANDRA Tauri Desktop (Milestone 2).

Wraps and reuses 100% of CASSANDRA's existing Python/Rust intelligence stack:
- Gemma-First Full-VRAM D3 primary runtime + Qwen3.5-4B fallback + Gemma Hybrid Vision
- InferenceEngine (ACI, ConversationStateTracker, ToolOrchestrator, Vision guards)
- MemoryManager, MemoryExtractor, MemoryRetriever, PersonRegistry, Rust/PyO3 scoring
- AgenticRagOrchestrator, RagIndexStore, EmbeddingGemma-300M, MultimodalKnowledgeIngestor
- ExaSearchProvider + Windows DPAPI ExaApiKeyVault + QuerySanitizer
- RuntimeProcessRegistry (`data/runtime_pids.json`) for standalone Resource Monitor

Security invariants:
- Binds strictly to ``127.0.0.1`` on an OS-assigned ephemeral (or explicit local) port.
- Requires ``Authorization: Bearer <256-bit-session-token>`` on EVERY single endpoint
  (constant-time ``hmac.compare_digest``; zero unauthenticated endpoints).
- Never mutates ``data/cassandra.db`` schema; UI chat tabs live in ``data/ui_conversations.db``.
"""

from __future__ import annotations

import argparse
import gc
import hmac
import json
import logging
import os
import secrets
import signal
import sqlite3
import sys
import threading
import time
import urllib.parse
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from continual_learning.experience_store import ExperienceStore
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_policy import MemoryPolicy
from continual_learning.memory.memory_ranker import MemoryRanker
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.user_profiles import ActiveSpeaker, ProfileContext
from core.adaptive_greeting import AdaptiveGreetingEngine
from core.backends.llama_cpp_backend import LlamaCppBackend, measure_llama_memory_snapshot
from core.inference import InferenceEngine, InferenceError
from core.model_loader import ModelLoader
from core.model_monitor import ModelMonitor
from core.model_profiles import (
    ModelProfileCatalog,
    check_profile_artifacts,
    evaluate_profile_preflight,
)
from core.model_registry import ModelRegistry
from core.process_registry import RuntimeProcessRegistry
from core.rust_memory_backend import RustMemoryScoringBackend
from core.tool_orchestrator import ToolDefinition, ToolOrchestrator, ToolPolicy
from core.vision_client import PriorityGpuGate, QwenVisionService
from desktop.main import load_app_config
from rag.agentic_orchestrator import AgenticRagOrchestrator
from rag.embedding_client import EmbeddingServerConfig, LlamaCppEmbeddingClient
from rag.exa_provider import ExaConfig, ExaSearchProvider
from rag.exa_security import ExaApiKeyVault
from rag.exa_tools import ExaTurnBudget, build_exa_tool_definitions
from rag.multimodal_ingestor import MultimodalKnowledgeIngestor
from rag.vector_store import RagIndexStore

logger = logging.getLogger("cassandra.local_api")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class UIConversationStore:
    """Dedicated SQLite store for Tauri desktop chat threads (never alters cassandra.db)."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    image_paths_json TEXT NOT NULL DEFAULT '[]',
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, created_at)"
            )

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.conversation_id, c.title, c.created_at, c.updated_at,
                       (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.conversation_id) AS msg_count
                FROM conversations c
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (max(1, min(200, int(limit))),),
            ).fetchall()
            return [dict(r) for r in rows]

    def create_conversation(self, title: str = "Percakapan Baru") -> dict[str, Any]:
        cid = f"conv-{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        clean_title = (title or "Percakapan Baru").strip()[:80] or "Percakapan Baru"
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO conversations(conversation_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (cid, clean_title, now, now),
            )
        return {
            "conversation_id": cid,
            "title": clean_title,
            "created_at": now,
            "updated_at": now,
            "msg_count": 0,
            "messages": [],
        }

    def get_conversation(self, conversation_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            crow = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if crow is None:
                return None
            mrows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
            msgs = []
            for r in mrows:
                try:
                    imgs = json.loads(r["image_paths_json"] or "[]")
                except Exception:
                    imgs = []
                try:
                    meta = json.loads(r["meta_json"] or "{}")
                except Exception:
                    meta = {}
                msgs.append(
                    {
                        "message_id": r["message_id"],
                        "role": r["role"],
                        "content": r["content"],
                        "image_paths": imgs,
                        "meta": meta,
                        "created_at": r["created_at"],
                    }
                )
            out = dict(crow)
            out["messages"] = msgs
            out["msg_count"] = len(msgs)
            return out

    def append_message(
        self,
        conversation_id: str,
        *,
        role: str,
        content: str,
        image_paths: list[str] | tuple[str, ...] = (),
        meta: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        mid = f"msg-{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        with self._lock, self._connect() as conn:
            exists = conn.execute(
                "SELECT title FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if exists is None:
                title = content.strip().splitlines()[0][:48] if content.strip() else "Percakapan Baru"
                conn.execute(
                    "INSERT INTO conversations(conversation_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (conversation_id, title, now, now),
                )
            else:
                if role == "user" and exists["title"] == "Percakapan Baru" and content.strip():
                    new_title = content.strip().splitlines()[0][:48]
                    conn.execute(
                        "UPDATE conversations SET title = ?, updated_at = ? WHERE conversation_id = ?",
                        (new_title, now, conversation_id),
                    )
                else:
                    conn.execute(
                        "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                        (now, conversation_id),
                    )
            conn.execute(
                """
                INSERT INTO messages(message_id, conversation_id, role, content, image_paths_json, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    conversation_id,
                    role,
                    content,
                    json.dumps(list(image_paths), ensure_ascii=False),
                    json.dumps(meta or {}, ensure_ascii=False, default=str),
                    now,
                ),
            )
        return {
            "message_id": mid,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "image_paths": list(image_paths),
            "meta": meta or {},
            "created_at": now,
        }

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            cur = conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ?", (conversation_id,)
            )
            return cur.rowcount > 0


class CassandraCoreRuntime:
    """Single-instance orchestrator bridging Tauri IPC to CASSANDRA's existing core services."""

    def __init__(
        self,
        *,
        project_root: Path = PROJECT_ROOT,
        db_path: Optional[Path] = None,
        rag_db_path: Optional[Path] = None,
        conv_db_path: Optional[Path] = None,
        pid_registry_path: Optional[Path] = None,
        llama_port: Optional[int] = None,
        emb_port: Optional[int] = None,
        skip_preload: bool = False,
    ) -> None:
        self.project_root = Path(project_root)
        self.config_path = self.project_root / "configs" / "app_config.json"
        self._persist_app_config_allowed = db_path is None
        self.config = load_app_config(self.config_path)
        if llama_port is not None:
            self.config.setdefault("llama_cpp", {})["port"] = int(llama_port)

        data_dir = self.project_root / str(self.config.get("paths", {}).get("data_dir", "data"))
        data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path) if db_path else (data_dir / "cassandra.db")
        self.rag_db_path = Path(rag_db_path) if rag_db_path else (data_dir / "rag_index.db")
        self.conv_db_path = Path(conv_db_path) if conv_db_path else (data_dir / "ui_conversations.db")

        self.process_registry = RuntimeProcessRegistry(
            registry_path=pid_registry_path or (data_dir / "runtime_pids.json")
        )
        self.process_registry.register_process(
            "cassandra_core", os.getpid(), label="CASSANDRA Core Backend (Python)"
        )
        if not skip_preload:
            self._reclaim_orphan_llama_servers()

        self.conversations = UIConversationStore(self.conv_db_path)

        # Existing domain services (zero duplication)
        self.profile_context = ProfileContext()
        self.experience_store = ExperienceStore(
            db_path=self.db_path, profile_context=self.profile_context
        )
        self.model_registry = ModelRegistry(db_path=self.db_path, project_root=self.project_root)
        self.model_registry.sync_from_config(self.config, prune_unlisted=True)
        self.model_monitor = ModelMonitor(db_path=self.db_path, registry=self.model_registry)

        mem_cfg = self.config.get("memory", {})
        greet_cfg = self.config.get("adaptive_greeting", {})
        self.memory_policy = MemoryPolicy(
            min_confidence=float(mem_cfg.get("min_confidence", 0.65))
        )
        self.memory_manager = MemoryManager(
            db_path=self.db_path,
            policy=self.memory_policy,
            default_temp_expiry_days=int(mem_cfg.get("temp_memory_expiry_days", 7)),
            auto_memory_enabled_default=bool(mem_cfg.get("auto_memory_enabled", True)),
            adaptive_greeting_enabled_default=bool(greet_cfg.get("enabled", True)),
            greeting_cooldown_minutes_default=int(greet_cfg.get("cooldown_minutes", 180)),
            profile_context=self.profile_context,
        )
        # Bind owner profile automatically (single-owner personal companion)
        owner = self.memory_manager.profiles.get_owner()
        self.owner_profile = owner
        self.profile_context.activate(owner.profile_id, ActiveSpeaker.of(owner))

        self.memory_extractor = MemoryExtractor(
            manager=self.memory_manager,
            policy=self.memory_policy,
            min_confidence=float(mem_cfg.get("min_confidence", 0.65)),
        )
        self.memory_retriever = MemoryRetriever(
            manager=self.memory_manager,
            ranker=MemoryRanker(),
            top_k=int(mem_cfg.get("top_k_retrieval", 4)),
            max_context_tokens=int(mem_cfg.get("max_context_tokens", 220)),
        )
        self.greeting_engine = AdaptiveGreetingEngine(
            memory_manager=self.memory_manager,
            static_fallback_message=str(self.config.get("welcome_message", "Halo, aku CASSANDRA.")),
        )

        # Gemma-First ModelProfileCatalog (Primary D3 Full-VRAM + Qwen Fallback + Hybrid Vision)
        self.profile_catalog = ModelProfileCatalog.from_app_config(
            self.config, project_root=self.project_root
        )
        self.model_loader = ModelLoader.from_config(self.config)
        self.llama_backend = LlamaCppBackend.from_app_config(
            self.config, project_root=self.project_root
        )
        self.gpu_gate = PriorityGpuGate()
        self.vision_service = QwenVisionService(self.llama_backend, gpu_gate=self.gpu_gate)

        # M6 Local Hybrid RAG + EmbeddingGemma-300M + Exa
        self.rag_store = RagIndexStore(db_path=self.rag_db_path, backend_mode="auto")
        emb_gguf = self.project_root / "models" / "gguf" / "embeddings" / "embeddinggemma-300M-Q8_0.gguf"
        lc_cfg = self.config.get("llama_cpp", {})
        self.embedding_client: Optional[LlamaCppEmbeddingClient] = None
        if emb_gguf.is_file():
            self.embedding_client = LlamaCppEmbeddingClient(
                EmbeddingServerConfig(
                    model_path=str(emb_gguf),
                    model_key="embeddinggemma-300m",
                    binary_path=str(lc_cfg.get("binary_path", "tools/llama.cpp/llama-server.exe")),
                    host="127.0.0.1",
                    port=int(emb_port or 12346),
                    threads=6,
                    min_free_ram_mb=384.0,
                    idle_unload_seconds=180.0,
                ),
                project_root=self.project_root,
            )
            self.memory_retriever.attach_hybrid_vector_index(
                rag_store=self.rag_store, embedding_backend=self.embedding_client
            )

        self.knowledge_dir = data_dir / "knowledge"
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.ingestor = MultimodalKnowledgeIngestor(
            self.rag_store,
            embedding_backend=self.embedding_client,
            vision_service=self.vision_service,
            knowledge_root=self.knowledge_dir,
            assets_cache_root=data_dir / "rag_assets",
        )

        self.exa_vault = ExaApiKeyVault(secrets_path=data_dir / "rag_secrets.json")
        self.exa_provider = ExaSearchProvider(
            config=ExaConfig.from_app_config(self.config),
            key_vault=self.exa_vault,
            vision_service=self.vision_service,
        )
        self.rag_orchestrator = AgenticRagOrchestrator(
            rag_store=self.rag_store,
            embedding_backend=self.embedding_client,
            memory_manager=self.memory_manager,
            exa_provider=self.exa_provider,
        )

        # Tool orchestrator (same policy as desktop/main.py)
        self.tool_orchestrator = ToolOrchestrator(
            tools=[
                ToolDefinition(
                    name="get_local_datetime",
                    description="Mengambil tanggal, hari, dan waktu lokal saat ini di komputer pengguna.",
                    parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
                    handler=lambda _a: {
                        "local_iso": datetime.now().isoformat(timespec="seconds"),
                        "date": datetime.now().strftime("%Y-%m-%d"),
                        "time": datetime.now().strftime("%H:%M"),
                    },
                    read_only=True,
                ),
            ],
            policy=ToolPolicy(
                allowed_tool_names=("get_local_datetime", "exa_search", "exa_get_contents"),
                max_rounds=int(lc_cfg.get("max_tool_rounds", 3)),
                allow_parallel_tool_calls=False,
            ),
        )
        self._exa_budget = ExaTurnBudget()
        exa_s, exa_c = build_exa_tool_definitions(
            self.exa_provider,
            private_terms_supplier=self.rag_orchestrator._collect_private_terms,
            turn_budget=self._exa_budget,
        )
        self.tool_orchestrator.register_tool(exa_s)
        self.tool_orchestrator.register_tool(exa_c)
        self.tool_orchestrator.add_turn_reset_hook(self._exa_budget.reset)

        self.engine = InferenceEngine.from_config(
            model_loader=self.model_loader,
            config=self.config,
            monitor=self.model_monitor,
            memory_retriever=self.memory_retriever,
            llama_backend=self.llama_backend,
            registry=self.model_registry,
            fallback_version=self.profile_catalog.fallback_profile.to_model_version(active_status=True),
            tool_orchestrator=self.tool_orchestrator,
            profile_catalog=self.profile_catalog,
        )
        self.engine.attach_rag_orchestrator(self.rag_orchestrator, gpu_gate=self.gpu_gate)

        startup_prof = self.profile_catalog.resolve_startup_profile()
        self.engine.configure_active_version(startup_prof.to_model_version(active_status=True))

        self._op_lock = threading.RLock()
        self._session_lock = threading.RLock()
        self.current_session_id = f"sess-{uuid.uuid4().hex[:10]}"
        self.session_started_at = _utc_now()
        self.session_messages: list[dict[str, Any]] = []
        self.session_saved_memories_count: int = 0
        self.session_saved_topics: list[str] = []
        self._session_consolidated: bool = False
        self._startup_state: dict[str, Any] = {
            "status": "idle",  # idle | loading | ready | error
            "stage_index": 0,
            "total_stages": 5,
            "message": "Menunggu inisialisasi runtime...",
            "fallback_notice": None,
            "greeting": None,
            "error": None,
        }
        self._shutdown_requested = threading.Event()
        self._rust_diag = RustMemoryScoringBackend(mode="auto").get_diagnostics().__dict__

        if not skip_preload:
            self.start_async_startup()
        else:
            self._ensure_session_greeting()

    def _reclaim_orphan_llama_servers(self) -> int:
        """Clean up orphaned CASSANDRA llama-server.exe processes left by an abnormal prior exit."""
        import psutil

        target_exe = (self.project_root / "tools" / "llama.cpp" / "llama-server.exe").resolve()
        reclaimed = 0
        for proc in psutil.process_iter(["pid", "name", "exe", "ppid"]):
            try:
                if (proc.info.get("name") or "").lower() != "llama-server.exe":
                    continue
                exe_raw = proc.info.get("exe") or ""
                if not exe_raw or Path(exe_raw).resolve() != target_exe:
                    continue
                parent_alive_cassandra = False
                try:
                    par = proc.parent()
                    if par is not None and par.is_running() and par.pid != os.getpid():
                        pname = (par.name() or "").lower()
                        pcmd = " ".join(par.cmdline() or []).lower()
                        if "python" in pname and ("local_api_server.py" in pcmd or "desktop" in pcmd):
                            parent_alive_cassandra = True
                except Exception:
                    parent_alive_cassandra = False
                if not parent_alive_cassandra:
                    logger.warning("Reclaiming orphaned CASSANDRA llama-server PID=%s before startup.", proc.pid)
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except Exception:
                        proc.kill()
                    reclaimed += 1
            except Exception:
                continue
        if reclaimed > 0:
            time.sleep(1.0)
            self.process_registry.record_event(
                "orphan_reclaimed",
                f"Membersihkan {reclaimed} proses llama-server.exe yatim dari sesi sebelumnya.",
            )
        return reclaimed

    def persist_app_config(self) -> None:
        """Atomically persist runtime config updates (e.g. Exa opt-in toggle) without losing keys."""
        try:
            current = {}
            if self.config_path.is_file():
                current = json.loads(self.config_path.read_text(encoding="utf-8"))
            if "hybrid_rag" in self.config:
                hr = current.setdefault("hybrid_rag", {})
                if "external_search_enabled" in self.config["hybrid_rag"]:
                    hr["external_search_enabled"] = bool(self.config["hybrid_rag"]["external_search_enabled"])
                if "exa_ask_every_time" in self.config["hybrid_rag"]:
                    hr["exa_ask_every_time"] = bool(self.config["hybrid_rag"]["exa_ask_every_time"])
            tmp = self.config_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, self.config_path)
        except Exception as exc:
            logger.warning("Failed persisting app_config.json: %s", exc)

    def _sync_child_pids(self) -> None:
        llm_pid = self.llama_backend.server_manager.pid
        if llm_pid:
            prof = self.engine.active_profile
            label = f"llama-server ({prof.short_label if prof else self.engine.active_model_id})"
            self.process_registry.register_process("llama_server", llm_pid, label=label)
        else:
            self.process_registry.unregister_process("llama_server")

        emb_proc = getattr(self.embedding_client, "_process", None) if self.embedding_client else None
        emb_pid = getattr(emb_proc, "pid", None) if emb_proc is not None and emb_proc.poll() is None else None
        if emb_pid:
            self.process_registry.register_process(
                "embedding_server", emb_pid, label="EmbeddingGemma-300M (llama-server)"
            )
        else:
            self.process_registry.unregister_process("embedding_server")

    def _sync_model_registry_state(
        self,
        *,
        ram_before: Optional[float] = None,
        event_type: Optional[str] = None,
        detail: str = "",
    ) -> None:
        self._sync_child_pids()
        srv = self.llama_backend.server_manager.status_summary()
        snap = measure_llama_memory_snapshot()
        prof = self.engine.active_profile
        loaded = self.engine.is_model_loaded
        residency = (
            "full_vram"
            if (loaded and srv.get("full_vram_resident"))
            else ("hybrid" if loaded else "unloaded")
        )
        self.process_registry.set_model_state(
            model_id=self.engine.active_model_id if loaded else None,
            model_name=prof.display_name if (loaded and prof) else None,
            residency_mode=residency,
            vision_enabled=bool(srv.get("vision_enabled", False)),
            ram_before_load_mb=ram_before,
            ram_after_load_mb=snap.ram_available_mb,
            vram_used_mb=snap.vram_allocated_mb,
        )
        if event_type:
            self.process_registry.record_event(
                event_type,
                detail,
                meta={
                    "model_id": self.engine.active_model_id,
                    "residency_mode": residency,
                    "ram_avail_mb": snap.ram_available_mb,
                    "vram_used_mb": snap.vram_allocated_mb,
                },
            )

    def start_async_startup(self) -> dict[str, Any]:
        with self._op_lock:
            if self._startup_state["status"] in ("loading", "ready"):
                return dict(self._startup_state)
            self._startup_state.update(
                {
                    "status": "loading",
                    "stage_index": 1,
                    "message": "Menyiapkan runtime Gemma 4 E4B Full-VRAM...",
                    "fallback_notice": None,
                    "error": None,
                }
            )
            t = threading.Thread(target=self._run_startup_worker, name="CassandraApiStartup", daemon=True)
            t.start()
            return dict(self._startup_state)

    def _run_startup_worker(self) -> None:
        try:
            snap_before = measure_llama_memory_snapshot()
            prof = self.engine.active_profile or self.profile_catalog.resolve_startup_profile()
            self._startup_state.update(
                {
                    "stage_index": 2,
                    "message": f"Memuat {prof.display_name} ke GPU...",
                }
            )
            fallback_notice = None
            try:
                self.engine.load_active_model()
            except Exception as exc:
                fb = self.profile_catalog.fallback_profile
                if fb.model_id != prof.model_id:
                    short_err = str(exc).split("Cara membebaskan")[0].strip().rstrip(".")
                    self._startup_state.update(
                        {
                            "stage_index": 3,
                            "message": f"{prof.display_name} dilewati — otomatis memuat {fb.display_name}...",
                        }
                    )
                    self.engine.unload_active_model()
                    self.engine.configure_active_version(fb.to_model_version(active_status=True))
                    self.engine.load_active_model()
                    fallback_notice = (
                        f"Startup otomatis beralih ke {fb.display_name} karena {prof.display_name} "
                        f"belum dapat dimuat ({short_err})."
                    )
                    self.process_registry.record_event("fallback_triggered", fallback_notice)
                else:
                    raise

            self._startup_state.update({"stage_index": 4, "message": "Menyiapkan memori & sapaan personal..."})
            greeting_text = self._ensure_session_greeting()

            self._sync_model_registry_state(
                ram_before=snap_before.ram_available_mb,
                event_type="model_loaded",
                detail=f"Model {self.engine.active_model_id} aktif saat startup.",
            )
            self._startup_state.update(
                {
                    "status": "ready",
                    "stage_index": 5,
                    "message": "CASSANDRA siap menemanimu.",
                    "fallback_notice": fallback_notice,
                    "greeting": greeting_text,
                    "error": None,
                }
            )
        except Exception as exc:
            logger.exception("Core API startup failed")
            self._startup_state.update(
                {
                    "status": "error",
                    "message": f"Gagal memulai model: {exc}",
                    "error": str(exc),
                }
            )

    def runtime_status(self) -> dict[str, Any]:
        self._sync_child_pids()
        rt = self.engine.runtime_status_summary()
        srv = rt.get("server") or {}
        snap = measure_llama_memory_snapshot()
        prof = self.engine.active_profile
        residency = (
            "full_vram"
            if (rt.get("is_loaded") and srv.get("full_vram_resident"))
            else ("hybrid" if rt.get("is_loaded") else "unloaded")
        )
        return {
            "startup": dict(self._startup_state),
            "active_model_id": self.engine.active_model_id,
            "display_name": prof.display_name if prof else self.engine.active_model_id,
            "tier": prof.tier if prof else "primary",
            "modality": prof.modality if prof else "text",
            "is_loaded": bool(rt.get("is_loaded", False)),
            "vision_enabled": bool(rt.get("vision_enabled", False)),
            "audio_enabled": False,
            "residency_mode": residency,
            "status_badge": rt.get("status_badge") or "",
            "runtime_backend": rt.get("runtime_backend", "llama.cpp"),
            "runtime_version": rt.get("runtime_version"),
            "cuda_model_buffer_mb": srv.get("cuda_model_buffer_mb", 0.0),
            "cpu_mapped_buffer_mb": srv.get("cpu_mapped_buffer_mb", 0.0),
            "cuda_host_model_buffer_mb": srv.get("cuda_host_model_buffer_mb", 0.0),
            "graph_splits": srv.get("graph_splits"),
            "offloaded_layers": srv.get("offloaded_layers"),
            "total_layers": srv.get("total_layers"),
            "full_vram_resident": bool(srv.get("full_vram_resident", False)),
            "runtime_memory_warning": rt.get("runtime_memory_warning"),
            "memory": {
                "ram_total_mb": snap.ram_total_mb,
                "ram_available_mb": snap.ram_available_mb,
                "ram_used_mb": snap.ram_used_mb,
                "vram_total_mb": snap.vram_total_mb,
                "vram_used_mb": snap.vram_allocated_mb,
                "vram_free_mb": snap.vram_free_mb,
            },
            "exa": {
                "enabled": self.exa_provider.is_enabled,
                "configured": self.exa_provider.is_configured,
                "has_api_key": self.exa_vault.has_api_key(),
                "ask_every_time": bool(self.exa_provider.config.ask_every_time),
                "search_type": self.exa_provider.config.search_type,
            },
            "rust_memory_backend": self._rust_diag,
            "process_registry": self.process_registry.snapshot(),
        }

    def list_profiles_with_preflight(self) -> dict[str, Any]:
        snap = measure_llama_memory_snapshot()
        remembered, rem_id = self.profile_catalog.read_remembered_selection()
        items = []
        for p in self.profile_catalog.list_profiles():
            pf = evaluate_profile_preflight(p, snap)
            art_ok, art_msg = check_profile_artifacts(p, project_root=self.project_root)
            items.append(
                {
                    "model_id": p.model_id,
                    "display_name": p.display_name,
                    "short_label": p.short_label,
                    "tier": p.tier,
                    "status": p.status,
                    "modality": p.modality,
                    "is_full_vram": p.is_full_vram,
                    "supports_vision": p.supports_vision,
                    "audio_enabled": False,
                    "context_length": p.context_length,
                    "batch_size": p.batch_size,
                    "ubatch_size": p.ubatch_size,
                    "lazy_mode": p.lazy_mode,
                    "load_mode": p.load_mode,
                    "override_tensor": p.override_tensor,
                    "artifacts_ok": art_ok,
                    "artifacts_message": art_msg,
                    "preflight": pf.to_dict(),
                    "warning": p.experimental_warning,
                    "notes": p.notes,
                    "is_active": p.model_id == self.engine.active_model_id,
                }
            )
        return {
            "primary_model_id": self.profile_catalog.primary_profile.model_id,
            "fallback_model_id": self.profile_catalog.fallback_profile.model_id,
            "active_model_id": self.engine.active_model_id,
            "remember_selection": remembered,
            "remembered_model_id": rem_id,
            "profiles": items,
        }

    def switch_profile(self, model_id: str, *, remember: Optional[bool] = None) -> dict[str, Any]:
        with self._op_lock:
            prof = self.profile_catalog.get_profile(model_id)
            if prof is None:
                return {"success": False, "error": f"Profil model '{model_id}' tidak ditemukan."}
            snap_before = measure_llama_memory_snapshot()
            res = self.engine.switch_model(
                prof.to_model_version(active_status=True),
                fallback_version=self.profile_catalog.fallback_profile.to_model_version(active_status=True),
                load_now=True,
            )
            if remember is not None and res.success:
                self.profile_catalog.save_remembered_selection(
                    remember=bool(remember), model_id=res.active_model_id
                )
            self._sync_model_registry_state(
                ram_before=snap_before.ram_available_mb,
                event_type="model_switch",
                detail=f"{res.previous_model_id} -> {res.active_model_id} (ok={res.success})",
            )
            return {
                "success": res.success,
                "active_model_id": res.active_model_id,
                "previous_model_id": res.previous_model_id,
                "fell_back": res.fell_back,
                "loaded_now": res.loaded_now,
                "message": res.message,
                "error": res.error,
                "telemetry": res.telemetry,
                "runtime": self.runtime_status(),
            }

    def enter_vision_mode(self) -> dict[str, Any]:
        with self._op_lock:
            snap_before = measure_llama_memory_snapshot()
            res = self.engine.switch_to_vision_profile(allow_fallback_to_qwen_vision=True)
            self._sync_model_registry_state(
                ram_before=snap_before.ram_available_mb,
                event_type="model_switch",
                detail=f"Vision mode requested -> {res.active_model_id} (ok={res.success}, fb={res.fell_back})",
            )
            return {
                "success": res.success,
                "active_model_id": res.active_model_id,
                "fell_back": res.fell_back,
                "message": res.message,
                "error": res.error,
                "telemetry": res.telemetry,
                "runtime": self.runtime_status(),
            }

    def exit_vision_mode(self) -> dict[str, Any]:
        with self._op_lock:
            snap_before = measure_llama_memory_snapshot()
            res = self.engine.switch_to_primary_profile()
            self._sync_model_registry_state(
                ram_before=snap_before.ram_available_mb,
                event_type="model_switch",
                detail=f"Returned to primary -> {res.active_model_id} (ok={res.success})",
            )
            return {
                "success": res.success,
                "active_model_id": res.active_model_id,
                "fell_back": res.fell_back,
                "message": res.message,
                "error": res.error,
                "telemetry": res.telemetry,
                "runtime": self.runtime_status(),
            }

    def unload_all(self) -> dict[str, Any]:
        with self._op_lock:
            self.engine.unload_active_model()
            if self.embedding_client is not None:
                try:
                    self.embedding_client.unload()
                except Exception:
                    pass
            gc.collect()
            self._sync_model_registry_state(
                event_type="model_unloaded",
                detail="Model inference & embedding dilepas secara eksplisit.",
            )
            return {"ok": True, "runtime": self.runtime_status()}

    def _ensure_session_greeting(self) -> str:
        """Generate CASSANDRA's adaptive opening greeting and insert it as message #1 of this session."""
        with self._session_lock:
            for m in self.session_messages:
                if m.get("role") == "assistant" and (m.get("meta") or {}).get("is_greeting"):
                    return str(m.get("content") or "")

            greeting_text = ""
            greeting_mode = "adaptive"
            try:
                gres = self.greeting_engine.generate_greeting(
                    session_id=self.current_session_id,
                    record_timestamp=True,
                    ignore_cooldown=True,
                )
                if gres and gres.message:
                    greeting_text = gres.message.strip()
                    greeting_mode = str(getattr(gres, "mode", "adaptive") or "adaptive")
            except Exception as exc:
                logger.warning("Adaptive greeting generation fell back safely: %s", exc)

            if not greeting_text:
                owner_name = (
                    self.owner_profile.preferred_name or self.owner_profile.display_name or ""
                ).strip()
                greeting_text = (
                    f"Halo {owner_name}, aku CASSANDRA. Gimana harimu sejauh ini? Cerita aja kalau ada yang lagi kamu pikirin."
                    if owner_name
                    else "Halo, aku CASSANDRA. Gimana harimu sejauh ini?"
                )
                greeting_mode = "fallback"

            msg = {
                "message_id": f"greet-{uuid.uuid4().hex[:10]}",
                "role": "assistant",
                "content": greeting_text,
                "image_paths": [],
                "meta": {
                    "is_greeting": True,
                    "greeting_mode": greeting_mode,
                    "model_id": self.engine.active_model_id,
                },
                "created_at": _utc_now(),
            }
            self.session_messages.insert(0, msg)
            return greeting_text

    def get_current_session(self) -> dict[str, Any]:
        with self._session_lock:
            if not self.session_messages:
                self._ensure_session_greeting()
            return {
                "session_id": self.current_session_id,
                "started_at_utc": self.session_started_at,
                "messages": list(self.session_messages),
                "memories_saved_count": self.session_saved_memories_count,
                "saved_topics": list(self.session_saved_topics[-12:]),
                "consolidated": self._session_consolidated,
            }

    def append_session_message(
        self,
        *,
        role: str,
        content: str,
        image_paths: list[str] | tuple[str, ...] = (),
        meta: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        msg = {
            "message_id": f"msg-{uuid.uuid4().hex[:12]}",
            "role": role,
            "content": content,
            "image_paths": list(image_paths),
            "meta": dict(meta or {}),
            "created_at": _utc_now(),
        }
        with self._session_lock:
            self.session_messages.append(msg)
            if role == "user":
                self._session_consolidated = False
        return msg

    def consolidate_current_session(self, *, reason: str = "session_end") -> dict[str, Any]:
        """Persist session summary, link stories/people, and ensure key facts survive into next session."""
        with self._session_lock:
            if self._session_consolidated:
                return {"consolidated": True, "skipped": True, "reason": "already_consolidated"}
            user_msgs = [m for m in self.session_messages if m.get("role") == "user"]
            if not user_msgs:
                self._session_consolidated = True
                return {"consolidated": False, "skipped": True, "reason": "no_user_messages"}

            session_id = self.current_session_id
            turn_count = len(user_msgs)
            topics = list(dict.fromkeys(self.session_saved_topics))[:8]
            snippets = [
                str(m.get("content") or "").strip().replace("\n", " ")[:180]
                for m in user_msgs[-6:]
                if str(m.get("content") or "").strip()
            ]
            self._session_consolidated = True

        linked = 0
        try:
            if self.memory_manager.is_auto_memory_enabled():
                linked = int(self.memory_extractor.people.connect_stories() or 0)
        except Exception as exc:
            logger.debug("Story link sweep skipped safely: %s", exc)

        summary_lines = [
            f"Sesi percakapan ({turn_count} pesan pengguna, {self.session_saved_memories_count} info tersimpan)."
        ]
        if snippets:
            summary_lines.append("Ringkasan hal yang disampaikan pengguna: " + " | ".join(snippets))
        summary_text = " ".join(summary_lines)[:900]

        saved_summary_id = None
        try:
            c_sum = self.memory_manager.save_conversation_summary(
                session_id=session_id,
                summary_text=summary_text,
                topics=topics or ["companion_session"],
                turn_count=turn_count,
            )
            saved_summary_id = getattr(c_sum, "summary_id", None)
            self.process_registry.record_event(
                "session_consolidated",
                f"Ringkasan sesi disimpan ({turn_count} pesan, {self.session_saved_memories_count} memori, {linked} cerita terhubung; reason={reason}).",
            )
        except Exception as exc:
            logger.warning("Failed saving session summary during consolidation: %s", exc)

        return {
            "consolidated": True,
            "session_id": session_id,
            "turn_count": turn_count,
            "memories_saved_count": self.session_saved_memories_count,
            "stories_linked": linked,
            "summary_id": saved_summary_id,
        }

    def reset_companion_session(self) -> dict[str, Any]:
        """Consolidate current session into long-term memory, then begin a fresh companion session."""
        with self._op_lock:
            prev_res = self.consolidate_current_session(reason="user_new_session")
            try:
                if hasattr(self.engine, "reset_session_context"):
                    self.engine.reset_session_context()
            except Exception:
                pass
            with self._session_lock:
                self.current_session_id = f"sess-{uuid.uuid4().hex[:10]}"
                self.session_started_at = _utc_now()
                self.session_messages = []
                self.session_saved_memories_count = 0
                self.session_saved_topics = []
                self._session_consolidated = False
            greeting = self._ensure_session_greeting()
            self._startup_state["greeting"] = greeting
            self.process_registry.record_event("session_started", f"Sesi baru {self.current_session_id} dimulai.")
            return {
                "previous_consolidation": prev_res,
                "session": self.get_current_session(),
            }

    def shutdown(self) -> None:
        with self._op_lock:
            self._shutdown_requested.set()
            try:
                self.consolidate_current_session(reason="app_shutdown")
            except Exception as exc:
                logger.warning("End-of-session consolidation warning: %s", exc)
            try:
                self.engine.unload_active_model()
            except Exception:
                pass
            if self.embedding_client is not None:
                try:
                    self.embedding_client.unload()
                except Exception:
                    pass
            self.process_registry.mark_shutdown()


def create_api_server(
    runtime: CassandraCoreRuntime,
    *,
    token: str,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ThreadingHTTPServer:
    """Create an authenticated loopback-only HTTP/SSE server bound to 127.0.0.1."""
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("CASSANDRA local API may ONLY bind to loopback 127.0.0.1.")
    expected_token = token.encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            logger.debug("IPC %s", fmt % args)

        def _check_auth(self) -> bool:
            hdr = (self.headers.get("Authorization") or "").strip()
            if not hdr.startswith("Bearer "):
                self._send_json({"error": "unauthorized", "message": "Missing Bearer token."}, status=401)
                return False
            got = hdr[7:].strip().encode("utf-8")
            if not hmac.compare_digest(got, expected_token):
                self._send_json({"error": "unauthorized", "message": "Invalid Bearer token."}, status=401)
                return False
            return True

        def _read_json_body(self) -> dict[str, Any]:
            try:
                clen = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                clen = 0
            if clen <= 0:
                return {}
            raw = self.rfile.read(min(clen, 4 * 1024 * 1024))
            try:
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                return {}

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_sse_event(self, event: str, data: dict[str, Any]) -> None:
            chunk = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = urllib.parse.parse_qs(parsed.query)

            try:
                if path == "/v1/health":
                    self._send_json({"ok": True, "pid": os.getpid(), "model_id": runtime.engine.active_model_id})
                elif path == "/v1/runtime/status":
                    self._send_json(runtime.runtime_status())
                elif path == "/v1/runtime/profiles":
                    self._send_json(runtime.list_profiles_with_preflight())
                elif path == "/v1/runtime/events":
                    snap = runtime.process_registry.snapshot()
                    self._send_json({"events": snap.get("events", []), "session_metrics": snap.get("session_metrics", {})})
                elif path == "/v1/session/current":
                    self._send_json(runtime.get_current_session())
                elif path == "/v1/conversations":
                    self._send_json({"conversations": runtime.conversations.list_conversations()})
                elif path.startswith("/v1/conversations/"):
                    cid = urllib.parse.unquote(path.split("/", 3)[3])
                    conv = runtime.conversations.get_conversation(cid)
                    if conv is None:
                        self._send_json({"error": "not_found"}, status=404)
                    else:
                        self._send_json(conv)
                elif path == "/v1/memory/items":
                    cat = qs.get("category", [None])[0]
                    q = qs.get("q", [None])[0]
                    items = runtime.memory_manager.list_memories(category=cat, search_query=q, limit=250)
                    self._send_json(
                        {
                            "items": [
                                {
                                    "memory_id": m.memory_id,
                                    "category": m.category,
                                    "memory_key": m.memory_key,
                                    "memory_value": m.memory_value,
                                    "detail": getattr(m, "detail", None),
                                    "confidence": m.confidence,
                                    "status": m.status,
                                    "updated_at": m.updated_at,
                                    "extraction_method": m.extraction_method,
                                }
                                for m in items
                            ]
                        }
                    )
                elif path == "/v1/memory/episodes":
                    eps = runtime.memory_manager.longitudinal.list_episodes(status="non_deleted", limit=100)
                    self._send_json(
                        {
                            "episodes": [
                                {
                                    "episode_id": e.episode_id,
                                    "topic": e.topic,
                                    "summary": e.summary,
                                    "status": e.status,
                                    "source": getattr(e, "extraction_provenance", "") or "",
                                    "people_names": list(getattr(e, "people_names", ()) or ()),
                                    "key_facts": list(getattr(e, "key_facts", ()) or ()),
                                    "latest_development": getattr(e, "latest_development", None),
                                    "created_at": e.created_at,
                                    "updated_at": e.updated_at,
                                }
                                for e in eps
                            ]
                        }
                    )
                elif path == "/v1/memory/rules":
                    rules = runtime.memory_manager.interaction_rules.list_rules(enabled_only=False)
                    self._send_json(
                        {
                            "rules": [
                                {
                                    "rule_id": r.rule_id,
                                    "rule_type": r.rule_type,
                                    "trigger_text": r.trigger_text,
                                    "response_text": r.response_text,
                                    "enabled": r.enabled,
                                    "trigger_count": r.trigger_count,
                                    "last_triggered_at": r.last_triggered_at,
                                    "created_at": r.created_at,
                                }
                                for r in rules
                            ]
                        }
                    )
                elif path == "/v1/people":
                    people = runtime.memory_manager.longitudinal.list_people(status="active", limit=100)
                    serialized_people = []
                    for p in people:
                        facts_out = []
                        for f in getattr(p, "facts", ()) or ():
                            if isinstance(f, dict):
                                facts_out.append(f)
                            else:
                                facts_out.append(
                                    {
                                        "fact_key": getattr(f, "fact_key", None),
                                        "fact_value": getattr(f, "fact_value", None),
                                        "text": getattr(f, "text", ""),
                                        "topic": getattr(f, "topic", ""),
                                        "source": getattr(f, "source", ""),
                                        "confidence": getattr(f, "confidence", 1.0),
                                        "status": getattr(f, "status", "active"),
                                        "told_at": getattr(f, "told_at", ""),
                                    }
                                )
                        serialized_people.append(
                            {
                                "person_id": p.person_id,
                                "canonical_name": p.canonical_name,
                                "preferred_reference": p.preferred_reference,
                                "aliases": list(p.aliases),
                                "relationship_to_user": p.relationship_to_user,
                                "relationship_status": getattr(p, "relationship_status", "confirmed"),
                                "verification_status": getattr(p, "relationship_status", "OWNER_CONFIRMED"),
                                "confidence": p.confidence,
                                "facts": facts_out,
                                "updated_at": p.updated_at,
                            }
                        )
                    self._send_json({"people": serialized_people})
                elif path == "/v1/knowledge/documents":
                    docs = runtime.rag_store.list_documents(profile_id=runtime.owner_profile.profile_id)
                    self._send_json(
                        {
                            "knowledge_dir": str(runtime.knowledge_dir),
                            "documents": [
                                {
                                    "doc_id": getattr(d, "doc_id", None) or (d.get("doc_id") if isinstance(d, dict) else None),
                                    "title": getattr(d, "title", None) or (d.get("title") if isinstance(d, dict) else ""),
                                    "source_path": getattr(d, "source_path", None) or (d.get("source_path") if isinstance(d, dict) else ""),
                                    "modality": getattr(d, "modality", None) or (d.get("modality") if isinstance(d, dict) else "text"),
                                    "chunk_count": getattr(d, "chunk_count", 0) if not isinstance(d, dict) else d.get("chunk_count", 0),
                                    "updated_at": getattr(d, "updated_at", "") if not isinstance(d, dict) else d.get("updated_at", ""),
                                }
                                for d in docs
                            ],
                        }
                    )
                elif path == "/v1/research/status":
                    self._send_json(
                        {
                            "enabled": runtime.exa_provider.is_enabled,
                            "configured": runtime.exa_provider.is_configured,
                            "has_api_key": runtime.exa_vault.has_api_key(),
                            "ask_every_time": bool(runtime.exa_provider.config.ask_every_time),
                            "search_type": runtime.exa_provider.config.search_type,
                            "max_results": runtime.exa_provider.config.max_results,
                        }
                    )
                elif path == "/v1/settings":
                    remembered, rem_id = runtime.profile_catalog.read_remembered_selection()
                    self._send_json(
                        {
                            "auto_memory_enabled": runtime.memory_manager.is_auto_memory_enabled(),
                            "adaptive_greeting_enabled": runtime.memory_manager.is_adaptive_greeting_enabled(),
                            "remember_model_selection": remembered,
                            "remembered_model_id": rem_id,
                            "exa_enabled": runtime.exa_provider.is_enabled,
                            "exa_ask_every_time": bool(runtime.exa_provider.config.ask_every_time),
                            "owner_name": runtime.owner_profile.preferred_name or runtime.owner_profile.display_name,
                            "db_path": str(runtime.db_path),
                            "rag_db_path": str(runtime.rag_db_path),
                        }
                    )
                else:
                    self._send_json({"error": "not_found", "path": path}, status=404)
            except Exception as exc:
                logger.exception("GET %s failed", path)
                self._send_json({"error": "internal_error", "message": str(exc)}, status=500)

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            body = self._read_json_body()

            try:
                if path == "/v1/runtime/startup":
                    self._send_json(runtime.start_async_startup())
                elif path == "/v1/runtime/switch":
                    mid = str(body.get("model_id") or "").strip()
                    rem = body.get("remember")
                    self._send_json(runtime.switch_profile(mid, remember=rem))
                elif path == "/v1/runtime/vision/enter":
                    self._send_json(runtime.enter_vision_mode())
                elif path == "/v1/runtime/vision/exit":
                    self._send_json(runtime.exit_vision_mode())
                elif path == "/v1/runtime/unload":
                    self._send_json(runtime.unload_all())
                elif path == "/v1/runtime/register_ui":
                    pid = int(body.get("pid") or 0)
                    label = str(body.get("label") or "CASSANDRA Desktop UI (Tauri)")
                    if pid > 0:
                        runtime.process_registry.register_process("cassandra_ui", pid, label=label)
                    self._send_json({"ok": True})
                elif path == "/v1/runtime/shutdown":
                    self._send_json({"ok": True, "message": "Shutting down CASSANDRA core cleanly."})
                    threading.Thread(
                        target=lambda: (time.sleep(0.15), runtime.shutdown(), self.server.shutdown()),
                        daemon=True,
                    ).start()
                elif path == "/v1/session/reset":
                    self._send_json(runtime.reset_companion_session())
                elif path == "/v1/conversations":
                    conv = runtime.conversations.create_conversation(str(body.get("title") or "Percakapan Baru"))
                    self._send_json(conv, status=201)
                elif path == "/v1/chat/stream":
                    self._handle_chat_stream(body)
                elif path == "/v1/memory/items":
                    outcome = runtime.memory_manager.save_candidate(
                        MemoryCandidate(
                            category=str(body.get("category") or "profile").strip(),
                            memory_key=str(body.get("memory_key") or "").strip(),
                            memory_value=str(body.get("memory_value") or "").strip(),
                            confidence=1.0,
                            source_request_id=f"ui-{uuid.uuid4().hex[:8]}",
                        ),
                        allow_user_manual_edit=True,
                    )
                    self._send_json({"action": outcome.action, "reason": outcome.reason_detail})
                elif path == "/v1/knowledge/ingest":
                    fpath = str(body.get("file_path") or "").strip()
                    if not fpath or not Path(fpath).is_file():
                        self._send_json({"error": "file_not_found", "message": "File tidak ditemukan."}, status=400)
                        return
                    runtime.process_registry.record_event("embedding_active", f"Ingest {Path(fpath).name}")
                    res = runtime.ingestor.ingest_file(fpath, profile_id=runtime.owner_profile.profile_id)
                    runtime._sync_child_pids()
                    self._send_json(
                        {
                            "ok": getattr(res, "status", "") in ("indexed", "unchanged", "ok"),
                            "status": getattr(res, "status", str(res)),
                            "chunks": getattr(res, "chunk_count", 0),
                            "message": getattr(res, "message", ""),
                        }
                    )
                elif path == "/v1/knowledge/search":
                    q = str(body.get("query") or "").strip()
                    runtime.process_registry.record_event("rag_query", "Pencarian Knowledge Base lokal")
                    hits_raw = (
                        runtime.rag_store.search_local_knowledge_hybrid(
                            query=q,
                            profile_id=runtime.owner_profile.profile_id,
                            embedding_backend=runtime.embedding_client,
                            top_k=max(1, min(20, int(body.get("top_k") or 5))),
                        )
                        if q
                        else []
                    )
                    runtime._sync_child_pids()
                    hits = [
                        {
                            "hit_id": h.hit_id,
                            "doc_id": h.doc_id,
                            "source_type": h.source_type,
                            "title": h.title,
                            "source_path": h.source_path,
                            "text": h.text,
                            "score": round(float(h.score), 4),
                            "channels": list(h.channels),
                            "heading": h.heading,
                            "page_number": h.page_number,
                            "asset_type": h.asset_type,
                        }
                        for h in hits_raw
                    ]
                    self._send_json({"query": q, "hits": hits})
                elif path == "/v1/research/test":
                    res = runtime.exa_provider.test_connection()
                    self._send_json(dict(res.__dict__))
                elif path == "/v1/research/config":
                    changed_cfg = False
                    if "enabled" in body:
                        runtime.exa_provider.config.enabled = bool(body["enabled"])
                        runtime.config.setdefault("hybrid_rag", {})["external_search_enabled"] = bool(body["enabled"])
                        changed_cfg = True
                    if "ask_every_time" in body:
                        runtime.exa_provider.config.ask_every_time = bool(body["ask_every_time"])
                        runtime.config.setdefault("hybrid_rag", {})["exa_ask_every_time"] = bool(body["ask_every_time"])
                        changed_cfg = True
                    if changed_cfg and runtime._persist_app_config_allowed:
                        runtime.persist_app_config()
                    if "api_key" in body and str(body["api_key"]).strip():
                        runtime.exa_vault.save_api_key(str(body["api_key"]).strip())
                    self._send_json(
                        {
                            "ok": True,
                            "enabled": runtime.exa_provider.is_enabled,
                            "configured": runtime.exa_provider.is_configured,
                            "has_api_key": runtime.exa_vault.has_api_key(),
                            "ask_every_time": bool(runtime.exa_provider.config.ask_every_time),
                        }
                    )
                elif path == "/v1/research/search":
                    q = str(body.get("query") or "").strip()
                    p_terms, d_terms = runtime.rag_orchestrator._collect_private_terms()
                    outcome = runtime.exa_provider.exa_search(
                        q,
                        num_results=int(body.get("num_results") or 5),
                        search_type=str(body.get("search_type") or "auto"),
                        personal_memory_values=p_terms,
                        local_doc_terms=d_terms,
                        user_confirmed=True,
                    )
                    runtime.process_registry.record_event("rag_query", "Exa Research manual search")
                    self._send_json(dict(outcome.normalized_payload))
                else:
                    self._send_json({"error": "not_found", "path": path}, status=404)
            except Exception as exc:
                logger.exception("POST %s failed", path)
                self._send_json({"error": "internal_error", "message": str(exc)}, status=500)

        def do_PATCH(self) -> None:
            if not self._check_auth():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            body = self._read_json_body()
            try:
                if path == "/v1/settings":
                    if "auto_memory_enabled" in body:
                        if body["auto_memory_enabled"]:
                            runtime.memory_manager.resume_auto_memory()
                        else:
                            runtime.memory_manager.pause_auto_memory()
                    if "adaptive_greeting_enabled" in body:
                        runtime.memory_manager.set_adaptive_greeting_enabled(bool(body["adaptive_greeting_enabled"]))
                    if "remember_model_selection" in body:
                        runtime.profile_catalog.save_remembered_selection(
                            remember=bool(body["remember_model_selection"]),
                            model_id=str(body.get("model_id") or runtime.engine.active_model_id),
                        )
                    self._send_json({"ok": True})
                elif path.startswith("/v1/memory/rules/"):
                    rid = urllib.parse.unquote(path.split("/", 4)[4])
                    enabled = bool(body.get("enabled", True))
                    ok = runtime.memory_manager.interaction_rules.set_rule_enabled(rid, enabled)
                    self._send_json({"ok": bool(ok), "rule_id": rid, "enabled": enabled})
                else:
                    self._send_json({"error": "not_found"}, status=404)
            except Exception as exc:
                self._send_json({"error": "internal_error", "message": str(exc)}, status=500)

        def do_DELETE(self) -> None:
            if not self._check_auth():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            try:
                if path.startswith("/v1/conversations/"):
                    cid = urllib.parse.unquote(path.split("/", 3)[3])
                    self._send_json({"deleted": runtime.conversations.delete_conversation(cid)})
                elif path.startswith("/v1/memory/items/"):
                    mid = urllib.parse.unquote(path.split("/", 4)[4])
                    ok = runtime.memory_manager.delete_memory(mid)
                    self._send_json({"deleted": bool(ok)})
                elif path.startswith("/v1/memory/rules/"):
                    rid = urllib.parse.unquote(path.split("/", 4)[4])
                    ok = runtime.memory_manager.interaction_rules.delete_rule(rid)
                    self._send_json({"deleted": bool(ok)})
                elif path.startswith("/v1/knowledge/documents/"):
                    did = urllib.parse.unquote(path.split("/", 4)[4])
                    ok = runtime.ingestor.delete_document(doc_id=did, profile_id=runtime.owner_profile.profile_id)
                    self._send_json({"deleted": bool(ok)})
                else:
                    self._send_json({"error": "not_found"}, status=404)
            except Exception as exc:
                self._send_json({"error": "internal_error", "message": str(exc)}, status=500)

        def _handle_chat_stream(self, body: dict[str, Any]) -> None:
            user_msg = str(body.get("message") or "").strip()
            conv_id = str(body.get("conversation_id") or "").strip()
            use_single_session = not conv_id
            image_paths = [str(p) for p in (body.get("image_paths") or []) if str(p).strip()]
            auto_vision = bool(body.get("auto_vision_switch", True))
            return_to_primary = bool(body.get("return_to_primary_after_vision", False))

            if not user_msg and not image_paths:
                self._send_json({"error": "empty_message", "message": "Pesan tidak boleh kosong."}, status=400)
                return

            if use_single_session:
                sess = runtime.get_current_session()
                conv_id = sess["session_id"]
                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in sess["messages"][-16:]
                    if m.get("role") in ("user", "assistant")
                ]
                runtime.append_session_message(
                    role="user", content=user_msg or "[Lampiran Gambar]", image_paths=image_paths
                )
            else:
                conv_obj = runtime.conversations.get_conversation(conv_id)
                history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in (conv_obj.get("messages", []) if conv_obj else [])[-14:]
                    if m.get("role") in ("user", "assistant")
                ]
                runtime.conversations.append_message(
                    conv_id, role="user", content=user_msg or "[Lampiran Gambar]", image_paths=image_paths
                )

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            switched_for_vision = False
            try:
                # Section 1.3 Vision Lifecycle: if user attaches image(s) while in Full-VRAM Text mode
                if image_paths and not bool(runtime.llama_backend.server_manager.vision_enabled):
                    if auto_vision:
                        self._send_sse_event("status", {"message": "Menghentikan Full-VRAM Text & memuat profil Vision..."})
                        v_res = runtime.enter_vision_mode()
                        if not v_res.get("success"):
                            self._send_sse_event(
                                "error",
                                {"message": v_res.get("error") or v_res.get("message") or "Gagal memuat profil Vision."},
                            )
                            return
                        switched_for_vision = True
                        self._send_sse_event(
                            "status",
                            {"message": f"Vision aktif ({v_res.get('active_model_id')}). Menganalisis gambar..."},
                        )

                def _status_cb(msg: str) -> None:
                    try:
                        self._send_sse_event("status", {"message": msg})
                    except Exception:
                        pass

                result = runtime.engine.generate_reply(
                    user_message=user_msg or "Jelaskan gambar yang dilampirkan.",
                    history=history,
                    status_callback=_status_cb,
                    image_paths=tuple(image_paths),
                )

                # Stream tokens progressively to the Tauri UI for crisp responsive rendering
                text = result.response_text or ""
                words = text.split(" ")
                for idx, w in enumerate(words):
                    tok = w if idx == len(words) - 1 else (w + " ")
                    self._send_sse_event("token", {"delta": tok})

                # Post-turn personal memory extraction, people learning & story linking
                memory_saved_count = 0
                memory_saved_categories: list[str] = []
                batch = getattr(result, "precommitted_memory_batch", None)
                recent_user = [m["content"] for m in history if m["role"] == "user"][-5:]
                if batch is None:
                    try:
                        if result.used_model:
                            batch = runtime.memory_extractor.process_turn(
                                user_message=user_msg,
                                assistant_response=text,
                                source_request_id=result.request_id,
                                recent_user_messages=recent_user,
                            )
                        else:
                            runtime.memory_extractor.learn_people(
                                user_message=user_msg,
                                recent_user_messages=recent_user,
                            )
                    except Exception as ex:
                        logger.debug("Post-turn memory extraction skipped safely: %s", ex)

                if batch is not None:
                    try:
                        saved_outcomes = [
                            o for o in getattr(batch, "outcomes", ()) or ()
                            if getattr(o, "action", "") in ("created", "updated", "merged")
                        ]
                        ep_count = len(getattr(batch, "saved_episodes", ()) or ())
                        people_count = len(getattr(batch, "saved_people", ()) or ())
                        rules_count = len(getattr(batch, "saved_rules", ()) or ())
                        memory_saved_count = len(saved_outcomes) + ep_count + people_count + rules_count
                        cats = {
                            str(getattr(getattr(o, "candidate", None), "category", "") or "memory")
                            for o in saved_outcomes
                        }
                        if ep_count:
                            cats.add("story")
                        if people_count:
                            cats.add("people")
                        if rules_count:
                            cats.add("rule")
                        memory_saved_categories = sorted(c for c in cats if c)
                    except Exception:
                        pass

                if memory_saved_count > 0:
                    with runtime._session_lock:
                        runtime.session_saved_memories_count += memory_saved_count
                        for c in memory_saved_categories:
                            if c not in runtime.session_saved_topics:
                                runtime.session_saved_topics.append(c)
                    try:
                        runtime.memory_extractor.people.connect_stories()
                    except Exception:
                        pass

                meta = {
                    "model_id": result.model_id,
                    "latency_ms": result.latency_ms,
                    "tokens_per_second": result.tokens_per_second,
                    "prompt_tokens": result.prompt_tokens,
                    "generated_tokens": result.generated_tokens,
                    "rag_route": result.rag_route,
                    "rag_used_local_knowledge": result.rag_used_local_knowledge,
                    "rag_used_external_web": result.rag_used_external_web,
                    "rag_citations": list(result.rag_citations),
                    "retrieved_memory_ids": list(result.retrieved_memory_ids),
                    "conversation_level": result.conversation_level,
                    "switched_for_vision": switched_for_vision,
                    "memory_saved_count": memory_saved_count,
                    "memory_saved_categories": memory_saved_categories,
                }
                if use_single_session:
                    saved_msg = runtime.append_session_message(role="assistant", content=text, meta=meta)
                else:
                    saved_msg = runtime.conversations.append_message(
                        conv_id, role="assistant", content=text, meta=meta
                    )

                # Record telemetry for Resource Monitor
                if result.rag_used_local_knowledge or result.rag_used_external_web:
                    runtime.process_registry.record_event(
                        "rag_query",
                        f"route={result.rag_route}, cites={len(result.rag_citations)}",
                    )
                runtime._sync_model_registry_state(
                    event_type="inference_completed",
                    detail=f"{result.model_id} · {result.latency_ms:.0f} ms · {result.tokens_per_second or 0} tok/s",
                )

                if switched_for_vision and return_to_primary:
                    self._send_sse_event("status", {"message": "Kembali ke Gemma Full-VRAM Text..."})
                    runtime.exit_vision_mode()

                self._send_sse_event(
                    "done",
                    {
                        "session_id": conv_id,
                        "conversation_id": conv_id,
                        "message": saved_msg,
                        "memories_saved_total": runtime.session_saved_memories_count,
                        "runtime": runtime.runtime_status(),
                    },
                )
            except InferenceError as exc:
                self._send_sse_event("error", {"message": str(exc)})
            except Exception as exc:
                logger.exception("Chat stream failed")
                self._send_sse_event("error", {"message": f"Kesalahan inferensi: {exc}"})

    return ThreadingHTTPServer((host, int(port)), _Handler)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CASSANDRA Authenticated Local Core API Service")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--db-path", default="")
    ap.add_argument("--rag-db-path", default="")
    ap.add_argument("--conv-db-path", default="")
    ap.add_argument("--skip-preload", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    token = os.environ.get("CASSANDRA_IPC_TOKEN", "").strip()
    if not token:
        token = secrets.token_hex(32)

    runtime = CassandraCoreRuntime(
        db_path=Path(args.db_path) if args.db_path else None,
        rag_db_path=Path(args.rag_db_path) if args.rag_db_path else None,
        conv_db_path=Path(args.conv_db_path) if args.conv_db_path else None,
        skip_preload=bool(args.skip_preload),
    )
    server = create_api_server(runtime, token=token, host=args.host, port=args.port)
    bound_host, bound_port = server.server_address

    def _on_signal(_sig: int, _frame: Any) -> None:
        threading.Thread(
            target=lambda: (runtime.shutdown(), server.shutdown()),
            daemon=True,
        ).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_signal)
        except Exception:
            pass

    # Machine-readable readiness line consumed by Tauri Rust backend (NEVER prints token!)
    print(
        f"CASSANDRA_CORE_READY {json.dumps({'host': bound_host, 'port': bound_port, 'pid': os.getpid()})}",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        runtime.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

