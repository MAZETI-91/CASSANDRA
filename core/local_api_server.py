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
from collections import deque
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from continual_learning.experience_store import ExperienceStore
from continual_learning.memory.longitudinal_memory import (
    RELATIONSHIP_DISPLAY_ID,
    VALID_RELATIONSHIPS,
)
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import (
    MemoryCandidate,
    MemoryItem,
    MemoryManager,
    MemoryPolicyRejectedError,
    MemoryStoreError,
)
from continual_learning.memory.memory_policy import MemoryPolicy
from continual_learning.memory.memory_ranker import MemoryRanker
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.person_registry import Person
from continual_learning.social_memory import RelationshipRecord, RelationshipStatus
from continual_learning.user_profiles import (
    ActiveSpeaker,
    ConsentState,
    LinkEvidence,
    ProfileContext,
    ProfileError,
)
from core.adaptive_greeting import AdaptiveGreetingEngine
from core.attribution import StatementAttribution
from core.backends.llama_cpp_backend import LlamaCppBackend, measure_llama_memory_snapshot
from core.inference import InferenceEngine, InferenceError
from core.model_loader import ModelLoader
from core.model_monitor import ModelMonitor
from core.model_profiles import (
    GEMMA4_AUDIO_FULL_VRAM_MODEL_ID,
    ModelProfileCatalog,
    check_profile_artifacts,
    evaluate_profile_preflight,
)
from core.model_registry import ModelRegistry
from core.process_registry import RuntimeProcessRegistry
from core.rust_memory_backend import RustMemoryScoringBackend
from core.speaker_session_service import PreSendDecision, SpeakerSessionService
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
from voice import (
    AudioCaptureError,
    VoiceInputService,
    WakeWordConfig,
    WakeWordEvent,
    WakeWordModelError,
    WakeWordService,
)

logger = logging.getLogger("cassandra.local_api")

_RELATIONSHIP_VERIFICATION_LABELS_ID: dict[str, str] = {
    RelationshipStatus.OWNER_CONFIRMED.value: "Dikonfirmasi Pemilik",
    RelationshipStatus.OWNER_CORRECTED.value: "Diperbaiki Pemilik",
    RelationshipStatus.SELF_CLAIMED.value: "Klaim Sendiri (Belum Dipastikan Pemilik)",
    RelationshipStatus.DISPUTED.value: "Tidak Cocok dengan Catatan Pemilik",
    RelationshipStatus.OUTDATED.value: "Sudah Tidak Berlaku",
    RelationshipStatus.UNKNOWN.value: "Belum Ada Catatan",
}

_IDENTITY_VERIFICATION_LABELS_ID: dict[str, str] = {
    "DEVICE_OWNER": "Pemilik Perangkat",
    "OWNER_LINKED": "Dikonfirmasi Pemilik",
    "SELF_CLAIMED_TEXT": "Klaim Teks (Belum Terverifikasi Biometrik)",
    "UNLINKED_VISITOR": "Pengunjung (Klaim Teks)",
    "MENTIONED_ONLY": "Dari Cerita Pemilik (Belum Pernah Ngobrol)",
}

_EXTRACTION_METHOD_LABELS_ID: dict[str, str] = {
    "user_manual": "Edit / Input Manual Pengguna",
    "user_explicit": "Permintaan Simpan Eksplisit",
    "rule_structured": "Ekstraksi Percakapan Otomatis",
    "reconciliation": "Rekonsiliasi Memori Historis",
    "system_seed": "Bawaan Sistem",
}

_RELATIONSHIP_OPTIONS: list[dict[str, str]] = [
    {"value": k, "label": v} for k, v in RELATIONSHIP_DISPLAY_ID.items()
]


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

        # Restore legacy M5.6 / M5.6.2 Speaker Identity, SocialMemory & Isolation pipeline
        self.speaker_service = SpeakerSessionService(
            memory_manager=self.memory_manager,
            memory_extractor=self.memory_extractor,
            on_context_reset=(
                lambda: self.engine.reset_session_context()
                if hasattr(self.engine, "reset_session_context")
                else None
            ),
        )
        self.speaker_service.start(identified=True)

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
        self._memory_traces_lock = threading.Lock()
        self.memory_turn_traces: deque[dict[str, Any]] = deque(maxlen=100)
        self.memory_trace_log_path: Path = self.db_path.parent / "logs" / "memory_pipeline_traces.jsonl"

        # Voice V0.1: Isolated local CPU-only openWakeWord subsystem (Default OFF unless explicitly opted-in)
        raw_ww_cfg = (self.config.get("voice") or {}).get("wake_word") if isinstance(self.config, dict) else None
        wake_cfg = WakeWordConfig.from_dict(raw_ww_cfg if isinstance(raw_ww_cfg, dict) else {})
        if skip_preload:
            # Never auto-open OS microphone during isolated test/headless runtimes
            wake_cfg.enabled = False
        self.wake_word_service = WakeWordService(
            config=wake_cfg,
            models_dir=self.project_root / "models" / "voice" / "openwakeword",
            custom_models_dir=self.project_root / "models" / "voice" / "custom",
            on_config_persist=self._persist_wake_word_config,
            on_wake_callback=self._on_wake_word_detected,
        )
        self.voice_input_service = VoiceInputService(
            transcribe_fn=self._transcribe_voice_wav,
            wake_word_service=self.wake_word_service,
            gemma_audio_ready_fn=self.llama_backend.supports_native_audio,
            models_dir=self.project_root / "models" / "voice" / "openwakeword",
        )

        if not skip_preload:
            self.start_async_startup()
        else:
            self._ensure_session_greeting()

    def _persist_wake_word_config(self, cfg: WakeWordConfig) -> None:
        self.config.setdefault("voice", {})["wake_word"] = cfg.to_persisted_dict()
        if self._persist_app_config_allowed:
            self.persist_app_config()

    def _on_wake_word_detected(self, ev: WakeWordEvent) -> None:
        """Record metadata-only wake event (ZERO raw audio, NEVER elevates speaker identity/auth)."""
        self.process_registry.record_event(
            "wake_word_detected",
            f"model={ev.model_id} phrase={ev.active_phrase} score={ev.score:.2f} placeholder={ev.is_placeholder_model}",
        )

    def _transcribe_voice_wav(self, wav_bytes: bytes, language_hint: str = "id") -> dict[str, Any]:
        """Transcribe recorded in-memory 16 kHz mono WAV via Gemma 4 E4B native audio (ZERO extra STT model).

        If the active runtime is Full-VRAM Text (``--no-mmproj``), automatically loads the on-demand
        Gemma 4 E4B Full-VRAM + CPU-projector Native Audio profile (``--no-mmproj-offload``, ~0 MiB extra VRAM)
        once per session, then transcribes locally in RAM without writing audio to disk.
        """
        auto_switched = False
        with self._op_lock:
            if not self.llama_backend.supports_native_audio():
                sw = self.switch_profile(GEMMA4_AUDIO_FULL_VRAM_MODEL_ID, remember=False)
                if not sw.get("success") or not self.llama_backend.supports_native_audio():
                    raise RuntimeError(
                        str(sw.get("error") or sw.get("message") or "Gagal memuat Gemma 4 Native Audio.")
                    )
                auto_switched = True
            res = self.llama_backend.transcribe_audio_wav(wav_bytes, language_hint=language_hint)
            res["auto_switched_audio_profile"] = auto_switched
            self.process_registry.record_event(
                "voice_stt_completed",
                f"model={res.get('model_id')} ms={res.get('transcribe_ms')} auto_switched={auto_switched}",
            )
            return res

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
            "audio_enabled": bool(rt.get("audio_enabled", False)),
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
            "speaker": self.speaker_service.speaker_view(),
            "wake_word": self.wake_word_service.get_status().to_dict(),
            "voice_input": self.voice_input_service.get_status(),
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
                "speaker": self.speaker_service.speaker_view(),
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
            if role == "user" and not (meta or {}).get("is_visitor_message"):
                self._session_consolidated = False
        return msg

    def consolidate_current_session(self, *, reason: str = "session_end") -> dict[str, Any]:
        """Persist owner session summary, link stories/people, and isolate visitor messages."""
        owner_pid = self.owner_profile.profile_id
        with self._session_lock:
            if self._session_consolidated:
                return {"consolidated": True, "skipped": True, "reason": "already_consolidated"}
            # Strict speaker isolation: NEVER leak visitor messages into owner's conversation_summaries
            user_msgs = [
                m
                for m in self.session_messages
                if m.get("role") == "user"
                and not (m.get("meta") or {}).get("is_visitor_message")
                and (m.get("meta") or {}).get("speaker_profile_id") in (None, "", owner_pid)
            ]
            if not user_msgs:
                self._session_consolidated = True
                return {"consolidated": False, "skipped": True, "reason": "no_owner_messages"}

            session_id = self.current_session_id
            turn_count = len(user_msgs)
            topics = list(dict.fromkeys(self.session_saved_topics))[:8]
            snippets = [
                str(m.get("content") or "").strip().replace("\n", " ")[:180]
                for m in user_msgs[-6:]
                if str(m.get("content") or "").strip()
            ]
            self._session_consolidated = True

        owner_speaker = ActiveSpeaker.of(self.owner_profile)
        linked = 0
        saved_summary_id = None
        with self.memory_manager.profile_context.bound(owner_pid, owner_speaker):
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
            self.speaker_service.reset_for_new_session()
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

    # ------------------------------------------------------------------
    # Speaker-Scoped Memory & Owner-Gated People CRUD Helpers (M5.6/P0/P1)
    # ------------------------------------------------------------------

    def _active_speaker_context(self) -> tuple[str, ActiveSpeaker]:
        sp = self.speaker_service.speaker
        return sp.profile_id, sp

    def serialize_memory_item(self, m: MemoryItem) -> dict[str, Any]:
        attr = StatementAttribution.from_json(getattr(m, "attribution", None))
        attr_dict: Optional[dict[str, Any]] = None
        associated_person: Optional[str] = None
        if attr is not None:
            attr_dict = {
                "speaker": attr.speaker,
                "speaker_id": attr.speaker_id,
                "subjects": list(attr.subjects),
                "stance": attr.stance.value,
                "basis": attr.basis.value,
                "heard_from": attr.heard_from,
                "about_time": attr.about_time,
                "said_at": attr.said_at,
                "speaker_confidence": round(float(attr.speaker_confidence), 2),
                "note": attr.note(),
            }
            if attr.subjects:
                associated_person = ", ".join(attr.subjects)
            elif attr.speaker:
                associated_person = attr.speaker
        if not associated_person:
            sp_name = self.speaker_service.speaker_view().get("name")
            associated_person = str(sp_name) if sp_name else None

        method = str(getattr(m, "extraction_method", "") or "rule_structured")
        source_label = _EXTRACTION_METHOD_LABELS_ID.get(method, method)
        if attr is not None and attr.speaker:
            source_label = f"{source_label} · oleh {attr.speaker}"
        return {
            "memory_id": m.memory_id,
            "category": m.category,
            "memory_key": m.memory_key,
            "memory_value": m.memory_value,
            "detail": getattr(m, "detail", None),
            "confidence": round(float(m.confidence), 3),
            "importance": round(float(getattr(m, "importance", 0.5)), 3),
            "status": m.status,
            "privacy_class": str(getattr(m, "privacy_class", "local_private") or "local_private"),
            "extraction_method": method,
            "source_label": source_label,
            "source_request_id": getattr(m, "source_request_id", None),
            "created_at": getattr(m, "created_at", m.updated_at),
            "updated_at": m.updated_at,
            "last_accessed_at": getattr(m, "last_accessed_at", None),
            "expires_at": getattr(m, "expires_at", None),
            "attribution": attr_dict,
            "associated_person": associated_person,
        }

    def _serialize_person_entry(
        self,
        person: Person,
        contact: Optional[Any],
    ) -> dict[str, Any]:
        profile = person.profile
        rstate = self.speaker_service.social.state(profile) if (profile and not person.is_owner) else None
        attrs = self.speaker_service.registry.attributes(contact) if contact is not None else None

        # Relationship status (lifecycle: active/ended) kept STRICTLY separate from verification status!
        rel_code = (
            (contact.relationship_to_user if contact is not None else None)
            or (rstate.relationship if rstate is not None else None)
            or ("owner" if person.is_owner else "acquaintance")
        )
        rel_label = (
            "Pemilik Perangkat"
            if person.is_owner
            else RELATIONSHIP_DISPLAY_ID.get(rel_code, rel_code)
        )
        rel_lifecycle = (
            "active"
            if person.is_owner
            else str(getattr(contact, "relationship_status", "active") or "active")
        )

        # Relationship verification status (who confirmed the relationship)
        if person.is_owner:
            ver_status = RelationshipStatus.OWNER_CONFIRMED.value
        elif rstate is not None and rstate.status != RelationshipStatus.UNKNOWN:
            ver_status = rstate.status.value
        elif attrs is not None:
            ver_status = attrs.verification_status.value
        else:
            ver_status = RelationshipStatus.UNKNOWN.value

        # Identity verification status (how speaker identity is linked — NEVER claims biometric!)
        if person.is_owner:
            id_ver_status = "DEVICE_OWNER"
        elif profile is not None:
            if profile.link_evidence == LinkEvidence.OWNER.value:
                id_ver_status = "OWNER_LINKED"
            elif profile.link_evidence == LinkEvidence.SELF.value:
                id_ver_status = "SELF_CLAIMED_TEXT"
            else:
                id_ver_status = "UNLINKED_VISITOR"
        else:
            id_ver_status = "MENTIONED_ONLY"

        facts_out: list[dict[str, Any]] = []
        if contact is not None:
            for f in getattr(contact, "facts", ()) or ():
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

        pstats = self.memory_manager.profiles.memory_stats(profile.profile_id) if profile is not None else None
        conv_count, msg_count = (
            self.memory_manager.profiles.interaction_counts(profile.profile_id)
            if profile is not None
            else (0, 0)
        )
        canonical = contact.canonical_name if contact is not None else person.name
        preferred = (
            (contact.preferred_reference if contact is not None else None)
            or (profile.preferred_name if profile is not None else None)
        )
        aliases_list: list[str] = []
        seen_a = {canonical.lower()}
        raw_aliases = list(contact.aliases) if contact is not None else list(person.aliases)
        for al in (*raw_aliases, *person.aliases):
            s = str(al or "").strip()
            if s and s.lower() not in seen_a:
                seen_a.add(s.lower())
                aliases_list.append(s)

        rel_source = (
            "DEVICE_OWNER"
            if person.is_owner
            else (
                attrs.relationship_source.value
                if (attrs is not None and attrs.relationship_source is not None)
                else (
                    "SELF_INTRODUCTION"
                    if (rstate is not None and rstate.claim is not None and not rstate.verified)
                    else ("OWNER_STATEMENT" if contact is not None else "UNKNOWN")
                )
            )
        )

        return {
            "person_id": contact.person_id if contact is not None else person.key,
            "person_key": person.key,
            "known_person_id": contact.person_id if contact is not None else None,
            "profile_id": profile.profile_id if profile is not None else None,
            "kind": person.kind.value,
            "is_owner": person.is_owner,
            "canonical_name": canonical,
            "display_name": person.name,
            "preferred_reference": preferred,
            "aliases": aliases_list,
            "owner_given_nickname": attrs.owner_given_nickname if attrs is not None else None,
            "name_chosen_by_themself": attrs.name_chosen_by_themself if attrs is not None else None,
            "relationship_to_user": rel_code,
            "relationship_label": rel_label,
            "relationship_status": rel_lifecycle,
            "verification_status": ver_status,
            "verification_label": _RELATIONSHIP_VERIFICATION_LABELS_ID.get(ver_status, ver_status),
            "identity_verification_status": id_ver_status,
            "identity_verification_label": _IDENTITY_VERIFICATION_LABELS_ID.get(id_ver_status, id_ver_status),
            "relationship_source": rel_source,
            "claimed_relationship": rstate.claim.relationship if (rstate and rstate.claim) else None,
            "claimed_relationship_label": (
                RELATIONSHIP_DISPLAY_ID.get(rstate.claim.relationship, rstate.claim.relationship)
                if (rstate and rstate.claim)
                else None
            ),
            "claimed_relationship_statement": rstate.claim.statement if (rstate and rstate.claim) else None,
            "disambiguator": getattr(contact, "disambiguator", None) if contact is not None else None,
            "has_talked_directly": bool(profile is not None and (conv_count > 0 or msg_count > 0 or profile.last_active_at)),
            "conversation_count": int(conv_count),
            "interaction_count": int(msg_count),
            "memory_count": int(getattr(pstats, "memories", 0) or 0) if pstats else 0,
            "episode_count": int(getattr(pstats, "episodes", 0) or 0) if pstats else 0,
            "last_active_at": profile.last_active_at if profile is not None else None,
            "consent_state": profile.consent_state if profile is not None else None,
            "memory_enabled": bool(profile.memory_enabled) if profile is not None else None,
            "allow_self_delete": (
                bool((profile.privacy_settings or {}).get("allow_self_delete", True))
                if profile is not None
                else None
            ),
            "is_active": bool(profile.is_active) if profile is not None else True,
            "can_separate": bool(
                profile is not None
                and not person.is_owner
                and (profile.known_person_id is not None)
            ),
            "confidence": round(
                float(
                    contact.confidence
                    if (contact is not None and contact.confidence is not None)
                    else (
                        profile.identity_confidence
                        if (profile is not None and profile.identity_confidence is not None)
                        else 1.0
                    )
                ),
                3,
            ),
            "facts": facts_out,
            "updated_at": (
                contact.updated_at
                if contact is not None
                else (profile.updated_at if profile is not None else "")
            ),
        }

    def _resolve_person_targets(
        self, identifier: str
    ) -> tuple[Optional[Person], Optional[Any]]:
        """Resolve an API identifier (person_id, known_person_id, profile_id, or person_key)."""
        clean_id = str(identifier or "").strip()
        owner_pid = self.owner_profile.profile_id
        with self.memory_manager.profile_context.bound(owner_pid, self.speaker_service.speaker):
            contacts = {
                c.person_id: c
                for c in self.memory_manager.longitudinal.list_people(status="active", limit=200)
            }
            for person in self.speaker_service.registry.people():
                c = contacts.get(person.known_person_id or "")
                matches = {
                    person.key,
                    person.known_person_id or "",
                    person.profile.profile_id if person.profile else "",
                    c.person_id if c is not None else "",
                }
                if clean_id in matches:
                    return person, c
            if clean_id in contacts:
                c = contacts[clean_id]
                pseudo = Person(
                    name=c.effective_reference,
                    aliases=tuple(c.aliases),
                    relationship=c.relationship_to_user,
                    known_person_id=c.person_id,
                )
                return pseudo, c
        return None, None

    def list_people_payload(self) -> dict[str, Any]:
        speaker_view = self.speaker_service.speaker_view()
        if not self.speaker_service.can_administer:
            return {
                "restricted": True,
                "reason": "Daftar orang hanya dapat dibuka dan dikelola oleh pemilik perangkat.",
                "speaker": speaker_view,
                "people": [],
                "relationship_options": list(_RELATIONSHIP_OPTIONS),
            }
        owner_pid = self.owner_profile.profile_id
        with self.memory_manager.profile_context.bound(owner_pid, self.speaker_service.speaker):
            contacts = {
                c.person_id: c
                for c in self.memory_manager.longitudinal.list_people(status="active", limit=200)
            }
            entries = [
                self._serialize_person_entry(
                    person,
                    contacts.get(person.known_person_id or ""),
                )
                for person in self.speaker_service.registry.people()
            ]
        return {
            "restricted": False,
            "speaker": speaker_view,
            "people": entries,
            "relationship_options": list(_RELATIONSHIP_OPTIONS),
        }

    def get_person_detail(self, identifier: str) -> Optional[dict[str, Any]]:
        if not self.speaker_service.can_administer:
            raise PermissionError("Hanya pemilik perangkat yang dapat melihat detail orang.")
        person, contact = self._resolve_person_targets(identifier)
        if person is None:
            return None
        owner_pid = self.owner_profile.profile_id
        owner_actor = self.memory_manager.profiles.get_owner()
        with self.memory_manager.profile_context.bound(owner_pid, self.speaker_service.speaker):
            entry = self._serialize_person_entry(person, contact)
            rel_history: list[dict[str, Any]] = []
            for rec in self.speaker_service.social.history(
                profile=person.profile, contact_id=contact.person_id if contact else None
            ):
                rel_history.append(
                    {
                        "record_id": rec.record_id,
                        "relationship": rec.relationship,
                        "relationship_label": RELATIONSHIP_DISPLAY_ID.get(rec.relationship, rec.relationship),
                        "status": rec.status.value,
                        "status_label": _RELATIONSHIP_VERIFICATION_LABELS_ID.get(rec.status.value, rec.status.value),
                        "source": rec.source,
                        "source_name": rec.source_name,
                        "statement": rec.statement,
                        "note": rec.note,
                        "valid_from": rec.valid_from,
                        "valid_until": rec.valid_until,
                        "verified_at": rec.verified_at,
                    }
                )
            visits_out: list[dict[str, Any]] = []
            if person.profile is not None and not person.is_owner:
                try:
                    for v in self.memory_manager.profiles.list_visits(
                        actor=owner_actor, profile_id=person.profile.profile_id
                    ):
                        visits_out.append(
                            {
                                "session_id": v.session_id,
                                "started_at": v.started_at,
                                "ended_at": v.ended_at,
                                "turn_count": v.turn_count,
                                "topics": list(v.topics),
                                "highlights": list(v.highlights),
                            }
                        )
                except Exception:
                    pass
            entry["relationship_history"] = rel_history
            entry["visits"] = visits_out
            return entry

    def create_person(self, body: dict[str, Any]) -> dict[str, Any]:
        if not self.speaker_service.can_administer:
            raise PermissionError("Hanya pemilik perangkat yang dapat menambahkan orang.")
        canonical_name = str(body.get("canonical_name") or "").strip()
        if len(canonical_name) < 2:
            raise ValueError("Nama lengkap / utama minimal 2 karakter.")
        rel = str(body.get("relationship_to_user") or "acquaintance").strip().lower()
        if rel not in VALID_RELATIONSHIPS:
            rel = "other"
        rel_status = str(body.get("relationship_status") or ("ended" if rel == "ex_partner" else "active")).strip().lower()
        preferred = str(body.get("preferred_reference") or "").strip() or None
        disambiguator = str(body.get("disambiguator") or "").strip() or None
        raw_aliases = body.get("aliases") or []
        if isinstance(raw_aliases, str):
            aliases = [a.strip() for a in raw_aliases.split(",") if a.strip()]
        else:
            aliases = [str(a).strip() for a in raw_aliases if str(a).strip()]
        raw_facts = body.get("facts")
        facts_list: Optional[list[str]] = None
        if raw_facts is not None:
            if isinstance(raw_facts, str):
                facts_list = [f.strip() for f in raw_facts.splitlines() if f.strip()]
            else:
                facts_list = [str(f).strip() for f in raw_facts if str(f).strip()]

        owner_pid = self.owner_profile.profile_id
        with self.memory_manager.profile_context.bound(owner_pid, self.speaker_service.speaker):
            rec, action = self.memory_manager.longitudinal.upsert_person(
                canonical_name=canonical_name,
                relationship_to_user=rel,
                aliases=aliases,
                preferred_reference=preferred,
                alias_source="user_manual_edit",
                relationship_status=rel_status,
                disambiguator=disambiguator,
                source_request_id=f"ui-person-{uuid.uuid4().hex[:8]}",
                confidence=1.0,
            )
            if facts_list is not None:
                self.memory_manager.longitudinal.update_person(
                    rec.person_id,
                    facts=facts_list,
                    alias_source="user_manual_edit",
                    note="user_manual_create",
                )
        detail = self.get_person_detail(rec.person_id)
        return {"action": action, "person": detail}

    def update_person_entry(self, identifier: str, body: dict[str, Any]) -> dict[str, Any]:
        if not self.speaker_service.can_administer:
            raise PermissionError("Hanya pemilik perangkat yang dapat mengubah profil orang.")
        person, contact = self._resolve_person_targets(identifier)
        if person is None:
            raise KeyError(f"Orang '{identifier}' tidak ditemukan.")

        owner_pid = self.owner_profile.profile_id
        owner_actor = self.memory_manager.profiles.get_owner()
        with self.memory_manager.profile_context.bound(owner_pid, self.speaker_service.speaker):
            if person.is_owner:
                new_name = str(body.get("preferred_reference") or body.get("canonical_name") or "").strip()
                if new_name:
                    self.memory_manager.rename_profile(owner_pid, new_name, actor=owner_actor)
                    self.owner_profile = self.memory_manager.profiles.get_owner()
                detail = self.get_person_detail(owner_pid)
                return {"ok": True, "person": detail}

            if contact is not None:
                aliases_arg: Optional[list[str]] = None
                if "aliases" in body and body["aliases"] is not None:
                    if isinstance(body["aliases"], str):
                        aliases_arg = [a.strip() for a in body["aliases"].split(",") if a.strip()]
                    else:
                        aliases_arg = [str(a).strip() for a in body["aliases"] if str(a).strip()]
                facts_arg: Optional[list[str]] = None
                if "facts" in body and body["facts"] is not None:
                    if isinstance(body["facts"], str):
                        facts_arg = [f.strip() for f in body["facts"].splitlines() if f.strip()]
                    else:
                        facts_arg = [
                            str(f.get("text") if isinstance(f, dict) else f).strip()
                            for f in body["facts"]
                            if str(f.get("text") if isinstance(f, dict) else f).strip()
                        ]
                clear_pref = bool(body.get("clear_preferred_reference", False))
                pref_val = body.get("preferred_reference")
                if "preferred_reference" in body and not str(pref_val or "").strip():
                    clear_pref = True
                    pref_val = None
                self.memory_manager.longitudinal.update_person(
                    contact.person_id,
                    canonical_name=body.get("canonical_name") if "canonical_name" in body else None,
                    aliases=aliases_arg,
                    preferred_reference=str(pref_val).strip() if pref_val is not None else None,
                    clear_preferred_reference=clear_pref,
                    relationship_to_user=body.get("relationship_to_user") if "relationship_to_user" in body else None,
                    relationship_status=body.get("relationship_status") if "relationship_status" in body else None,
                    disambiguator=body.get("disambiguator") if "disambiguator" in body else None,
                    facts=facts_arg,
                    alias_source="user_manual_edit",
                    note="user_manual_edit",
                )
            elif person.profile is not None and "relationship_to_user" in body and body["relationship_to_user"]:
                self.speaker_service.social.owner_states(
                    person.profile,
                    str(body["relationship_to_user"]).strip().lower(),
                    actor=owner_actor,
                    statement="Diubah pemilik melalui manajemen orang.",
                )

            if person.profile is not None:
                if "display_name" in body and str(body["display_name"] or "").strip():
                    self.memory_manager.rename_profile(
                        person.profile.profile_id,
                        str(body["display_name"]).strip(),
                        actor=owner_actor,
                    )
                perm_kwargs: dict[str, Any] = {}
                for k in ("memory_enabled", "allow_self_delete", "is_active"):
                    if k in body and body[k] is not None:
                        perm_kwargs[k] = bool(body[k])
                if perm_kwargs:
                    self.memory_manager.profiles.set_permissions(
                        person.profile.profile_id, actor=owner_actor, **perm_kwargs
                    )

        refreshed = self.get_person_detail(
            contact.person_id if contact is not None else (person.profile.profile_id if person.profile else identifier)
        )
        return {"ok": True, "person": refreshed}

    def add_person_alias_entry(self, identifier: str, body: dict[str, Any]) -> dict[str, Any]:
        if not self.speaker_service.can_administer:
            raise PermissionError("Hanya pemilik perangkat yang dapat mengubah alias.")
        alias = str(body.get("alias") or "").strip()
        if len(alias) < 2:
            raise ValueError("Alias minimal 2 karakter.")
        person, contact = self._resolve_person_targets(identifier)
        if person is None or contact is None:
            raise KeyError("Profil kontak untuk alias tidak ditemukan.")
        owner_pid = self.owner_profile.profile_id
        with self.memory_manager.profile_context.bound(owner_pid, self.speaker_service.speaker):
            self.memory_manager.longitudinal.add_person_alias(
                contact.person_id,
                alias,
                set_as_preferred=bool(body.get("set_as_preferred", False)),
                source="user_manual_edit",
            )
        return {"ok": True, "person": self.get_person_detail(contact.person_id)}

    def remove_person_alias_entry(self, identifier: str, alias: str) -> dict[str, Any]:
        if not self.speaker_service.can_administer:
            raise PermissionError("Hanya pemilik perangkat yang dapat menghapus alias.")
        clean_alias = str(alias or "").strip()
        if not clean_alias:
            raise ValueError("Alias yang akan dihapus harus diisi.")
        person, contact = self._resolve_person_targets(identifier)
        if person is None or contact is None:
            raise KeyError("Profil kontak untuk alias tidak ditemukan.")
        owner_pid = self.owner_profile.profile_id
        with self.memory_manager.profile_context.bound(owner_pid, self.speaker_service.speaker):
            self.memory_manager.longitudinal.remove_person_alias(contact.person_id, clean_alias)
        return {"ok": True, "person": self.get_person_detail(contact.person_id)}

    def confirm_or_correct_person(self, identifier: str, body: dict[str, Any]) -> dict[str, Any]:
        if not self.speaker_service.can_administer:
            raise PermissionError("Hanya pemilik perangkat yang dapat mengonfirmasi identitas atau hubungan.")
        person, contact = self._resolve_person_targets(identifier)
        if person is None:
            raise KeyError(f"Orang '{identifier}' tidak ditemukan.")
        if person.is_owner:
            raise ValueError("Status pemilik perangkat tidak perlu dikonfirmasi di sini.")

        action = str(body.get("action") or "confirm").strip().lower()
        owner_pid = self.owner_profile.profile_id
        owner_actor = self.memory_manager.profiles.get_owner()
        with self.memory_manager.profile_context.bound(owner_pid, self.speaker_service.speaker):
            if action == "separate":
                if person.profile is None:
                    raise ValueError("Entri ini tidak terhubung ke profil pengunjung.")
                self.speaker_service.social.owner_separates(person.profile, actor=owner_actor)
                return {"ok": True, "action": "separated", "person": self.get_person_detail(person.profile.profile_id)}

            rel = body.get("relationship_to_user")
            rel_clean = str(rel).strip().lower() if rel is not None and str(rel).strip() else None
            if rel_clean and rel_clean not in VALID_RELATIONSHIPS:
                rel_clean = "other"
            denied = str(body.get("denied") or "").strip().lower() or None
            ended = bool(body.get("ended", False))
            statement = str(body.get("statement") or "").strip()

            if person.profile is not None:
                self.speaker_service.social.owner_states(
                    person.profile,
                    rel_clean,
                    actor=owner_actor,
                    denied=denied,
                    ended=ended,
                    statement=statement or "Dikonfirmasi pemilik melalui UI.",
                )
                return {"ok": True, "action": action, "person": self.get_person_detail(person.profile.profile_id)}

            if contact is not None:
                target_rel = rel_clean or contact.relationship_to_user
                target_status = "ended" if ended else "active"
                self.memory_manager.longitudinal.update_person(
                    contact.person_id,
                    relationship_to_user=target_rel,
                    relationship_status=target_status,
                    note="owner_ui_confirm" if action == "confirm" else "owner_ui_correct",
                )
                return {"ok": True, "action": action, "person": self.get_person_detail(contact.person_id)}

        raise ValueError("Tidak ada data orang yang dapat dikonfirmasi.")

    def delete_person_entry(self, identifier: str, *, mode: str = "delete") -> dict[str, Any]:
        if not self.speaker_service.can_administer:
            raise PermissionError("Hanya pemilik perangkat yang dapat menghapus orang.")
        person, contact = self._resolve_person_targets(identifier)
        if person is None:
            raise KeyError(f"Orang '{identifier}' tidak ditemukan.")
        if person.is_owner:
            raise ValueError("Profil pemilik perangkat tidak dapat dihapus.")

        owner_pid = self.owner_profile.profile_id
        owner_actor = self.memory_manager.profiles.get_owner()
        deleted_contact = False
        deleted_profile = False
        erased_data = False
        with self.memory_manager.profile_context.bound(owner_pid, self.speaker_service.speaker):
            if mode == "erase_data":
                if person.profile is None:
                    raise ValueError("Orang ini belum memiliki ruang memori pembicara untuk dikosongkan.")
                self.memory_manager.profiles.delete_profile_data(person.profile.profile_id, actor=owner_actor)
                erased_data = True
            else:
                if contact is not None:
                    deleted_contact = bool(self.memory_manager.longitudinal.delete_person(contact.person_id))
                if person.profile is not None:
                    self.memory_manager.profiles.delete_secondary(person.profile.profile_id, actor=owner_actor)
                    deleted_profile = True
                    if self.speaker_service.speaker.profile_id == person.profile.profile_id:
                        self.speaker_service.confirm_owner()
        return {
            "deleted": bool(deleted_contact or deleted_profile),
            "erased_data": erased_data,
            "deleted_contact": deleted_contact,
            "deleted_profile": deleted_profile,
        }

    def record_memory_pipeline_trace(self, trace: dict[str, Any]) -> None:
        """Store a strictly privacy-safe memory read/write trace in ring buffer + local JSONL."""
        with self._memory_traces_lock:
            self.memory_turn_traces.append(trace)
            try:
                self.memory_trace_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.memory_trace_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(trace, ensure_ascii=False, default=str) + "\n")
            except Exception as exc:
                logger.debug("Memory trace log write skipped safely: %s", exc)

    def list_memory_pipeline_traces(self, limit: int = 30) -> list[dict[str, Any]]:
        """Return recent privacy-safe per-turn memory retrieval/write traces (owner-only)."""
        n = max(1, min(100, int(limit)))
        with self._memory_traces_lock:
            return list(self.memory_turn_traces)[-n:]

    def verify_persisted_memory_ids(
        self,
        *,
        profile_id: str,
        memory_ids: Sequence[str] = (),
        person_ids: Sequence[str] = (),
        episode_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Immediately verify post-commit SQLite visibility for persisted memory records."""
        checked = 0
        found = 0
        missing_ids: list[str] = []
        with self.memory_manager.profile_context.bound(profile_id, self.speaker_service.speaker):
            for mid in memory_ids:
                if not mid:
                    continue
                checked += 1
                item = self.memory_manager.get_memory(mid)
                if item is not None and item.status == "active":
                    found += 1
                else:
                    missing_ids.append(mid)
            for pid in person_ids:
                if not pid:
                    continue
                checked += 1
                p = self.memory_manager.longitudinal.get_person(pid)
                if p is not None and p.status == "active":
                    found += 1
                else:
                    missing_ids.append(pid)
            for eid in episode_ids:
                if not eid:
                    continue
                checked += 1
                eps = self.memory_manager.longitudinal.list_episodes(status="non_deleted", limit=50)
                if any(e.episode_id == eid for e in eps):
                    found += 1
                else:
                    missing_ids.append(eid)
        return {
            "checked": checked,
            "found": found,
            "verified": checked > 0 and found == checked,
            "missing_ids": missing_ids,
        }

    def shutdown(self) -> None:
        with self._op_lock:
            self._shutdown_requested.set()
            try:
                self.consolidate_current_session(reason="app_shutdown")
            except Exception as exc:
                logger.warning("End-of-session consolidation warning: %s", exc)
            try:
                self.voice_input_service.release()
            except Exception:
                pass
            try:
                self.wake_word_service.release()
            except Exception:
                pass
            try:
                self.speaker_service.shutdown()
            except Exception:
                pass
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
                elif path == "/v1/speaker/current":
                    self._send_json(runtime.speaker_service.speaker_view())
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
                elif path == "/v1/diagnostics/memory_traces":
                    speaker_view = runtime.speaker_service.speaker_view()
                    if not runtime.speaker_service.can_administer:
                        self._send_json(
                            {
                                "restricted": True,
                                "reason": "Diagnostik trace memori hanya tersedia untuk pemilik perangkat.",
                                "speaker": speaker_view,
                                "traces": [],
                            },
                            status=403,
                        )
                    else:
                        try:
                            lim = int(qs.get("limit", ["30"])[0])
                        except (TypeError, ValueError):
                            lim = 30
                        self._send_json(
                            {
                                "restricted": False,
                                "speaker": speaker_view,
                                "traces": runtime.list_memory_pipeline_traces(limit=lim),
                                "trace_log_path": str(runtime.memory_trace_log_path),
                            }
                        )
                elif path == "/v1/memory/items":
                    speaker_view = runtime.speaker_service.speaker_view()
                    if not runtime.speaker_service.can_open_personal_data:
                        self._send_json(
                            {
                                "restricted": True,
                                "reason": "Memori pribadi tidak dapat dibuka saat pembicara belum dikenali atau belum setuju diingat.",
                                "speaker": speaker_view,
                                "items": [],
                            }
                        )
                    else:
                        cat = qs.get("category", [None])[0]
                        q = qs.get("q", [None])[0]
                        pid, sp = runtime._active_speaker_context()
                        with runtime.memory_manager.profile_context.bound(pid, sp):
                            items = runtime.memory_manager.list_memories(category=cat, search_query=q, limit=250)
                        self._send_json(
                            {
                                "restricted": False,
                                "speaker": speaker_view,
                                "items": [runtime.serialize_memory_item(m) for m in items],
                            }
                        )
                elif path == "/v1/memory/episodes":
                    speaker_view = runtime.speaker_service.speaker_view()
                    if not runtime.speaker_service.can_open_personal_data:
                        self._send_json(
                            {
                                "restricted": True,
                                "reason": "Cerita & episode tidak tersedia untuk pembicara saat ini.",
                                "speaker": speaker_view,
                                "episodes": [],
                            }
                        )
                    else:
                        pid, sp = runtime._active_speaker_context()
                        with runtime.memory_manager.profile_context.bound(pid, sp):
                            eps = runtime.memory_manager.longitudinal.list_episodes(status="non_deleted", limit=100)
                        self._send_json(
                            {
                                "restricted": False,
                                "speaker": speaker_view,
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
                                        "unresolved_context": getattr(e, "unresolved_context", None),
                                        "importance": getattr(e, "importance", "normal"),
                                        "created_at": e.created_at,
                                        "updated_at": e.updated_at,
                                    }
                                    for e in eps
                                ],
                            }
                        )
                elif path == "/v1/memory/rules":
                    speaker_view = runtime.speaker_service.speaker_view()
                    if not runtime.speaker_service.can_open_personal_data:
                        self._send_json(
                            {
                                "restricted": True,
                                "reason": "Aturan interaksi tidak tersedia untuk pembicara saat ini.",
                                "speaker": speaker_view,
                                "rules": [],
                            }
                        )
                    else:
                        pid, sp = runtime._active_speaker_context()
                        with runtime.memory_manager.profile_context.bound(pid, sp):
                            rules = runtime.memory_manager.interaction_rules.list_rules(enabled_only=False)
                        self._send_json(
                            {
                                "restricted": False,
                                "speaker": speaker_view,
                                "rules": [
                                    {
                                        "rule_id": r.rule_id,
                                        "rule_type": r.rule_type,
                                        "trigger_text": r.trigger_text,
                                        "response_text": r.response_text,
                                        "enabled": r.enabled,
                                        "trigger_count": r.trigger_count,
                                        "last_triggered_at": r.last_triggered_at,
                                        "source_provenance": getattr(r, "source_provenance", ""),
                                        "created_at": r.created_at,
                                    }
                                    for r in rules
                                ],
                            }
                        )
                elif path == "/v1/people":
                    self._send_json(runtime.list_people_payload())
                elif path.startswith("/v1/people/"):
                    parts = path.split("/")
                    if len(parts) == 4:
                        pid_arg = urllib.parse.unquote(parts[3])
                        detail = runtime.get_person_detail(pid_arg)
                        if detail is None:
                            self._send_json({"error": "not_found", "message": "Orang tidak ditemukan."}, status=404)
                        else:
                            self._send_json({"person": detail})
                    else:
                        self._send_json({"error": "not_found", "path": path}, status=404)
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
                elif path == "/v1/voice/wake-word/status":
                    self._send_json(runtime.wake_word_service.get_status().to_dict())
                elif path == "/v1/voice/input/status":
                    self._send_json(runtime.voice_input_service.get_status())
                elif path == "/v1/voice/wake-word/devices":
                    self._send_json(
                        {"devices": [d.to_dict() for d in runtime.wake_word_service.list_devices()]}
                    )
                elif path == "/v1/voice/wake-word/events":
                    if qs.get("stream", ["0"])[0] in ("1", "true", "yes"):
                        self._handle_wake_word_events_stream()
                    else:
                        try:
                            lim = int(qs.get("limit", ["20"])[0])
                        except (TypeError, ValueError):
                            lim = 20
                        self._send_json({"events": runtime.wake_word_service.recent_events(limit=lim)})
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
            except PermissionError as exc:
                self._send_json({"error": "forbidden", "message": str(exc)}, status=403)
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
                elif path == "/v1/speaker/confirm_owner":
                    view = runtime.speaker_service.confirm_owner()
                    self._send_json({"ok": True, "speaker": view})
                elif path == "/v1/conversations":
                    conv = runtime.conversations.create_conversation(str(body.get("title") or "Percakapan Baru"))
                    self._send_json(conv, status=201)
                elif path == "/v1/chat/stream":
                    self._handle_chat_stream(body)
                elif path == "/v1/diagnostics/memory_traces":
                    speaker_view = runtime.speaker_service.speaker_view()
                    if not runtime.speaker_service.can_administer:
                        self._send_json(
                            {
                                "restricted": True,
                                "reason": "Diagnostik trace memori hanya tersedia untuk pemilik perangkat.",
                                "speaker": speaker_view,
                                "traces": [],
                            },
                            status=403,
                        )
                    else:
                        try:
                            lim = int(qs.get("limit", ["30"])[0])
                        except (TypeError, ValueError):
                            lim = 30
                        self._send_json(
                            {
                                "restricted": False,
                                "speaker": speaker_view,
                                "traces": runtime.list_memory_pipeline_traces(limit=lim),
                                "trace_log_path": str(runtime.memory_trace_log_path),
                            }
                        )
                elif path == "/v1/memory/items":
                    if not runtime.speaker_service.can_open_personal_data:
                        self._send_json(
                            {"error": "forbidden", "message": "Memori pribadi tidak dapat ditambah untuk pembicara saat ini."},
                            status=403,
                        )
                        return
                    mem_key = str(body.get("memory_key") or "").strip()
                    mem_val = str(body.get("memory_value") or "").strip()
                    if not mem_key or not mem_val:
                        self._send_json(
                            {"error": "invalid_input", "message": "Kunci dan isi memori wajib diisi."},
                            status=400,
                        )
                        return
                    pid, sp = runtime._active_speaker_context()
                    with runtime.memory_manager.profile_context.bound(pid, sp):
                        outcome = runtime.memory_manager.save_candidate(
                            MemoryCandidate(
                                category=str(body.get("category") or "profile").strip(),
                                memory_key=mem_key,
                                memory_value=mem_val,
                                detail=str(body.get("detail") or "").strip() or None,
                                confidence=1.0,
                                importance=float(body.get("importance") if body.get("importance") is not None else 0.7),
                                extraction_method="user_manual",
                                source_request_id=f"ui-{uuid.uuid4().hex[:8]}",
                            ),
                            allow_user_manual_edit=True,
                        )
                    item_dict = runtime.serialize_memory_item(outcome.memory) if outcome.memory is not None else None
                    self._send_json(
                        {
                            "action": outcome.action,
                            "reason": outcome.reason_detail,
                            "memory_id": outcome.memory.memory_id if outcome.memory is not None else None,
                            "item": item_dict,
                        },
                        status=200,
                    )
                elif path == "/v1/memory/rules":
                    if not runtime.speaker_service.can_open_personal_data:
                        self._send_json(
                            {"error": "forbidden", "message": "Aturan interaksi tidak dapat ditambah untuk pembicara saat ini."},
                            status=403,
                        )
                        return
                    trig = str(body.get("trigger_text") or "").strip()
                    resp = str(body.get("response_text") or "").strip()
                    if not trig or not resp:
                        self._send_json(
                            {"error": "invalid_input", "message": "Pemicu dan respons aturan wajib diisi."},
                            status=400,
                        )
                        return
                    pid, sp = runtime._active_speaker_context()
                    with runtime.memory_manager.profile_context.bound(pid, sp):
                        rule = runtime.memory_manager.interaction_rules.save_rule(
                            trigger_text=trig,
                            response_text=resp,
                            enabled=bool(body.get("enabled", True)),
                            source_provenance="user_manual_ui",
                            source_request_id=f"ui-rule-{uuid.uuid4().hex[:8]}",
                        )
                    self._send_json(
                        {
                            "ok": True,
                            "rule": {
                                "rule_id": rule.rule_id,
                                "rule_type": rule.rule_type,
                                "trigger_text": rule.trigger_text,
                                "response_text": rule.response_text,
                                "enabled": rule.enabled,
                                "trigger_count": rule.trigger_count,
                                "last_triggered_at": rule.last_triggered_at,
                                "created_at": rule.created_at,
                            },
                        },
                        status=201,
                    )
                elif path == "/v1/people":
                    res = runtime.create_person(body)
                    self._send_json(res, status=201)
                elif path.startswith("/v1/people/"):
                    parts = path.split("/")
                    if len(parts) == 5 and parts[4] == "aliases":
                        pid_arg = urllib.parse.unquote(parts[3])
                        self._send_json(runtime.add_person_alias_entry(pid_arg, body))
                    elif len(parts) == 5 and parts[4] == "confirm":
                        pid_arg = urllib.parse.unquote(parts[3])
                        self._send_json(runtime.confirm_or_correct_person(pid_arg, body))
                    else:
                        self._send_json({"error": "not_found", "path": path}, status=404)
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
                elif path == "/v1/voice/input/start":
                    try:
                        st = runtime.voice_input_service.start_recording(
                            mode=str(body.get("mode") or "auto_vad"),
                            silence_timeout_s=float(body.get("silence_timeout_s", 2.2)),
                            no_speech_timeout_s=float(body.get("no_speech_timeout_s", 300.0)),
                            max_duration_s=float(body.get("max_duration_s", 180.0)),
                            language_hint=str(body.get("language_hint") or "id"),
                            device_index=(
                                int(body["device_index"])
                                if body.get("device_index") is not None
                                else None
                            ),
                            device_name=(
                                str(body["device_name"])
                                if body.get("device_name") is not None
                                else None
                            ),
                        )
                        self._send_json({"ok": True, "voice_input": st})
                    except (AudioCaptureError, Exception) as exc:
                        self._send_json(
                            {
                                "ok": False,
                                "error": "voice_input_start_failed",
                                "message": str(exc),
                                "voice_input": runtime.voice_input_service.get_status(),
                            },
                            status=503,
                        )
                elif path == "/v1/voice/input/stop":
                    st = runtime.voice_input_service.stop_recording(
                        wait=bool(body.get("wait", False)),
                        wait_timeout_s=float(body.get("wait_timeout_s", 60.0)),
                    )
                    self._send_json({"ok": True, "voice_input": st})
                elif path == "/v1/voice/input/cancel":
                    st = runtime.voice_input_service.cancel_recording()
                    self._send_json({"ok": True, "voice_input": st})
                elif path == "/v1/voice/wake-word/enable":
                    try:
                        runtime.wake_word_service.start()
                        self._send_json(
                            {"ok": True, "wake_word": runtime.wake_word_service.get_status().to_dict()}
                        )
                    except (AudioCaptureError, WakeWordModelError, Exception) as exc:
                        self._send_json(
                            {
                                "ok": False,
                                "error": "wake_word_start_failed",
                                "message": str(exc),
                                "wake_word": runtime.wake_word_service.get_status().to_dict(),
                            },
                            status=503,
                        )
                elif path == "/v1/voice/wake-word/disable":
                    runtime.wake_word_service.stop()
                    self._send_json(
                        {"ok": True, "wake_word": runtime.wake_word_service.get_status().to_dict()}
                    )
                elif path == "/v1/voice/wake-word/mute":
                    muted_val = bool(body.get("muted", True))
                    if muted_val:
                        runtime.wake_word_service.mute()
                        self._send_json(
                            {"ok": True, "wake_word": runtime.wake_word_service.get_status().to_dict()}
                        )
                    else:
                        try:
                            runtime.wake_word_service.unmute()
                            self._send_json(
                                {"ok": True, "wake_word": runtime.wake_word_service.get_status().to_dict()}
                            )
                        except (AudioCaptureError, WakeWordModelError, Exception) as exc:
                            self._send_json(
                                {
                                    "ok": False,
                                    "error": "wake_word_unmute_failed",
                                    "message": str(exc),
                                    "wake_word": runtime.wake_word_service.get_status().to_dict(),
                                },
                                status=503,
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
            except PermissionError as exc:
                self._send_json({"error": "forbidden", "message": str(exc)}, status=403)
            except KeyError as exc:
                self._send_json({"error": "not_found", "message": str(exc).strip("'")}, status=404)
            except (ValueError, ProfileError, MemoryPolicyRejectedError) as exc:
                self._send_json({"error": "bad_request", "message": str(exc)}, status=400)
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
                elif path.startswith("/v1/memory/items/"):
                    if not runtime.speaker_service.can_open_personal_data:
                        self._send_json(
                            {"error": "forbidden", "message": "Memori pribadi tidak dapat diubah untuk pembicara saat ini."},
                            status=403,
                        )
                        return
                    mid = urllib.parse.unquote(path.split("/", 4)[4])
                    pid, sp = runtime._active_speaker_context()
                    with runtime.memory_manager.profile_context.bound(pid, sp):
                        updated = runtime.memory_manager.update_memory(
                            mid,
                            memory_value=body.get("memory_value") if "memory_value" in body else None,
                            category=body.get("category") if "category" in body else None,
                            importance=body.get("importance") if "importance" in body else None,
                            detail=body.get("detail") if "detail" in body else None,
                            reason=str(body.get("reason") or "Diubah melalui UI CASSANDRA."),
                        )
                    self._send_json({"ok": True, "item": runtime.serialize_memory_item(updated)})
                elif path.startswith("/v1/memory/episodes/"):
                    if not runtime.speaker_service.can_open_personal_data:
                        self._send_json(
                            {"error": "forbidden", "message": "Episode tidak dapat diubah untuk pembicara saat ini."},
                            status=403,
                        )
                        return
                    eid = urllib.parse.unquote(path.split("/", 4)[4])
                    pid, sp = runtime._active_speaker_context()
                    with runtime.memory_manager.profile_context.bound(pid, sp):
                        ep = runtime.memory_manager.longitudinal.update_episode(
                            eid,
                            topic=body.get("topic") if "topic" in body else None,
                            summary=body.get("summary") if "summary" in body else None,
                            unresolved_context=body.get("unresolved_context") if "unresolved_context" in body else None,
                            importance=body.get("importance") if "importance" in body else None,
                            status=body.get("status") if "status" in body else None,
                        )
                    self._send_json(
                        {
                            "ok": True,
                            "episode": {
                                "episode_id": ep.episode_id,
                                "topic": ep.topic,
                                "summary": ep.summary,
                                "status": ep.status,
                                "unresolved_context": getattr(ep, "unresolved_context", None),
                                "importance": getattr(ep, "importance", "normal"),
                                "updated_at": ep.updated_at,
                            },
                        }
                    )
                elif path.startswith("/v1/memory/rules/"):
                    if not runtime.speaker_service.can_open_personal_data:
                        self._send_json(
                            {"error": "forbidden", "message": "Aturan tidak dapat diubah untuk pembicara saat ini."},
                            status=403,
                        )
                        return
                    rid = urllib.parse.unquote(path.split("/", 4)[4])
                    enabled = bool(body.get("enabled", True))
                    pid, sp = runtime._active_speaker_context()
                    with runtime.memory_manager.profile_context.bound(pid, sp):
                        ok = runtime.memory_manager.interaction_rules.set_rule_enabled(rid, enabled)
                    self._send_json({"ok": bool(ok), "rule_id": rid, "enabled": enabled})
                elif path == "/v1/voice/wake-word/config":
                    try:
                        status_obj = runtime.wake_word_service.update_config(
                            enabled=bool(body["enabled"]) if "enabled" in body else None,
                            muted=bool(body["muted"]) if "muted" in body else None,
                            threshold=float(body["threshold"]) if "threshold" in body else None,
                            vad_threshold=float(body["vad_threshold"]) if "vad_threshold" in body else None,
                            cooldown_seconds=float(body["cooldown_seconds"]) if "cooldown_seconds" in body else None,
                            device_index=(
                                int(body["device_index"])
                                if "device_index" in body and body["device_index"] is not None
                                else None
                            ),
                            device_name=(
                                str(body["device_name"])
                                if "device_name" in body and body["device_name"] is not None
                                else None
                            ),
                            use_default_device=bool(
                                ("device_index" in body and body["device_index"] is None)
                                or body.get("use_default_device", False)
                            ),
                            model_id=str(body["model_id"]) if "model_id" in body and body["model_id"] else None,
                            patience_frames=int(body["patience_frames"]) if "patience_frames" in body else None,
                        )
                        self._send_json({"ok": True, "wake_word": status_obj.to_dict()})
                    except (AudioCaptureError, WakeWordModelError, Exception) as exc:
                        self._send_json(
                            {
                                "ok": False,
                                "error": "wake_word_config_failed",
                                "message": str(exc),
                                "wake_word": runtime.wake_word_service.get_status().to_dict(),
                            },
                            status=503,
                        )
                elif path.startswith("/v1/people/"):
                    parts = path.split("/")
                    if len(parts) == 4:
                        pid_arg = urllib.parse.unquote(parts[3])
                        self._send_json(runtime.update_person_entry(pid_arg, body))
                    else:
                        self._send_json({"error": "not_found"}, status=404)
                else:
                    self._send_json({"error": "not_found"}, status=404)
            except PermissionError as exc:
                self._send_json({"error": "forbidden", "message": str(exc)}, status=403)
            except (KeyError, MemoryStoreError) as exc:
                self._send_json({"error": "not_found", "message": str(exc).strip("'")}, status=404)
            except (ValueError, ProfileError, MemoryPolicyRejectedError) as exc:
                self._send_json({"error": "bad_request", "message": str(exc)}, status=400)
            except Exception as exc:
                logger.exception("PATCH %s failed", path)
                self._send_json({"error": "internal_error", "message": str(exc)}, status=500)

        def do_DELETE(self) -> None:
            if not self._check_auth():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = urllib.parse.parse_qs(parsed.query)
            body = self._read_json_body()
            try:
                if path.startswith("/v1/conversations/"):
                    cid = urllib.parse.unquote(path.split("/", 3)[3])
                    self._send_json({"deleted": runtime.conversations.delete_conversation(cid)})
                elif path.startswith("/v1/memory/items/"):
                    if not runtime.speaker_service.can_open_personal_data:
                        self._send_json(
                            {"error": "forbidden", "message": "Memori pribadi tidak dapat dihapus untuk pembicara saat ini."},
                            status=403,
                        )
                        return
                    mid = urllib.parse.unquote(path.split("/", 4)[4])
                    pid, sp = runtime._active_speaker_context()
                    with runtime.memory_manager.profile_context.bound(pid, sp):
                        ok = runtime.memory_manager.delete_memory(mid)
                    self._send_json({"deleted": bool(ok), "memory_id": mid})
                elif path.startswith("/v1/memory/episodes/"):
                    if not runtime.speaker_service.can_open_personal_data:
                        self._send_json(
                            {"error": "forbidden", "message": "Episode tidak dapat dihapus untuk pembicara saat ini."},
                            status=403,
                        )
                        return
                    eid = urllib.parse.unquote(path.split("/", 4)[4])
                    pid, sp = runtime._active_speaker_context()
                    with runtime.memory_manager.profile_context.bound(pid, sp):
                        ok = runtime.memory_manager.longitudinal.delete_episode(eid)
                    self._send_json({"deleted": bool(ok), "episode_id": eid})
                elif path.startswith("/v1/memory/rules/"):
                    if not runtime.speaker_service.can_open_personal_data:
                        self._send_json(
                            {"error": "forbidden", "message": "Aturan tidak dapat dihapus untuk pembicara saat ini."},
                            status=403,
                        )
                        return
                    rid = urllib.parse.unquote(path.split("/", 4)[4])
                    pid, sp = runtime._active_speaker_context()
                    with runtime.memory_manager.profile_context.bound(pid, sp):
                        ok = runtime.memory_manager.interaction_rules.delete_rule(rid)
                    self._send_json({"deleted": bool(ok), "rule_id": rid})
                elif path.startswith("/v1/people/"):
                    parts = path.split("/")
                    if len(parts) == 5 and parts[4] == "aliases":
                        pid_arg = urllib.parse.unquote(parts[3])
                        alias_val = str(qs.get("alias", [""])[0] or body.get("alias") or "").strip()
                        self._send_json(runtime.remove_person_alias_entry(pid_arg, alias_val))
                    elif len(parts) == 4:
                        pid_arg = urllib.parse.unquote(parts[3])
                        mode_val = str(qs.get("mode", [""])[0] or body.get("mode") or "delete").strip().lower()
                        self._send_json(runtime.delete_person_entry(pid_arg, mode=mode_val))
                    else:
                        self._send_json({"error": "not_found"}, status=404)
                elif path.startswith("/v1/knowledge/documents/"):
                    did = urllib.parse.unquote(path.split("/", 4)[4])
                    ok = runtime.ingestor.delete_document(doc_id=did, profile_id=runtime.owner_profile.profile_id)
                    self._send_json({"deleted": bool(ok)})
                else:
                    self._send_json({"error": "not_found"}, status=404)
            except PermissionError as exc:
                self._send_json({"error": "forbidden", "message": str(exc)}, status=403)
            except (KeyError, MemoryStoreError) as exc:
                self._send_json({"error": "not_found", "message": str(exc).strip("'")}, status=404)
            except (ValueError, ProfileError, MemoryPolicyRejectedError) as exc:
                self._send_json({"error": "bad_request", "message": str(exc)}, status=400)
            except Exception as exc:
                logger.exception("DELETE %s failed", path)
                self._send_json({"error": "internal_error", "message": str(exc)}, status=500)

        def _handle_wake_word_events_stream(self) -> None:
            """Stream metadata-only WakeWordEvents over authenticated loopback SSE."""
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            sub_q = runtime.wake_word_service.subscribe()
            try:
                self._send_sse_event("status", runtime.wake_word_service.get_status().to_dict())
                while not runtime._shutdown_requested.is_set():
                    try:
                        ev = sub_q.get(timeout=5.0)
                        self._send_sse_event(ev.event_type, ev.to_dict())
                    except Exception:
                        try:
                            self.wfile.write(b": heartbeat\n\n")
                            self.wfile.flush()
                        except Exception:
                            break
            except Exception:
                pass
            finally:
                runtime.wake_word_service.unsubscribe(sub_q)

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

            # P0: Resolve speaker identity & social state BEFORE any retrieval, generation, or storage
            if user_msg:
                pre = runtime.speaker_service.before_send(user_msg)
            else:
                if runtime.speaker_service.session is None:
                    runtime.speaker_service.start()
                assert runtime.speaker_service.session is not None
                cur_sp = runtime.speaker_service.speaker
                pre = PreSendDecision(
                    text="Jelaskan gambar yang dilampirkan.",
                    session=runtime.speaker_service.session,
                    speaker=cur_sp,
                    speaker_key=cur_sp.profile_id,
                    local_reply=None,
                )

            speaker_view_now = runtime.speaker_service.speaker_view()
            user_meta = {
                "speaker_profile_id": pre.speaker.profile_id,
                "speaker_name": speaker_view_now.get("name"),
                "speaker_role": pre.speaker.role.value,
                "identity_state": pre.speaker.state.value,
                "evidence": pre.speaker.evidence.value,
                "is_visitor_message": not pre.speaker.is_owner,
            }

            if use_single_session:
                sess = runtime.get_current_session()
                conv_id = sess["session_id"]
                runtime.append_session_message(
                    role="user",
                    content=user_msg or "[Lampiran Gambar]",
                    image_paths=image_paths,
                    meta=user_meta,
                )
            else:
                runtime.conversations.append_message(
                    conv_id,
                    role="user",
                    content=user_msg or "[Lampiran Gambar]",
                    image_paths=image_paths,
                    meta=user_meta,
                )

            # Strict per-speaker prompt history isolation: NEVER mix Aris's turns into Cici's prompt or vice-versa
            isolated_history = runtime.speaker_service.get_isolated_history(pre.speaker, limit=16)

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            self._send_sse_event("speaker", speaker_view_now)

            # Deterministic local reply from SpeakerSessionService (identity clarification, consent,
            # privacy opt-out, visit recall, disputed-turn retraction) — zero extra LLM call!
            if pre.local_reply is not None:
                local_text = pre.local_reply
                words = local_text.split(" ")
                for idx, w in enumerate(words):
                    tok = w if idx == len(words) - 1 else (w + " ")
                    self._send_sse_event("token", {"delta": tok})

                final_speaker_view = runtime.speaker_service.speaker_view()
                local_meta = {
                    "is_local_identity_reply": True,
                    "model_id": runtime.engine.active_model_id,
                    "speaker_profile_id": pre.speaker.profile_id,
                    "speaker_name": final_speaker_view.get("name"),
                    "speaker_role": pre.speaker.role.value,
                    "identity_state": pre.speaker.state.value,
                    "evidence": pre.speaker.evidence.value,
                    "retracted_turn_request_id": pre.retracted_turn_request_id,
                }
                if use_single_session:
                    saved_msg = runtime.append_session_message(
                        role="assistant", content=local_text, meta=local_meta
                    )
                else:
                    saved_msg = runtime.conversations.append_message(
                        conv_id, role="assistant", content=local_text, meta=local_meta
                    )
                self._send_sse_event("speaker", final_speaker_view)
                self._send_sse_event(
                    "done",
                    {
                        "session_id": conv_id,
                        "conversation_id": conv_id,
                        "message": saved_msg,
                        "speaker": final_speaker_view,
                        "memories_saved_total": runtime.session_saved_memories_count,
                        "runtime": runtime.runtime_status(),
                    },
                )
                return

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

                effective_text = pre.text or "Jelaskan gambar yang dilampirkan."
                memory_saved_count = 0
                memory_saved_categories: list[str] = []
                memory_operation_status = "NO_CANDIDATE"
                persisted_memory_ids: list[str] = []
                persisted_person_ids: list[str] = []
                persisted_episode_ids: list[str] = []
                persisted_keys: list[str] = []
                memory_write_trace: dict[str, Any] = {
                    "operation_status": "NO_CANDIDATE",
                    "stages": [],
                    "candidates_found": 0,
                    "facts_created": 0,
                    "facts_updated": 0,
                    "created_count": 0,
                    "updated_count": 0,
                    "people_saved": 0,
                    "episodes_saved": 0,
                    "threads_updated": 0,
                    "sensitive_saved": 0,
                    "duplicate_count": 0,
                    "rejected_policy_count": 0,
                    "rejected_low_confidence_count": 0,
                    "failed_count": 0,
                    "persisted_categories": [],
                    "persisted_memory_ids": [],
                    "persisted_person_ids": [],
                    "persisted_keys": [],
                    "verified_fact_ids": [],
                    "verified_in_db": False,
                    "explicit_save_requested": False,
                    "explicit_consent_recorded": False,
                    "clarification_needed": False,
                    "policy_classification": "no_candidate",
                    "error_type": None,
                }
                batch: Any = None
                recent_user = [m["content"] for m in isolated_history if m["role"] == "user"][-6:]
                prev_assistant_msg: Optional[str] = None
                for hist_item in reversed(isolated_history):
                    if hist_item.get("role") == "assistant" and (hist_item.get("content") or "").strip():
                        prev_assistant_msg = str(hist_item["content"]).strip()
                        break

                # P0: Bind thread-local speaker/profile context across retrieval, inference & extraction
                with runtime.memory_manager.profile_context.bound(
                    pre.session.profile_id, pre.session.speaker
                ):
                    result = runtime.engine.generate_reply(
                        user_message=effective_text,
                        history=isolated_history,
                        status_callback=_status_cb,
                        may_ask=pre.may_ask,
                        keep_message=pre.keep_message,
                        image_paths=tuple(image_paths),
                    )

                    # Stream tokens progressively to the Tauri UI for crisp responsive rendering
                    self._send_sse_event("status", {"message": "Menjawab"})
                    text = result.response_text or ""
                    words = text.split(" ")
                    for idx, w in enumerate(words):
                        tok = w if idx == len(words) - 1 else (w + " ")
                        self._send_sse_event("token", {"delta": tok})

                    # Post-turn memory extraction ONLY when speaker has an active memory space AND turn is kept
                    # (never stores memories for guest/unremembered visitors or "jangan bilang Aris" turns)
                    can_store_turn = bool(
                        pre.keep_message
                        and not pre.session.is_guest
                        and (pre.speaker.is_owner or pre.speaker.is_remembered)
                    )
                    batch = getattr(result, "precommitted_memory_batch", None) if can_store_turn else None
                    if can_store_turn and batch is None:
                        try:
                            if result.resolution_source not in ("safety_layer", "interaction_rule"):
                                batch = runtime.memory_extractor.process_turn(
                                    user_message=effective_text,
                                    assistant_response=text,
                                    previous_assistant_message=prev_assistant_msg,
                                    source_request_id=result.request_id,
                                    recent_user_messages=recent_user,
                                )
                            else:
                                runtime.memory_extractor.learn_people(
                                    user_message=effective_text,
                                    recent_user_messages=recent_user,
                                )
                        except Exception as ex:
                            logger.warning("Post-turn memory extraction failed (%s): %s", type(ex).__name__, ex)
                            memory_operation_status = "FAILED"
                            memory_write_trace["operation_status"] = "FAILED"
                            memory_write_trace["error_type"] = type(ex).__name__
                    elif not can_store_turn:
                        # P0.1: Strictly read-only candidate check (ZERO DB writes!).
                        # Only emit REJECTED_BY_POLICY when an actual memory/person candidate or
                        # explicit save request was blocked by guest/privacy policy — never on
                        # ordinary greetings or questions with candidates_found == 0.
                        ro_cands_count = 0
                        ro_explicit_save = False
                        try:
                            from continual_learning.memory.memory_extractor import (
                                detect_explicit_story_save_intent,
                            )

                            ro_explicit_save = bool(detect_explicit_story_save_intent(effective_text))
                            ro_cands = runtime.memory_extractor.extract_candidates(
                                effective_text,
                                source_request_id=result.request_id,
                                recent_user_messages=recent_user,
                            )
                            ro_people = [
                                n
                                for n in runtime.memory_extractor.people.read(
                                    effective_text,
                                    recent_user_messages=recent_user,
                                )
                                if getattr(n, "is_news", False)
                                or getattr(n, "is_introduced", False)
                                or bool(getattr(n, "facts", ()))
                            ]
                            ro_cands_count = len(ro_cands) + len(ro_people)
                            if ro_explicit_save and ro_cands_count == 0:
                                ro_cands_count = 1
                        except Exception as ro_exc:
                            logger.debug("Read-only blocked-turn candidate inspection skipped: %s", ro_exc)

                        if ro_cands_count > 0 or (not pre.keep_message and ro_explicit_save):
                            memory_operation_status = "REJECTED_BY_POLICY"
                            memory_write_trace["operation_status"] = "REJECTED_BY_POLICY"
                            memory_write_trace["candidates_found"] = ro_cands_count
                            memory_write_trace["rejected_policy_count"] = ro_cands_count
                            memory_write_trace["stages"] = [
                                "EXTRACTED",
                                "policy_blocked_speaker_or_privacy",
                                "REJECTED_BY_POLICY",
                            ]
                        else:
                            memory_operation_status = "NO_CANDIDATE"
                            memory_write_trace["operation_status"] = "NO_CANDIDATE"
                            memory_write_trace["candidates_found"] = 0
                            memory_write_trace["stages"] = [
                                "NO_CANDIDATE",
                                "speaker_memory_inactive",
                            ]

                    pre_people_learned = int(getattr(result, "people_learned", 0) or 0) if can_store_turn else 0
                    if batch is not None:
                        try:
                            saved_items = tuple(getattr(batch, "saved_items", ()) or ())
                            updated_items = tuple(getattr(batch, "updated_items", ()) or ())
                            created_n = len(saved_items)
                            updated_n = len(updated_items)
                            people_n = max(int(getattr(batch, "people_saved", 0) or 0), pre_people_learned)
                            episodes_n = int(getattr(batch, "episodes_saved", 0) or 0)
                            threads_n = int(getattr(batch, "threads_updated", 0) or 0)
                            sensitive_n = int(getattr(batch, "sensitive_saved", 0) or 0)
                            dup_n = int(getattr(batch, "duplicate_count", 0) or 0)
                            rej_pol_n = int(getattr(batch, "rejected_policy_count", 0) or 0)
                            rej_conf_n = int(getattr(batch, "rejected_low_confidence_count", 0) or 0)
                            fail_n = int(getattr(batch, "failed_count", 0) or 0)
                            cands_n = int(getattr(batch, "candidates_found", 0) or 0)
                            batch_err = getattr(batch, "error_type", None)

                            for o in (*saved_items, *updated_items):
                                mem_obj = getattr(o, "memory", None)
                                if mem_obj is not None:
                                    if getattr(mem_obj, "memory_id", None):
                                        persisted_memory_ids.append(str(mem_obj.memory_id))
                                    if getattr(mem_obj, "memory_key", None):
                                        persisted_keys.append(str(mem_obj.memory_key))
                            # Include verified duplicate fact IDs (e.g. retrospective explicit consent confirmation)
                            verified_item_ids: list[str] = list(getattr(batch, "verified_fact_ids", ()) or ())
                            for v_item in tuple(getattr(batch, "verified_stored_items", ()) or ()):
                                v_mem = getattr(v_item, "memory", None)
                                if v_mem is not None:
                                    v_mid = str(getattr(v_mem, "memory_id", "") or "")
                                    v_key = str(getattr(v_mem, "memory_key", "") or "")
                                    if v_mid and v_mid not in verified_item_ids:
                                        verified_item_ids.append(v_mid)
                                    if v_key and v_key not in persisted_keys:
                                        persisted_keys.append(v_key)
                            for pid_w in getattr(runtime.memory_extractor.people, "last_written_ids", ()) or ():
                                if pid_w and str(pid_w) not in persisted_person_ids:
                                    persisted_person_ids.append(str(pid_w))
                            ep_id_w = getattr(batch, "explicit_save_episode_id", None)
                            if ep_id_w:
                                persisted_episode_ids.append(str(ep_id_w))

                            # Strict separation (M-P0.2 Section 6): structured facts vs episodes vs threads
                            facts_created_n = created_n + people_n
                            facts_updated_n = updated_n
                            memory_saved_count = facts_created_n + facts_updated_n + episodes_n + threads_n + sensitive_n
                            cats_list = list(getattr(batch, "persisted_categories", ()) or ())
                            if people_n and "people" not in cats_list:
                                cats_list.append("people")
                            memory_saved_categories = sorted(dict.fromkeys(c for c in cats_list if c))
                            clarification_needed = bool(getattr(batch, "clarification_needed", False))
                            explicit_save_req = bool(getattr(batch, "explicit_save_requested", False))
                            explicit_consent_rec = bool(getattr(batch, "explicit_consent_recorded", False))
                            p_classification = str(getattr(batch, "policy_classification", "no_candidate") or "no_candidate")

                            stages: list[str] = []
                            if cands_n > 0 or memory_saved_count > 0:
                                stages.append("EXTRACTED")
                            if clarification_needed or batch.status == "ambiguous_clarification":
                                stages.append("AMBIGUOUS_CLARIFICATION_ASKED")
                                memory_operation_status = "NO_CANDIDATE"
                            elif fail_n > 0 or batch.status == "error" or batch_err:
                                memory_operation_status = "FAILED" if memory_saved_count == 0 else "PERSISTED"
                            elif facts_created_n > 0 or episodes_n > 0 or sensitive_n > 0:
                                memory_operation_status = "PERSISTED"
                            elif facts_updated_n > 0 or threads_n > 0:
                                memory_operation_status = "UPDATED"
                            elif dup_n > 0:
                                memory_operation_status = "DUPLICATE"
                            elif rej_pol_n > 0 or (
                                batch.status in ("skipped_profile_memory_disabled", "skipped_paused")
                                and cands_n > 0
                            ):
                                memory_operation_status = "REJECTED_BY_POLICY"
                            elif rej_conf_n > 0:
                                stages.append("LOW_CONFIDENCE_SKIPPED")
                                memory_operation_status = "NO_CANDIDATE"
                            else:
                                memory_operation_status = "NO_CANDIDATE"
                            stages.append(memory_operation_status)

                            ids_to_verify_mem = list(dict.fromkeys([*persisted_memory_ids, *verified_item_ids]))
                            verify_res = (
                                runtime.verify_persisted_memory_ids(
                                    profile_id=pre.session.profile_id,
                                    memory_ids=ids_to_verify_mem,
                                    person_ids=persisted_person_ids,
                                    episode_ids=persisted_episode_ids,
                                )
                                if (ids_to_verify_mem or persisted_person_ids or persisted_episode_ids)
                                else {"checked": 0, "found": 0, "verified": False, "missing_ids": []}
                            )
                            missing_set = set(verify_res.get("missing_ids") or ())
                            verified_fact_ids_final = [
                                fid for fid in [*ids_to_verify_mem, *persisted_person_ids] if fid not in missing_set
                            ]
                            verified_in_db_flag = (
                                bool(verify_res["verified"])
                                if verify_res["checked"] > 0
                                else bool(sensitive_n > 0)
                            )

                            memory_write_trace = {
                                "operation_status": memory_operation_status,
                                "stages": stages,
                                "candidates_found": cands_n,
                                "facts_created": facts_created_n,
                                "facts_updated": facts_updated_n,
                                "created_count": created_n,
                                "updated_count": updated_n,
                                "people_saved": people_n,
                                "episodes_saved": episodes_n,
                                "threads_updated": threads_n,
                                "sensitive_saved": sensitive_n,
                                "duplicate_count": dup_n,
                                "rejected_policy_count": rej_pol_n,
                                "rejected_low_confidence_count": rej_conf_n,
                                "failed_count": fail_n,
                                "persisted_categories": memory_saved_categories,
                                "persisted_memory_ids": persisted_memory_ids[:16],
                                "persisted_person_ids": persisted_person_ids[:8],
                                "persisted_keys": persisted_keys[:16],
                                "verified_fact_ids": verified_fact_ids_final[:16],
                                "verified_in_db": verified_in_db_flag,
                                "verification_checked": int(verify_res["checked"]),
                                "verification_found": int(verify_res["found"]),
                                "explicit_save_requested": explicit_save_req,
                                "explicit_consent_recorded": explicit_consent_rec,
                                "clarification_needed": clarification_needed,
                                "policy_classification": p_classification,
                                "error_type": str(batch_err) if batch_err else None,
                            }
                        except Exception as ex:
                            logger.warning("Memory batch inspection failed (%s): %s", type(ex).__name__, ex)
                            memory_operation_status = "FAILED"
                            memory_write_trace["operation_status"] = "FAILED"
                            memory_write_trace["error_type"] = type(ex).__name__
                    elif pre_people_learned > 0:
                        memory_saved_count = pre_people_learned
                        memory_saved_categories = ["people"]
                        memory_operation_status = "PERSISTED"
                        memory_write_trace.update(
                            {
                                "operation_status": "PERSISTED",
                                "stages": ["EXTRACTED", "PERSISTED"],
                                "candidates_found": pre_people_learned,
                                "facts_created": pre_people_learned,
                                "people_saved": pre_people_learned,
                                "persisted_categories": ["people"],
                                "verified_in_db": True,
                            }
                        )

                    if memory_saved_count > 0:
                        if pre.speaker.is_owner:
                            with runtime._session_lock:
                                runtime.session_saved_memories_count += memory_saved_count
                                for c in memory_saved_categories:
                                    if c not in runtime.session_saved_topics:
                                        runtime.session_saved_topics.append(c)
                        try:
                            runtime.memory_extractor.people.connect_stories()
                        except Exception:
                            pass

                    # Record privacy-safe combined read/write trace (metadata/IDs/keys/statuses ONLY)
                    retrieval_trace_payload = (
                        (result.rag_diagnostics or {}).get("memory_retrieval_trace")
                        if isinstance(result.rag_diagnostics, dict)
                        else None
                    )
                    runtime.record_memory_pipeline_trace(
                        {
                            "timestamp_utc": _utc_now(),
                            "request_id": result.request_id,
                            "session_id": conv_id,
                            "active_profile_id": pre.session.profile_id,
                            "speaker_role": pre.speaker.role.value,
                            "identity_state": pre.speaker.state.value,
                            "retrieval": retrieval_trace_payload,
                            "write": memory_write_trace,
                        }
                    )
                    if memory_operation_status in ("PERSISTED", "UPDATED", "DUPLICATE", "REJECTED_BY_POLICY", "FAILED"):
                        self._send_sse_event(
                            "memory_write",
                            {
                                "request_id": result.request_id,
                                "status": memory_operation_status,
                                "saved_count": memory_saved_count,
                                "facts_created": int(memory_write_trace.get("facts_created", 0)),
                                "facts_updated": int(memory_write_trace.get("facts_updated", 0)),
                                "episodes_saved": int(memory_write_trace.get("episodes_saved", 0)),
                                "threads_updated": int(memory_write_trace.get("threads_updated", 0)),
                                "sensitive_saved": int(memory_write_trace.get("sensitive_saved", 0)),
                                "rejected_policy_count": int(memory_write_trace.get("rejected_policy_count", 0)),
                                "failed_count": int(memory_write_trace.get("failed_count", 0)),
                                "verified_fact_ids": list(memory_write_trace.get("verified_fact_ids", [])),
                                "categories": memory_saved_categories,
                                "verified_in_db": bool(memory_write_trace.get("verified_in_db", False)),
                                "memories_saved_total": runtime.session_saved_memories_count,
                            },
                        )

                # Finalize speaker turn tracking, visit logging, and optional consent/privacy follow-up
                followup_text = runtime.speaker_service.after_turn(
                    session=pre.session,
                    speaker=pre.speaker,
                    request_id=result.request_id,
                    user_text=effective_text,
                    assistant_text=text,
                    used_model=bool(result.used_model),
                    keep_message=pre.keep_message,
                    memory_batch=batch,
                    persisted_count=memory_saved_count,
                )
                final_speaker_view = runtime.speaker_service.speaker_view()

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
                    "response_depth": getattr(result, "response_depth", None),
                    "deliberate_telemetry": getattr(result, "deliberate_telemetry", None),
                    "switched_for_vision": switched_for_vision,
                    "memory_saved_count": memory_saved_count,
                    "memory_saved_categories": memory_saved_categories,
                    "memory_operation_status": memory_operation_status,
                    "memory_verified_in_db": bool(memory_write_trace.get("verified_in_db", False)),
                    "memory_retrieval_trace": retrieval_trace_payload,
                    "memory_write_trace": memory_write_trace,
                    "speaker_profile_id": pre.speaker.profile_id,
                    "speaker_name": final_speaker_view.get("name"),
                    "speaker_role": pre.speaker.role.value,
                    "identity_state": pre.speaker.state.value,
                    "evidence": pre.speaker.evidence.value,
                }
                if use_single_session:
                    saved_msg = runtime.append_session_message(role="assistant", content=text, meta=meta)
                else:
                    saved_msg = runtime.conversations.append_message(
                        conv_id, role="assistant", content=text, meta=meta
                    )

                followup_msg: Optional[dict[str, Any]] = None
                if followup_text:
                    fu_meta = {
                        "is_followup_prompt": True,
                        "is_local_identity_reply": True,
                        "speaker_profile_id": pre.speaker.profile_id,
                        "speaker_name": final_speaker_view.get("name"),
                    }
                    if use_single_session:
                        followup_msg = runtime.append_session_message(
                            role="assistant", content=followup_text, meta=fu_meta
                        )
                    else:
                        followup_msg = runtime.conversations.append_message(
                            conv_id, role="assistant", content=followup_text, meta=fu_meta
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

                self._send_sse_event("speaker", final_speaker_view)
                self._send_sse_event(
                    "done",
                    {
                        "session_id": conv_id,
                        "conversation_id": conv_id,
                        "message": saved_msg,
                        "followup_message": followup_msg,
                        "speaker": final_speaker_view,
                        "memories_saved_total": runtime.session_saved_memories_count,
                        "memory_operation_status": memory_operation_status,
                        "memory_write_trace": memory_write_trace,
                        "memory_retrieval_trace": retrieval_trace_payload,
                        "deliberate_telemetry": getattr(result, "deliberate_telemetry", None),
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

