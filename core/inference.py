"""Local conversational inference engine for CASSANDRA.

Coordinates SafetyGuard, PromptManager, and lazy ModelLoader without touching
any remote inference API. Serializes GPU access so multiple threads never run
generation concurrently on the same model instance.

PRIVACY: Never logs raw user messages or assistant responses in standard logs.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from contextlib import nullcontext
from dataclasses import dataclass, replace as dataclass_replace
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Sequence

from core.backends.base_backend import (
    BackendCancelledError,
    BackendError,
    BackendGenerateRequest,
    BackendTimeoutError,
)
from core.backends.llama_cpp_backend import LlamaCppBackend, strip_reasoning_from_content
from core.deliberate_response import (
    MAX_COMPLETENESS_REVISIONS,
    DeliberateTurnTelemetry,
    PerspectiveContext,
    ResponseDepthTier,
    build_deterministic_slot_fallback,
    build_perspective_guidance,
    check_perspective_consistency,
    decompose_user_intent,
    enrich_slots_with_verified_grounding,
    validate_answer_completeness,
)
from core.backends.transformers_backend import TransformersBackend
from core.model_loader import (
    AdapterLoadError,
    CudaUnavailableError,
    ModelLoader,
    ModelLoaderError,
    ModelOOMError,
    SwitchResult,
    _is_cuda_oom_exception,
    measure_memory_snapshot,
)
from core.model_monitor import ModelMonitor
from core.model_profiles import (
    ModelProfile,
    ModelProfileCatalog,
    check_profile_artifacts,
)
from core.model_registry import (
    ModelRegistry,
    ModelVersion,
    validate_adapter_compatibility,
)
from core.conversation_depth import (
    ConversationDepthController,
    ConversationLevel,
    ConversationStrategy,
    InteractionStyle,
    QuestionStrategy,
    ResponseLength,
    ResponseScope,
)
from core.conversation_policy import (
    enforce_question_budget,
    enforce_singular_person_reference,
    sanitize_assistant_experience_hallucinations,
    sanitize_first_meeting_claims,
    strip_generic_closing_questions,
)
from core.conversation_state import ConversationStateTracker
from core.identity import (
    ActiveIdentity,
    find_asked_about_person,
    other_person_privacy_reply,
    sensitive_data_reply,
)
from core.person_briefing import (
    PeopleTold,
    PersonBrief,
    acknowledge,
    drop_answered_questions,
    people_guidance,
    spell_names,
)
from core.prompt_manager import PROMPT_VERSION, PromptManager
from core.safety import SAFETY_POLICY_VERSION, RiskLevel, SafetyAction, SafetyGuard
from core.social_profile import HOBBIES
from core.tool_orchestrator import ToolOrchestrator

logger = logging.getLogger(__name__)

_ECHO_TOK_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _recent_user_messages(history: Optional[Sequence[dict[str, str]]]) -> list[str]:
    """What the user said last, as context for reading a message."""
    return [
        str(m.get("content", "")) for m in (history or []) if isinstance(m, dict) and m.get("role") == "user"
    ][-4:]


def _is_near_duplicate_of_last_assistant(
    reply_text: str,
    history: Optional[Sequence[dict[str, str]]],
) -> bool:
    """Detect when a small LLM copies the immediately preceding assistant turn verbatim."""
    if not reply_text or not history:
        return False
    prev_assistant = ""
    for item in reversed(history):
        if isinstance(item, dict) and str(item.get("role", "")).strip().lower() == "assistant":
            prev_assistant = str(item.get("content", "")).strip()
            if prev_assistant:
                break
    if len(prev_assistant) < 40 or len(reply_text.strip()) < 40:
        return False

    norm_new = " ".join(reply_text.strip().lower().split())
    norm_prev = " ".join(prev_assistant.lower().split())
    if norm_new == norm_prev:
        return True

    new_toks = set(_ECHO_TOK_RE.findall(norm_new))
    prev_toks = set(_ECHO_TOK_RE.findall(norm_prev))
    if not new_toks or not prev_toks:
        return False
    jaccard = len(new_toks & prev_toks) / max(1, len(new_toks | prev_toks))
    return jaccard >= 0.88


def _trim_incomplete_tail_if_truncated(text: str, *, finish_reason: Optional[str]) -> str:
    """When generation hits max_new_tokens (finish_reason == 'length'), trim any dangling partial sentence."""
    cleaned = (text or "").strip()
    if not cleaned or (finish_reason or "").strip().lower() != "length":
        return cleaned
    if cleaned[-1] in ".!?":
        return cleaned
    # Find last sentence-ending punctuation with enough body before it
    matches = list(re.finditer(r"[.!?](?:\s|$)", cleaned))
    if matches:
        last_end = matches[-1].end()
        candidate = cleaned[:last_end].strip()
        if len(candidate) >= max(40, len(cleaned) // 3):
            return candidate
    return cleaned


class InferenceError(RuntimeError):
    """Base error raised during local text generation."""


class InferenceCancelledError(InferenceError):
    """Raised when a pending inference request is cancelled before completion."""


class InferenceOOMError(InferenceError):
    """Raised when CUDA runs out of memory during generation."""


@dataclass(frozen=True)
class InferenceResult:
    """Structured local inference output and telemetry metadata."""

    response_text: str
    latency_ms: float
    prompt_tokens: int
    generated_tokens: int
    peak_vram_mb: Optional[float]
    used_model: bool
    safety_action: SafetyAction
    risk_level: RiskLevel
    thinking_disabled: bool
    model_id: str
    device: str
    dtype: str
    post_safety_override: bool = False
    request_id: str = ""
    adapter_sha256: Optional[str] = None
    tokens_per_second: Optional[float] = None
    retrieved_memory_ids: tuple[str, ...] = ()
    resolution_source: str = "model"  # 'model', 'personal_memory', 'safety_layer'
    runtime_backend: str = "transformers"
    runtime_version: Optional[str] = None
    model_sha256: Optional[str] = None
    tool_rounds: int = 0
    tool_names_executed: tuple[str, ...] = ()
    conversation_level: Optional[str] = None
    response_length_mode: Optional[str] = None
    interaction_style: Optional[str] = None
    question_strategy: Optional[str] = None
    response_scope: Optional[str] = None
    explicit_user_override: Optional[str] = None
    people_learned: int = 0  # only for replies without the model; the others are extracted later
    precommitted_memory_batch: Optional[Any] = None
    rag_route: Optional[str] = None
    rag_citations: tuple[dict[str, Any], ...] = ()
    rag_used_local_knowledge: bool = False
    rag_used_visual_reinspection: bool = False
    rag_used_video_frames: bool = False
    rag_used_external_web: bool = False
    rag_diagnostics: Optional[dict[str, Any]] = None
    response_depth: Optional[str] = None
    deliberate_telemetry: Optional[dict[str, Any]] = None


_FALSE_FULL_SAVE_CLAIM_RE = re.compile(
    r"\b(?:semua(?:nya)?\s+(?:info(?:rmasi)?|fakta|data|cerita)?\s*(?:sudah|udah|telah)\s+"
    r"(?:ku|aku\s+)?(?:simpan|tersimpan|disimpan|catat|aman)"
    r"|(?:sudah|udah)\s+(?:ku|aku\s+)?simpan\s+semua(?:nya)?)\b",
    re.IGNORECASE,
)
_HONEST_PARTIAL_OR_FAIL_CUE_RE = re.compile(
    r"\b(?:belum\s+lengkap|sebagian|parsial|gagal|belum\s+berhasil|tidak\s+(?:berhasil|bisa)\s+disimpan|ditolak)\b",
    re.IGNORECASE,
)
_FALSE_SUCCESS_WHEN_FAILED_RE = re.compile(
    r"(?<!belum\s)(?<!tidak\s)(?<!nggak\s)(?<!gak\s)(?<!gagal\s)"
    r"\b(?:sudah|udah|telah)\s+(?:ku|aku\s+)?(?:simpan|tersimpan|disimpan|catat)\b",
    re.IGNORECASE,
)
_IMPERATIVE_PERSONAL_LOOKUP_RE = re.compile(
    r"\b(?:sebut(?:in|kan)?|kasih\s+tahu|kasih\s+tau|beri\s+tahu|jelas(?:in|kan)|"
    r"cerita(?:in|kan)|rangkum|ringkas|rekap|ingat(?:kan)?)\b",
    re.IGNORECASE,
)


def _format_batch_item_for_prompt(item: Any) -> str:
    detail = getattr(item, "detail", None)
    val = str(getattr(item, "memory_value", "")).strip()
    key = str(getattr(item, "memory_key", "")).strip()
    if key in ("profile.birth_date", "profile.birthday") and not detail:
        try:
            from core.birth_dates import format_birth_date_id

            detail = format_birth_date_id(val)
        except Exception:
            pass
    det_suffix = f" ({detail})" if detail and detail.lower() not in val.lower() else ""
    return f"{key} = {val}{det_suffix}"


def _format_batch_item_human(item: Any) -> str:
    detail = getattr(item, "detail", None)
    val = str(getattr(item, "memory_value", "")).strip()
    key = str(getattr(item, "memory_key", "")).strip()
    if key in ("profile.birth_date", "profile.birthday"):
        try:
            from core.birth_dates import format_birth_date_id

            return format_birth_date_id(val)
        except Exception:
            pass
    det_suffix = f" ({detail})" if detail and detail.lower() not in val.lower() else ""
    return f"{val}{det_suffix}"


def build_verified_save_guidance(
    sync_batch: Any,
    *,
    is_explicit_save: bool,
    forget_target: Optional[str],
) -> str:
    """Build strict LLM confirmation guidance grounded in actual SQLite persistence results."""
    if is_explicit_save:
        batch_res = getattr(sync_batch, "batch_result", None)
        if batch_res is not None and getattr(batch_res, "items", ()):
            status = batch_res.status
            stored = batch_res.verified_stored_items
            failed = batch_res.failed_or_rejected_items

            if status == "success":
                stored_lines = "\n".join(f"  * {_format_batch_item_for_prompt(it)}" for it in stored)
                return (
                    "\n- STATUS PENYIMPANAN MEMORI TERVERIFIKASI (BATCH COMMITTED):\n"
                    f"  Hasil aktual SQLite: status=success, facts_created={batch_res.created_count}, "
                    f"facts_updated={batch_res.updated_count}, failed_count=0.\n"
                    f"  Fakta yang BENAR-BENAR tersimpan di database:\n{stored_lines}\n"
                    "  ATURAN KONFIRMASI JUJUR: Konfirmasi dengan hangat dan ringkas HANYA fakta yang "
                    "tercantum di daftar di atas. DILARANG mengklaim penyimpanan fakta lain "
                    "(seperti kampus, semester, magang, proyek, atau cerita lama) di luar daftar tersebut."
                )

            if status == "duplicate_only":
                stored_lines = "\n".join(f"  * {_format_batch_item_for_prompt(it)}" for it in stored)
                return (
                    "\n- STATUS PENYIMPANAN MEMORI TERVERIFIKASI (SUDAH TERSIMPAN & TERKONFIRMASI):\n"
                    f"  Hasil aktual SQLite: status=duplicate_only, verified_count={len(stored)}, failed_count=0 (tanpa duplikasi).\n"
                    f"  Fakta yang terkonfirmasi sudah aman tersimpan di database:\n{stored_lines}\n"
                    "  ATURAN KONFIRMASI JUJUR: Konfirmasi dengan hangat dan ringkas bahwa HANYA fakta "
                    "persis di daftar di atas yang sudah tersimpan aman di memori lokalmu. "
                    "DILARANG menyebut fakta lain (seperti kampus, semester, magang, atau proyek) di luar daftar tersebut."
                )

            if status == "partial_success":
                stored_lines = "\n".join(f"  * {_format_batch_item_for_prompt(it)}" for it in stored)
                failed_lines = "\n".join(
                    f"  * {_format_batch_item_for_prompt(it)} — alasan: {it.reason_detail or it.reason_code}"
                    for it in failed
                )
                return (
                    "\n- STATUS PENYIMPANAN MEMORI PARSIAL (BELUM LENGKAP — WAJIB JUJUR):\n"
                    f"  Hasil aktual SQLite: status=partial_success, created_count={batch_res.created_count}, "
                    f"updated_count={batch_res.updated_count}, duplicate_count={batch_res.duplicate_count}, "
                    f"failed_count={batch_res.failed_count}, rejected_count={batch_res.rejected_count}.\n"
                    f"  BERHASIL DISIMPAN:\n{stored_lines}\n"
                    f"  BELUM BERHASIL / GAGAL DISIMPAN:\n{failed_lines}\n"
                    "  ATURAN WAJIB: DILARANG KERAS mengklaim semua informasi sudah tersimpan! "
                    "Sampaikan secara jujur bahwa penyimpanan belum lengkap, sebutkan fakta yang berhasil "
                    "disimpan DAN fakta yang belum berhasil disimpan beserta alasannya."
                )

            failed_lines = "\n".join(
                f"  * {_format_batch_item_for_prompt(it)} — alasan: {it.reason_detail or it.reason_code}"
                for it in failed
            )
            return (
                "\n- STATUS PENYIMPANAN MEMORI GAGAL / DITOLAK:\n"
                f"  Hasil aktual SQLite: status={status}, created_count=0, updated_count=0, "
                f"failed_count={batch_res.failed_count}, rejected_count={batch_res.rejected_count}.\n"
                f"  Item yang gagal/ditolak:\n{failed_lines}\n"
                "  ATURAN WAJIB: DILARANG mengklaim informasi sudah disimpan. Sampaikan dengan jujur "
                "bahwa penyimpanan belum berhasil dan sebutkan alasannya."
            )

        # Fallback: person facts / sensitive vault / episodic story save status (M5.3.2 + M-P0.2)
        if getattr(sync_batch, "people_saved", 0) > 0:
            src_turn = getattr(sync_batch, "retrospective_source_turn", None) or ""
            return (
                "\n- STATUS PENYIMPANAN MEMORI TERVERIFIKASI (PERSON FACT COMMITTED):\n"
                f"  Fakta orang terkait SUDAH tersimpan di Person Registry SQLite ({sync_batch.people_saved} catatan"
                + (f"; sumber: {src_turn[:120]}" if src_turn else "")
                + "). Konfirmasi dengan hangat dan ringkas HANYA info orang tersebut."
            )
        if getattr(sync_batch, "sensitive_saved", 0) > 0:
            return (
                "\n- STATUS PENYIMPANAN MEMORI TERVERIFIKASI (SENSITIVE VAULT COMMITTED):\n"
                "  Data sensitif (alamat rumah) SUDAH tersimpan terenkripsi dengan izin eksplisit pemilik. "
                "Konfirmasi dengan singkat tanpa membocorkan detail lain."
            )
        if getattr(sync_batch, "explicit_save_committed", False):
            ep_sum = getattr(sync_batch, "explicit_save_summary", None) or ""
            sum_line = f"  Ringkasan episode yang baru disimpan: {ep_sum}\n" if ep_sum else ""
            return (
                "\n- STATUS PENYIMPANAN MEMORI TERVERIFIKASI (EPISODIC COMMITTED — 0 FAKTA TERSTRUKTUR BARU):\n"
                f"  Hasil aktual SQLite: facts_created=0, episodes_saved={getattr(sync_batch, 'episodes_saved', 0)}, "
                f"threads_updated={getattr(sync_batch, 'threads_updated', 0)}, topik={sync_batch.explicit_save_topic or 'personal_story'}.\n"
                f"{sum_line}"
                "  ATURAN KONFIRMASI JUJUR: Konfirmasi dengan hangat bahwa cerita/catatan tersebut sudah tersimpan "
                "sebagai episode untuk dilanjutkan di sesi berikutnya. DILARANG mengklaim fakta lain di luar ringkasan di atas."
            )
        if getattr(sync_batch, "write_state", "") == "policy_rejected":
            return (
                "\n- STATUS PENYIMPANAN MEMORI DITOLAK KEBIJAKAN PRIVASI (POLICY_REJECTED): "
                f"Alasan: {sync_batch.explicit_save_reason or 'mengandung data terlarang'}. "
                "JANGAN mengklaim cerita sudah disimpan. Jelaskan alasannya dengan sopan dan "
                "tawarkan alternatif aman (misalnya menyimpan inti cerita tanpa data sensitif/kredensial)."
            )
        return (
            "\n- STATUS PENYIMPANAN MEMORI BELUM BERHASIL: "
            f"Status: {sync_batch.write_state} ({sync_batch.explicit_save_reason or 'konteks belum cukup'}). "
            "JANGAN mengklaim cerita sudah tersimpan. Sampaikan dengan jujur dan minta pengguna "
            "menuliskan inti cerita yang ingin disimpan."
        )

    if forget_target is not None:
        if getattr(sync_batch, "write_state", "") == "committed":
            return (
                "\n- STATUS PENGHAPUSAN MEMORI TERVERIFIKASI: Cerita terkait sudah dihapus dari "
                "memori lokal SQLite sesuai permintaan pengguna. Konfirmasi dengan singkat dan sopan."
            )
        return (
            "\n- STATUS PENGHAPUSAN MEMORI: Tidak ditemukan cerita tersimpan yang cocok untuk "
            "dihapus. Sampaikan dengan jujur."
        )
    return ""


def enforce_honest_save_confirmation(
    reply_text: str,
    sync_batch: Optional[Any],
    *,
    is_explicit_save: bool,
) -> str:
    """Guarantee assistant never claims complete persistence on partial/failed SQLite commits."""
    if not is_explicit_save or sync_batch is None:
        return reply_text

    batch_res = getattr(sync_batch, "batch_result", None)
    if batch_res is not None and getattr(batch_res, "items", ()):
        if batch_res.status == "partial_success":
            stored_desc = ", ".join(_format_batch_item_human(it) for it in batch_res.verified_stored_items)
            failed_desc = "; ".join(
                f"{_format_batch_item_human(it)} ({it.reason_detail or it.reason_code})"
                for it in batch_res.failed_or_rejected_items
            )
            claimed_all = bool(_FALSE_FULL_SAVE_CLAIM_RE.search(reply_text or ""))
            mentions_incomplete = bool(_HONEST_PARTIAL_OR_FAIL_CUE_RE.search(reply_text or ""))
            if claimed_all or not mentions_incomplete:
                return (
                    f"Penyimpanan memori belum lengkap ({len(batch_res.verified_stored_items)} dari "
                    f"{len(batch_res.items)} fakta tersimpan). "
                    f"Yang berhasil disimpan: {stored_desc}. "
                    f"Yang belum berhasil disimpan: {failed_desc}."
                )
            return reply_text

        if batch_res.status == "failed":
            failed_desc = "; ".join(
                f"{_format_batch_item_human(it)} ({it.reason_detail or it.reason_code})"
                for it in batch_res.failed_or_rejected_items
            )
            if _FALSE_SUCCESS_WHEN_FAILED_RE.search(reply_text or "") or not _HONEST_PARTIAL_OR_FAIL_CUE_RE.search(reply_text or ""):
                return (
                    f"Maaf, informasi tersebut belum berhasil kusimpan ke memori lokal. "
                    f"Rincian kendala: {failed_desc or 'penyimpanan gagal'}."
                )
            return reply_text

    # Non-batch explicit save failure / policy rejection guard
    if not getattr(sync_batch, "explicit_save_committed", False) and getattr(sync_batch, "total_persisted", 0) == 0:
        if _FALSE_SUCCESS_WHEN_FAILED_RE.search(reply_text or ""):
            reason = getattr(sync_batch, "explicit_save_reason", None) or "penyimpanan belum terkonfirmasi di database"
            return (
                f"Maaf, informasi tersebut belum berhasil kusimpan ke memori lokal ({reason})."
            )
    return reply_text


class InferenceEngine:
    """Thread-safe local chat inference coordinator for CASSANDRA."""

    def __init__(
        self,
        model_loader: ModelLoader,
        prompt_manager: Optional[PromptManager] = None,
        safety_guard: Optional[SafetyGuard] = None,
        monitor: Optional[ModelMonitor] = None,
        memory_retriever: Optional[Any] = None,
        personal_fact_resolver: Optional[Any] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        repetition_penalty: float = 1.08,
        do_sample: bool = True,
        critical_min_free_ram_mb: float = 64.0,
        critical_min_free_vram_mb: float = 256.0,
        max_memory_context_tokens: int = 220,
        llama_backend: Optional[LlamaCppBackend] = None,
        active_backend_name: str = "transformers",
        registry: Optional[ModelRegistry] = None,
        fallback_version: Optional[ModelVersion] = None,
        tool_orchestrator: Optional[ToolOrchestrator] = None,
        tool_calling_enabled: bool = False,
        presence_penalty: float = 0.0,
        enable_thinking: bool = False,
        conversation_controller: Optional[ConversationDepthController] = None,
        deep_max_new_tokens: int = 448,
        rag_orchestrator: Optional[Any] = None,
        gpu_gate: Optional[Any] = None,
        profile_catalog: Optional[ModelProfileCatalog] = None,
    ) -> None:
        self._loader = model_loader
        self._transformers_backend = TransformersBackend(model_loader)
        self._llama_backend = llama_backend
        clean_backend = (active_backend_name or "transformers").strip().lower()
        self._active_backend_name: str = (
            "llama.cpp"
            if clean_backend == "llama.cpp" and llama_backend is not None
            else "transformers"
        )
        self._registry = registry
        self._fallback_version = fallback_version
        self._tool_orchestrator = tool_orchestrator
        self._tool_calling_enabled = bool(tool_calling_enabled)
        self._presence_penalty = max(0.0, float(presence_penalty))
        self._enable_thinking = bool(enable_thinking)

        self._prompt_manager = prompt_manager or PromptManager()
        self._safety = safety_guard or SafetyGuard()
        self._monitor = monitor
        self._memory_retriever = memory_retriever
        if personal_fact_resolver is not None:
            self._fact_resolver = personal_fact_resolver
        elif memory_retriever is not None and hasattr(memory_retriever, "manager"):
            from continual_learning.memory.personal_fact_resolver import (
                PersonalFactResolver,
            )

            self._fact_resolver = PersonalFactResolver(manager=memory_retriever.manager)
        else:
            self._fact_resolver = None
        self._max_new_tokens = max(16, int(max_new_tokens))
        self._conversation_controller = (
            conversation_controller
            or ConversationDepthController(
                default_max_new_tokens=self._max_new_tokens,
                deep_max_new_tokens=max(self._max_new_tokens, int(deep_max_new_tokens)),
            )
        )
        self._temperature = float(temperature)
        self._top_p = float(top_p)
        self._top_k = int(top_k)
        self._repetition_penalty = float(repetition_penalty)
        self._do_sample = bool(do_sample)
        self._critical_min_free_ram_mb = float(critical_min_free_ram_mb)
        self._critical_min_free_vram_mb = float(critical_min_free_vram_mb)
        self._max_memory_context_tokens = max(48, int(max_memory_context_tokens))
        self._conversation_state = ConversationStateTracker()
        self._drop_prompt_cache = False
        # Request id and start of the last message that told something about people
        self._learned_from: Optional[tuple[str, str]] = None
        self._inference_lock = threading.Lock()
        self._rag_orchestrator = rag_orchestrator
        self._gpu_gate = gpu_gate
        self._profile_catalog = profile_catalog

    def attach_rag_orchestrator(
        self,
        orchestrator: Optional[Any],
        *,
        gpu_gate: Optional[Any] = None,
    ) -> None:
        """Attach or replace the M6.5 AgenticRagOrchestrator and shared PriorityGpuGate."""
        self._rag_orchestrator = orchestrator
        if gpu_gate is not None:
            self._gpu_gate = gpu_gate

    @property
    def rag_orchestrator(self) -> Optional[Any]:
        return self._rag_orchestrator

    @property
    def conversation_state(self) -> ConversationStateTracker:
        """Return the active working-memory ConversationStateTracker (M5.3.6)."""
        return self._conversation_state

    def _sync_conversation_state_card(
        self,
        *,
        history: Optional[Sequence[dict[str, str]]],
        cleaned_message: str,
        resolved_people: Sequence[Any] = (),
        retrieved_episodes: Sequence[Any] = (),
        allow_card: bool = True,
        active_speaker: Optional[str] = None,
    ) -> tuple[str, Optional[str]]:
        """Update working semantic-role state and build compact context card when relevant."""
        try:
            known_people: Sequence[Any] = ()
            if self._memory_retriever is not None and hasattr(self._memory_retriever, "manager"):
                try:
                    known_people = self._memory_retriever.manager.longitudinal.list_people(
                        status="active", limit=50
                    )
                except Exception:
                    known_people = ()
            self._conversation_state.sync_from_conversation(
                history=history,
                current_user_message=cleaned_message,
                known_people=known_people,
                resolved_people=resolved_people,
                retrieved_episodes=retrieved_episodes,
                active_speaker=active_speaker,
            )
            if not allow_card:
                return "", None
            return (
                self._conversation_state.build_context_card(),
                self._conversation_state.ambiguous_pronoun_hint,
            )
        except Exception as exc:
            logger.debug("ConversationStateTracker skipped safely: %s", exc)
            return "", None

    @classmethod
    def from_config(
        cls,
        model_loader: ModelLoader,
        config: Optional[dict[str, Any]] = None,
        monitor: Optional[ModelMonitor] = None,
        memory_retriever: Optional[Any] = None,
        personal_fact_resolver: Optional[Any] = None,
        llama_backend: Optional[LlamaCppBackend] = None,
        active_backend_name: Optional[str] = None,
        registry: Optional[ModelRegistry] = None,
        fallback_version: Optional[ModelVersion] = None,
        tool_orchestrator: Optional[ToolOrchestrator] = None,
        profile_catalog: Optional[ModelProfileCatalog] = None,
    ) -> "InferenceEngine":
        """Create an InferenceEngine configured from app_config.json."""
        cfg = config or {}
        inf_cfg = cfg.get("inference", {})
        mem_cfg = cfg.get("memory", {})
        lc_cfg = cfg.get("llama_cpp", {})
        model_cfg = cfg.get("model", {})
        conv_cfg = cfg.get("conversation", {}) if isinstance(cfg.get("conversation"), dict) else {}
        resolved_backend = (
            active_backend_name
            if active_backend_name is not None
            else (
                "llama.cpp"
                if llama_backend is not None
                and str(model_cfg.get("runtime_backend", "llama.cpp")).strip().lower()
                == "llama.cpp"
                else "transformers"
            )
        )
        prompt_manager = PromptManager(
            max_prompt_tokens=int(inf_cfg.get("max_prompt_tokens", 2048)),
            max_history_messages=int(inf_cfg.get("max_history_messages", 16)),
        )
        return cls(
            model_loader=model_loader,
            prompt_manager=prompt_manager,
            safety_guard=SafetyGuard(),
            monitor=monitor,
            memory_retriever=memory_retriever,
            personal_fact_resolver=personal_fact_resolver,
            max_new_tokens=int(inf_cfg.get("max_new_tokens", 256)),
            temperature=float(inf_cfg.get("temperature", 0.7)),
            top_p=float(inf_cfg.get("top_p", 0.8)),
            top_k=int(inf_cfg.get("top_k", 20)),
            repetition_penalty=float(inf_cfg.get("repetition_penalty", 1.08)),
            do_sample=bool(inf_cfg.get("do_sample", True)),
            max_memory_context_tokens=int(mem_cfg.get("max_context_tokens", 220)),
            llama_backend=llama_backend,
            active_backend_name=resolved_backend,
            registry=registry,
            fallback_version=fallback_version,
            tool_orchestrator=tool_orchestrator,
            tool_calling_enabled=bool(lc_cfg.get("tool_calling_enabled", False)),
            presence_penalty=float(inf_cfg.get("presence_penalty", 0.0)),
            enable_thinking=bool(model_cfg.get("enable_thinking", False)),
            deep_max_new_tokens=int(conv_cfg.get("deep_max_new_tokens", 448)),
            profile_catalog=profile_catalog,
        )

    @property
    def active_backend_name(self) -> str:
        return self._active_backend_name

    @property
    def active_backend(self) -> Any:
        if self._active_backend_name == "llama.cpp" and self._llama_backend is not None:
            return self._llama_backend
        return self._transformers_backend

    @property
    def llama_backend(self) -> Optional[LlamaCppBackend]:
        return self._llama_backend

    @property
    def transformers_backend(self) -> TransformersBackend:
        return self._transformers_backend

    @property
    def is_model_loaded(self) -> bool:
        return bool(self.active_backend.is_loaded)

    @property
    def active_model_id(self) -> str:
        return str(self.active_backend.active_model_id)

    @property
    def profile_catalog(self) -> Optional[ModelProfileCatalog]:
        return self._profile_catalog

    @property
    def active_profile(self) -> Optional[ModelProfile]:
        if self._active_backend_name == "llama.cpp" and self._llama_backend is not None:
            prof = getattr(self._llama_backend, "active_profile", None)
            if prof is not None:
                return prof
        if self._profile_catalog is not None:
            return self._profile_catalog.get_profile(self.active_model_id)
        return None

    def attach_profile_catalog(self, catalog: Optional[ModelProfileCatalog]) -> None:
        self._profile_catalog = catalog

    @property
    def tool_orchestrator(self) -> Optional[ToolOrchestrator]:
        return self._tool_orchestrator

    @property
    def tool_calling_enabled(self) -> bool:
        return self._tool_calling_enabled

    def set_tool_calling_enabled(self, enabled: bool) -> None:
        self._tool_calling_enabled = bool(enabled)

    def runtime_status_summary(self) -> dict[str, Any]:
        return dict(self.active_backend.status_summary())

    def configure_active_version(self, version: ModelVersion) -> None:
        """Configure the active backend lazily from a ModelVersion without loading."""
        compat_ok, compat_msg = validate_adapter_compatibility(
            base_model=version.base_model,
            runtime_backend=version.runtime_backend,
            adapter_path=version.adapter_path,
            parent_model_id=version.parent_model_id,
            project_root=self._registry.project_root if self._registry else None,
        )
        if not compat_ok:
            raise AdapterLoadError(compat_msg)

        backend_kind = (version.runtime_backend or "transformers").strip().lower()
        if backend_kind == "llama.cpp":
            if self._llama_backend is None:
                raise ModelLoaderError(
                    "Backend llama.cpp belum diinisialisasi untuk model GGUF."
                )
            matched_profile = (
                self._profile_catalog.get_profile(version.model_id)
                if self._profile_catalog is not None
                else None
            )
            if matched_profile is not None:
                self._llama_backend.apply_profile(matched_profile)
            else:
                self._llama_backend.configure_model(
                    model_id=version.model_id,
                    base_model=version.base_model,
                    model_path=version.model_path or self._llama_backend.server_manager.config.model_path,
                    quantization=version.quantization or "Q4_K_M",
                    model_sha256=version.model_sha256,
                    context_length=version.context_length,
                )
            self._active_backend_name = "llama.cpp"
        else:
            self._loader.configure_version(
                registry_model_id=version.model_id,
                base_model=version.base_model,
                adapter_path=version.adapter_path,
                adapter_sha256=version.adapter_sha256,
            )
            self._active_backend_name = "transformers"

    def load_active_model(self) -> None:
        """Load active backend while ensuring the inactive backend is unloaded first."""
        with self._inference_lock:
            if self._active_backend_name == "llama.cpp" and self._llama_backend is not None:
                if self._transformers_backend.is_loaded:
                    self._transformers_backend.unload()
                self._llama_backend.load()
                if self._registry is not None:
                    try:
                        self._registry.update_runtime_metadata(
                            self._llama_backend.active_model_id,
                            runtime_version=self._llama_backend.runtime_version,
                            model_sha256=self._llama_backend.model_sha256,
                        )
                    except Exception:
                        pass
            else:
                if self._llama_backend is not None and self._llama_backend.is_loaded:
                    self._llama_backend.unload()
                self._transformers_backend.load()

    def unload_active_model(self) -> None:
        """Unload all loaded backends cleanly and free GPU VRAM."""
        with self._inference_lock:
            if self._llama_backend is not None and (
                self._llama_backend.is_loaded
                or self._llama_backend.server_manager.is_process_alive
            ):
                self._llama_backend.unload()
            if self._transformers_backend.is_loaded or getattr(self._loader, "_model", None) is not None:
                self._transformers_backend.unload()

    def switch_model(
        self,
        target_version: ModelVersion,
        fallback_version: Optional[ModelVersion] = None,
        *,
        load_now: bool = True,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> SwitchResult:
        """Safely switch across backends and llama.cpp model profiles (single-model guard).

        Guarantees the previous server/model is completely stopped and GPU VRAM released
        BEFORE running target preflight guards and starting the target profile, and
        automatically restores the previous stable profile (or Qwen Production) on failure.
        """
        def _emit(msg: str) -> None:
            if callable(status_callback):
                try:
                    status_callback(msg)
                except Exception:
                    pass

        with self._inference_lock:
            t_switch_start = time.perf_counter()
            prev_id = self.active_model_id
            prev_backend_name = self._active_backend_name
            was_loaded = self.is_model_loaded
            prev_llama_profile: Optional[ModelProfile] = (
                self._llama_backend.active_profile
                if self._llama_backend is not None
                else None
            )
            prev_llama_spec = (
                (
                    self._llama_backend.active_model_id,
                    self._llama_backend.base_model,
                    self._llama_backend._model_path,
                    self._llama_backend.quantization,
                    self._llama_backend.model_sha256,
                    self._llama_backend._context_length,
                )
                if self._llama_backend is not None
                else None
            )
            prev_transformers_spec = (
                self._loader.active_model_id,
                self._loader.model_id,
                self._loader.adapter_path,
                self._loader.adapter_sha256,
            )

            compat_ok, compat_msg = validate_adapter_compatibility(
                base_model=target_version.base_model,
                runtime_backend=target_version.runtime_backend,
                adapter_path=target_version.adapter_path,
                parent_model_id=target_version.parent_model_id,
                project_root=self._registry.project_root if self._registry else None,
            )
            if not compat_ok:
                return SwitchResult(
                    success=False,
                    active_model_id=prev_id,
                    previous_model_id=prev_id,
                    fell_back=False,
                    loaded_now=was_loaded,
                    message=f"Model '{target_version.model_id}' ditolak karena ketidakcocokan adapter.",
                    error=compat_msg,
                )

            target_backend_name = (target_version.runtime_backend or "transformers").strip().lower()
            target_profile: Optional[ModelProfile] = (
                self._profile_catalog.get_profile(target_version.model_id)
                if self._profile_catalog is not None
                else None
            )
            fb = fallback_version or self._fallback_version

            # Fast path: pure Transformers -> Transformers switch (preserves exact M4 behavior)
            if (
                target_backend_name == "transformers"
                and prev_backend_name == "transformers"
                and (
                    self._llama_backend is None
                    or not self._llama_backend.server_manager.is_process_alive
                )
            ):
                return self._loader.switch_model(
                    target_model_id=target_version.model_id,
                    target_base_model=target_version.base_model,
                    target_adapter_path=target_version.adapter_path,
                    target_adapter_sha256=target_version.adapter_sha256,
                    fallback_model_id=fb.model_id if fb else None,
                    fallback_base_model=fb.base_model if fb else None,
                    fallback_adapter_path=fb.adapter_path if fb else None,
                    fallback_adapter_sha256=fb.adapter_sha256 if fb else None,
                    load_now=load_now,
                )

            # No-op if exact target profile is already active and loaded
            if (
                target_version.model_id == prev_id
                and target_backend_name == prev_backend_name
                and (not load_now or was_loaded)
            ):
                return SwitchResult(
                    success=True,
                    active_model_id=prev_id,
                    previous_model_id=prev_id,
                    fell_back=False,
                    loaded_now=was_loaded,
                    message=f"Model '{prev_id}' sudah aktif.",
                )

            # Pre-check artifact existence BEFORE stopping active model (real subprocesses only)
            if (
                target_backend_name == "llama.cpp"
                and target_profile is not None
                and self._llama_backend is not None
                and getattr(self._llama_backend.server_manager, "_popen_factory", None) is None
            ):
                art_ok, art_msg = check_profile_artifacts(
                    target_profile,
                    project_root=self._llama_backend.server_manager._project_root,
                )
                if not art_ok:
                    return SwitchResult(
                        success=False,
                        active_model_id=prev_id,
                        previous_model_id=prev_id,
                        fell_back=False,
                        loaded_now=was_loaded,
                        message=f"Artefak '{target_profile.display_name}' tidak tersedia atau tidak cocok.",
                        error=art_msg,
                    )

            # 1. Always stop/unload BOTH backends FIRST so two models NEVER coexist in RAM/VRAM
            _emit(f"Menghentikan model aktif ({prev_id}) dan membebaskan VRAM...")
            post_unload_snap = None
            if self._llama_backend is not None and (
                self._llama_backend.is_loaded
                or self._llama_backend.server_manager.is_process_alive
            ):
                post_unload_snap = self._llama_backend.unload()
            if self._transformers_backend.is_loaded or getattr(self._loader, "_model", None) is not None:
                self._transformers_backend.unload()
            self._drop_prompt_cache = True

            # 2. Measure post-shutdown RAM/VRAM & run target preflight guard before launch
            preflight_dict: Optional[dict[str, Any]] = None
            try:
                self.configure_active_version(target_version)
                if load_now:
                    if self._active_backend_name == "llama.cpp" and self._llama_backend is not None:
                        _emit(f"Memeriksa ketersediaan RAM/VRAM untuk {target_version.display_name}...")
                        pf = self._llama_backend.run_preflight_check(target_profile)
                        preflight_dict = pf.to_dict()
                        if not pf.ok:
                            reason_full = (
                                f"{pf.blocking_reason} {pf.recovery_hint}"
                                if pf.recovery_hint
                                else (pf.blocking_reason or "RAM/VRAM tidak mencukupi.")
                            )
                            raise ModelOOMError(reason_full)
                        _emit(f"Memuat {target_version.display_name}...")
                        self._llama_backend.load()
                        if self._registry is not None:
                            try:
                                self._registry.update_runtime_metadata(
                                    target_version.model_id,
                                    runtime_version=self._llama_backend.runtime_version,
                                    model_sha256=self._llama_backend.model_sha256,
                                )
                            except Exception:
                                pass
                    else:
                        torch_mod = self._loader._get_torch()
                        headroom_err = self._loader._check_memory_headroom(torch_mod)
                        if headroom_err is not None:
                            raise ModelOOMError(headroom_err)
                        self._transformers_backend.load()

                post_load_snap = (
                    self._llama_backend._memory_probe()
                    if self._active_backend_name == "llama.cpp" and self._llama_backend is not None
                    else None
                )
                elapsed_ms = round((time.perf_counter() - t_switch_start) * 1000.0, 2)
                return SwitchResult(
                    success=True,
                    active_model_id=self.active_model_id,
                    previous_model_id=prev_id,
                    fell_back=False,
                    loaded_now=self.is_model_loaded,
                    message=f"Berhasil beralih ke '{target_version.display_name}' ({self._active_backend_name}).",
                    telemetry={
                        "switch_latency_ms": elapsed_ms,
                        "post_unload_ram_avail_mb": (
                            post_unload_snap.ram_available_mb if post_unload_snap else None
                        ),
                        "post_unload_vram_free_mb": (
                            post_unload_snap.vram_free_mb if post_unload_snap else None
                        ),
                        "post_load_ram_avail_mb": (
                            post_load_snap.ram_available_mb if post_load_snap else None
                        ),
                        "post_load_vram_used_mb": (
                            post_load_snap.vram_allocated_mb if post_load_snap else None
                        ),
                        "post_load_vram_free_mb": (
                            post_load_snap.vram_free_mb if post_load_snap else None
                        ),
                        "preflight": preflight_dict,
                    },
                )
            except Exception as exc:
                err_msg = str(exc)
                logger.warning(
                    "Model switch to '%s' (%s) failed: %s; rolling back safely.",
                    target_version.model_id,
                    target_backend_name,
                    err_msg,
                )
                # Ensure ONLY the attempted failed backend is completely stopped
                if self._llama_backend is not None and (
                    self._llama_backend.is_loaded
                    or self._llama_backend.server_manager.is_process_alive
                ):
                    self._llama_backend.unload()
                if (
                    self._transformers_backend.is_loaded
                    or getattr(self._loader, "_model", None) is not None
                ):
                    self._transformers_backend.unload()

                fail_telemetry = {
                    "switch_latency_ms": round((time.perf_counter() - t_switch_start) * 1000.0, 2),
                    "post_unload_ram_avail_mb": (
                        post_unload_snap.ram_available_mb if post_unload_snap else None
                    ),
                    "post_unload_vram_free_mb": (
                        post_unload_snap.vram_free_mb if post_unload_snap else None
                    ),
                    "preflight": preflight_dict,
                }

                # 3a. Restore previous llama.cpp profile (or stable fallback profile) when safe
                restore_llama_profile: Optional[ModelProfile] = None
                if prev_backend_name == "llama.cpp" and self._llama_backend is not None:
                    if prev_llama_profile is not None and prev_llama_profile.model_id != target_version.model_id:
                        restore_llama_profile = prev_llama_profile
                    elif self._profile_catalog is not None:
                        fb_cand = self._profile_catalog.fallback_profile
                        if fb_cand.model_id != target_version.model_id:
                            restore_llama_profile = fb_cand
                        elif self._profile_catalog.production_profile.model_id != target_version.model_id:
                            restore_llama_profile = self._profile_catalog.production_profile

                if restore_llama_profile is not None and self._llama_backend is not None:
                    _emit(f"Memulihkan model stabil '{restore_llama_profile.display_name}'...")
                    self._llama_backend.apply_profile(restore_llama_profile)
                    self._active_backend_name = "llama.cpp"
                    restored_loaded = False
                    if was_loaded and load_now:
                        try:
                            self._llama_backend.load()
                            restored_loaded = self.is_model_loaded
                        except Exception as fb_exc:
                            logger.warning(
                                "Could not eagerly reload restored llama.cpp profile '%s': %s",
                                restore_llama_profile.model_id,
                                fb_exc,
                            )
                    return SwitchResult(
                        success=False,
                        active_model_id=self.active_model_id,
                        previous_model_id=prev_id,
                        fell_back=True,
                        loaded_now=restored_loaded,
                        message=(
                            f"Gagal memuat '{target_version.display_name}'. "
                            f"Dipulihkan ke '{restore_llama_profile.display_name}'."
                        ),
                        error=err_msg,
                        telemetry=fail_telemetry,
                    )

                # 3b. Restore explicit configured Transformers fallback or previous Transformers model
                if fb is not None and (fb.runtime_backend or "transformers").strip().lower() == "transformers":
                    self.configure_active_version(fb)
                    if was_loaded and load_now:
                        try:
                            self._transformers_backend.load()
                        except Exception as fb_exc:
                            logger.warning(
                                "Could not eagerly reload fallback model '%s': %s",
                                self.active_model_id,
                                fb_exc,
                            )
                    return SwitchResult(
                        success=False,
                        active_model_id=self.active_model_id,
                        previous_model_id=prev_id,
                        fell_back=True,
                        loaded_now=self.is_model_loaded,
                        message=(
                            f"Gagal memuat '{target_version.model_id}'. "
                            f"Kembali otomatis ke model stabil '{self.active_model_id}'."
                        ),
                        error=err_msg,
                        telemetry=fail_telemetry,
                    )

                if prev_backend_name == "transformers":
                    self._loader.configure_version(
                        registry_model_id=prev_transformers_spec[0],
                        base_model=prev_transformers_spec[1],
                        adapter_path=prev_transformers_spec[2],
                        adapter_sha256=prev_transformers_spec[3],
                    )
                    self._active_backend_name = "transformers"
                    if was_loaded and load_now:
                        try:
                            self._transformers_backend.load()
                        except Exception as fb_exc:
                            logger.warning(
                                "Could not eagerly reload previous model '%s': %s",
                                self.active_model_id,
                                fb_exc,
                            )
                    return SwitchResult(
                        success=False,
                        active_model_id=self.active_model_id,
                        previous_model_id=prev_id,
                        fell_back=True,
                        loaded_now=self.is_model_loaded,
                        message=(
                            f"Gagal memuat '{target_version.model_id}'. "
                            f"Kembali otomatis ke model stabil '{self.active_model_id}'."
                        ),
                        error=err_msg,
                        telemetry=fail_telemetry,
                    )

                # 3c. Restore raw previous llama_spec if no ModelProfileCatalog was attached
                if prev_backend_name == "llama.cpp" and prev_llama_spec is not None and self._llama_backend is not None:
                    self._llama_backend.configure_model(
                        model_id=prev_llama_spec[0],
                        base_model=prev_llama_spec[1],
                        model_path=prev_llama_spec[2],
                        quantization=prev_llama_spec[3],
                        model_sha256=prev_llama_spec[4],
                        context_length=prev_llama_spec[5],
                    )
                    self._active_backend_name = "llama.cpp"

                return SwitchResult(
                    success=False,
                    active_model_id=self.active_model_id,
                    previous_model_id=prev_id,
                    fell_back=False,
                    loaded_now=False,
                    message=f"Gagal memuat '{target_version.model_id}' pada backend llama.cpp.",
                    error=err_msg,
                    telemetry=fail_telemetry,
                )

    def switch_to_vision_profile(
        self,
        *,
        status_callback: Optional[Callable[[str], None]] = None,
        allow_fallback_to_qwen_vision: bool = True,
    ) -> SwitchResult:
        """Stop Text-Only runtime cleanly, check RAM/VRAM, and load Gemma Hybrid Vision (or Qwen Vision fallback)."""
        if self._profile_catalog is None:
            return SwitchResult(
                success=False,
                active_model_id=self.active_model_id,
                previous_model_id=self.active_model_id,
                fell_back=False,
                loaded_now=self.is_model_loaded,
                message="Katalog profil model tidak tersedia.",
                error="profile_catalog is None",
            )
        vision_prof = self._profile_catalog.vision_profile
        if vision_prof is None:
            return SwitchResult(
                success=False,
                active_model_id=self.active_model_id,
                previous_model_id=self.active_model_id,
                fell_back=False,
                loaded_now=self.is_model_loaded,
                message="Profil Vision tidak terdaftar.",
                error="no vision profile configured",
            )
        res = self.switch_model(
            vision_prof.to_model_version(active_status=True),
            fallback_version=self._profile_catalog.fallback_profile.to_model_version(active_status=True),
            load_now=True,
            status_callback=status_callback,
        )
        if not res.success and allow_fallback_to_qwen_vision:
            fb_prof = self._profile_catalog.fallback_profile
            if fb_prof.supports_vision and fb_prof.model_id != vision_prof.model_id:
                fb_res = self.switch_model(
                    fb_prof.to_model_version(active_status=True),
                    load_now=True,
                    status_callback=status_callback,
                )
                if fb_res.success:
                    return SwitchResult(
                        success=True,
                        active_model_id=fb_res.active_model_id,
                        previous_model_id=res.previous_model_id,
                        fell_back=True,
                        loaded_now=fb_res.loaded_now,
                        message=(
                            f"Gemma Hybrid Vision dilewati ({res.error or res.message}); "
                            f"aktif menggunakan {fb_prof.display_name} untuk analisis gambar."
                        ),
                        telemetry=fb_res.telemetry,
                    )
        return res

    def switch_to_primary_profile(
        self,
        *,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> SwitchResult:
        """Stop active model cleanly and return to the primary profile (Gemma Full-VRAM Text)."""
        if self._profile_catalog is None:
            return SwitchResult(
                success=False,
                active_model_id=self.active_model_id,
                previous_model_id=self.active_model_id,
                fell_back=False,
                loaded_now=self.is_model_loaded,
                message="Katalog profil model tidak tersedia.",
                error="profile_catalog is None",
            )
        primary_prof = self._profile_catalog.primary_profile
        return self.switch_model(
            primary_prof.to_model_version(active_status=True),
            fallback_version=self._profile_catalog.fallback_profile.to_model_version(active_status=True),
            load_now=True,
            status_callback=status_callback,
        )

    @property
    def memory_retriever(self) -> Optional[Any]:
        return self._memory_retriever

    @property
    def personal_fact_resolver(self) -> Optional[Any]:
        return self._fact_resolver

    @property
    def monitor(self) -> Optional[ModelMonitor]:
        return self._monitor

    @property
    def model_loader(self) -> ModelLoader:
        return self._loader

    @property
    def prompt_manager(self) -> PromptManager:
        return self._prompt_manager

    @property
    def safety_guard(self) -> SafetyGuard:
        return self._safety

    @property
    def max_new_tokens(self) -> int:
        return self._max_new_tokens

    @property
    def conversation_controller(self) -> ConversationDepthController:
        return self._conversation_controller

    def _load_identity(self, message: str) -> Optional[ActiveIdentity]:
        """Identity of the active speaker. Raises when no memory space is active."""
        manager = getattr(self._memory_retriever, "manager", None)
        return ActiveIdentity.load(manager, message) if hasattr(manager, "active_profile") else None

    def _asks_for_locked_address(self, message: str, identity: ActiveIdentity) -> bool:
        """A stored address is requested by somebody whose identity rests on a typed name."""
        from continual_learning.memory.memory_extractor import _EXPLICIT_SAVE_INTENT_RE
        from continual_learning.memory.memory_retriever import _EXPLICIT_ADDRESS_QUERY_RE

        return (
            not identity.speaker.permissions.sensitive_records
            and _EXPLICIT_ADDRESS_QUERY_RE.search(message) is not None
            and _EXPLICIT_SAVE_INTENT_RE.search(message) is None
            and bool(self._memory_retriever.manager.longitudinal.list_sensitive_records())
        )

    def reset_session_context(self) -> None:
        """Drop everything derived from the previous speaker before a new session starts.

        Raw history is owned by the chat panel and passed in per call, so the engine
        only holds the working state card, the rule cache, and the server's reusable
        prompt context.
        """
        self._conversation_state.reset()
        self._drop_prompt_cache = True
        manager = getattr(self._memory_retriever, "manager", None)
        if manager is not None and hasattr(manager, "interaction_rule_engine"):
            manager.interaction_rule_engine.invalidate_cache()

    def _read_user_preferences(self) -> dict[str, str]:
        """The active person's own preferences, and the names of the people they told about."""
        prefs: dict[str, str] = {}
        if self._memory_retriever is None or not hasattr(self._memory_retriever, "manager"):
            return prefs
        try:
            mgr = self._memory_retriever.manager
            for item in mgr.list_memories(category="preference", include_expired_sweep=False):
                prefs[item.memory_key.strip().lower()] = item.memory_value.strip()
            active_items = mgr.list_memories(category="profile", include_expired_sweep=False)
            for item in active_items:
                if item.memory_key == HOBBIES:
                    prefs[HOBBIES] = item.memory_value.strip()
            store = mgr.longitudinal
            pref_name = store.get_preferred_addressing_name()
            if pref_name:
                prefs["_preferred_name"] = pref_name
            prefs["preference.pronoun_style"] = store.get_pronoun_style()
            people = store.list_people(status="active", limit=30)
            if people:
                names = [name for person in people for name in person.all_names]
                prefs["_known_person_names"] = "|".join(dict.fromkeys(names))
        except Exception as exc:
            logger.debug("Could not read user conversation preferences safely: %s", exc)
        return prefs

    def _talked_before(self) -> bool:
        """Whether CASSANDRA knows the active person from earlier conversations."""
        if self._memory_retriever is None or not hasattr(self._memory_retriever, "manager"):
            return False
        try:
            mgr = self._memory_retriever.manager
            store = mgr.longitudinal
            return bool(
                store.list_people(status="active", limit=1)
                or mgr.list_memories(include_expired_sweep=False, limit=1)
                or store.list_episodes(status="non_deleted", limit=1)
                or store.list_threads(status="all", limit=1)
                or (
                    mgr.persistence_allowed()
                    and mgr.profiles.interaction_counts(mgr.active_profile.profile_id)[0] > 0
                )
            )
        except Exception as exc:
            logger.debug("Could not read earlier conversations safely: %s", exc)
            return False

    def _decide_conversation_strategy(
        self,
        cleaned_message: str,
        *,
        history: Optional[Sequence[dict[str, str]]],
        retrieved_memories: Optional[Sequence[Any]] = None,
        may_ask: bool = True,
        talked_before: Optional[bool] = None,
    ) -> ConversationStrategy:
        return self._conversation_controller.decide(
            cleaned_message,
            history=history,
            user_preferences=self._read_user_preferences(),
            has_known_user_history=self._talked_before() if talked_before is None else talked_before,
            retrieved_memories=retrieved_memories,
            may_ask=may_ask,
        )

    # ------------------------------------------------------------------
    # People the user tells about
    # ------------------------------------------------------------------

    def _learn_about_people(
        self,
        message: str,
        *,
        history: Optional[Sequence[dict[str, str]]],
        request_id: str,
        keep: bool,
    ) -> PeopleTold:
        """Take in what the message says about people before it is answered."""
        self._learned_from = None
        manager = getattr(self._memory_retriever, "manager", None)
        if manager is None:
            return PeopleTold()
        started_at = datetime.now(timezone.utc).isoformat()
        try:
            from continual_learning.memory.memory_extractor import MemoryExtractor

            told = MemoryExtractor(manager).learn_people(
                message,
                source_request_id=request_id,
                recent_user_messages=_recent_user_messages(history),
                keep=keep,
            )
        except Exception as exc:
            logger.warning("People in the message were not read: %s", type(exc).__name__)
            return PeopleTold()
        if (told.person_ids or told.learned_ids) and keep:
            self._learned_from = (request_id, started_at)
        return told

    def take_back_unanswered(self) -> None:
        """Undo what the last message told about people, because it never got a reply.

        The chat drops such a message too: somebody else may have typed it, or it is sent again.
        """
        learned, self._learned_from = self._learned_from, None
        if learned is not None and self._memory_retriever is not None:
            request_id, started_at = learned
            self._memory_retriever.manager.retract_turn(request_id, since=started_at)

    def _people_in_talk(
        self, told: PeopleTold, resolved_people: Sequence[Any]
    ) -> tuple[list[PersonBrief], list[PersonBrief]]:
        """Whom the reply is about, and who else it may name, with what is known about them."""
        manager = getattr(self._memory_retriever, "manager", None)
        if manager is None:
            return list(told.people), []
        try:
            from continual_learning.memory.person_extractor import brief_of

            known = {
                p.person_id: brief_of(p) for p in manager.longitudinal.list_people(status="active", limit=50)
            }
        except Exception as exc:
            logger.debug("Known people not read: %s", type(exc).__name__)
            return list(told.people), []
        meant = list(told.people)
        if not meant:
            ids = [getattr(p, "person_id", None) for p in resolved_people]
            ids = ids or [self._conversation_state.active_third_party_id]
            meant = [known[i] for i in ids if i in known]
        meant_ids = {p.person_id for p in meant}
        return meant, [p for i, p in known.items() if i not in meant_ids]

    def _build_perspective_context(
        self,
        *,
        identity: Optional[ActiveIdentity],
        resolved_people: Sequence[Any],
        enriched_slots: Sequence[Any],
        subject_scope: str,
        user_message: str,
    ) -> PerspectiveContext:
        """Build speaker- and subject-grounded context for perspective consistency validation.

        Strictly read-only; never exposes owner data into non-owner prompts (only supplies
        ground-truth owner markers internally so the validator can detect accidental leakage).
        """
        speaker_role = "owner"
        speaker_name = ""
        speaker_aliases: list[str] = []
        owner_name = ""
        owner_full_name = ""
        if identity is not None:
            speaker_role = getattr(getattr(identity.speaker, "role", None), "value", "owner") or "owner"
            speaker_name = str(getattr(identity.speaker, "name", "") or "").strip()
            if getattr(identity, "profile", None) is not None:
                speaker_aliases.extend(str(n) for n in getattr(identity.profile, "known_names", ()) if n)
            if getattr(identity, "owner", None) is not None:
                owner_name = str(
                    getattr(identity.owner, "preferred_name", None)
                    or getattr(identity.owner, "display_name", None)
                    or ""
                ).strip()
                owner_full_name = str(getattr(identity.owner, "full_name", None) or "").strip()

        owner_facts: list[str] = []
        for s in enriched_slots or ():
            dv = getattr(s, "deterministic_value", None)
            if dv and getattr(s, "subject", "DEVICE_OWNER") == "DEVICE_OWNER":
                owner_facts.append(str(dv))

        mgr = getattr(self._memory_retriever, "manager", None)
        if mgr is not None:
            try:
                if speaker_role == "owner":
                    for item in mgr.list_memories(status="active", include_expired_sweep=False, limit=60):
                        val = str(getattr(item, "memory_value", "") or "").strip()
                        key = str(getattr(item, "memory_key", "") or "").strip()
                        if val:
                            owner_facts.append(val)
                            if key == "profile.full_name" and not owner_full_name:
                                owner_full_name = val
                            elif key in ("profile.preferred_name", "profile.name") and not owner_name:
                                owner_name = val
                elif identity is not None and getattr(identity, "owner", None) is not None:
                    # Read owner profile markers strictly for outbound non-owner leak detection
                    owner_pid = getattr(identity.owner, "profile_id", None)
                    pctx = getattr(mgr, "profile_context", None)
                    if owner_pid and pctx is not None and hasattr(pctx, "bound"):
                        try:
                            with pctx.bound(owner_pid):
                                for item in mgr.list_memories(status="active", include_expired_sweep=False, limit=40):
                                    val = str(getattr(item, "memory_value", "") or "").strip()
                                    key = str(getattr(item, "memory_key", "") or "").strip()
                                    if val:
                                        owner_facts.append(val)
                                        if key == "profile.full_name" and not owner_full_name:
                                            owner_full_name = val
                        except Exception:
                            pass
            except Exception:
                pass

        tp_names: list[str] = []
        tp_facts: list[str] = []
        for person in resolved_people or ():
            for nm in getattr(person, "all_names", ()) or ():
                if nm and nm not in tp_names:
                    tp_names.append(str(nm))
            for sf in getattr(person, "structured_facts", ()) or ():
                if isinstance(sf, dict):
                    fv = str(sf.get("fact_value") or sf.get("text") or "").strip()
                    if fv and fv not in tp_facts:
                        tp_facts.append(fv)

        return PerspectiveContext(
            assistant_name="CASSANDRA",
            speaker_role=speaker_role,
            speaker_name=speaker_name,
            speaker_aliases=tuple(dict.fromkeys(speaker_aliases)),
            owner_name=owner_name,
            owner_full_name=owner_full_name,
            owner_fact_values=tuple(dict.fromkeys(owner_facts)),
            third_party_names=tuple(dict.fromkeys(tp_names)),
            third_party_fact_values=tuple(dict.fromkeys(tp_facts)),
            subject_scope=subject_scope or "",
            user_message=user_message,
        )

    def _check_reply(
        self,
        raw_text: str,
        *,
        strategy: ConversationStrategy,
        user_message: str,
        resolved_people: Sequence[Any],
        people: tuple[Sequence[PersonBrief], Sequence[PersonBrief]],
        history: Optional[Sequence[dict[str, str]]],
        max_questions_override: Optional[int] = None,
    ) -> str:
        """The model's text after the checks that need no model.

        Empty when it only asked about people for things the user told already.
        """
        text = sanitize_first_meeting_claims(
            PromptManager.strip_markdown_markers(PromptManager.strip_residual_think_tags(raw_text)),
            is_first_meeting=strategy.is_first_meeting,
        )
        meant, others = people
        said = [user_message, *_recent_user_messages(history)]
        text = spell_names(text, meant, said="\n".join([*said, *(n for p in others for n in p.names)]))
        text = drop_answered_questions(text, meant, others)
        preserve_reflective = bool(
            strategy.conversation_level == ConversationLevel.REFLECTIVE
            or strategy.question_strategy in (
                QuestionStrategy.CLARIFY_LISTEN_OR_SOLVE,
                QuestionStrategy.MEANINGFUL_REFLECTIVE,
                QuestionStrategy.DEEP_INVITE_CORRECTION,
            )
        )
        text = strip_generic_closing_questions(text, preserve_reflective=preserve_reflective)
        effective_max_q = (
            max(0, int(max_questions_override))
            if max_questions_override is not None
            else strategy.max_questions
        )
        return sanitize_assistant_experience_hallucinations(
            enforce_singular_person_reference(
                enforce_question_budget(text, max_questions=effective_max_q),
                resolved_people=resolved_people,
                user_message=user_message,
            )
        )

    def generate_reply(
        self,
        user_message: str,
        history: Optional[Sequence[dict[str, str]]] = None,
        status_callback: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        max_new_tokens: Optional[int] = None,
        seed: Optional[int] = None,
        may_ask: bool = True,
        keep_message: bool = True,
        image_paths: Optional[Sequence[str]] = None,
    ) -> InferenceResult:
        """Generate a safe local conversational response in Indonesian.

        ``may_ask=False`` keeps the reply free of questions, for when the app asks one next.
        With ``keep_message=False`` nothing is stored from the message ("jangan bilang Aris").
        Must be called from a background thread (never directly on the Qt GUI thread).
        """
        cleaned_message = (user_message or "").strip()
        if not cleaned_message:
            raise ValueError("Pesan tidak boleh kosong.")

        if cancel_event is not None and cancel_event.is_set():
            raise InferenceCancelledError("Permintaan dibatalkan.")

        identity = self._load_identity(cleaned_message)
        start_ts = time.perf_counter()
        request_id = str(uuid.uuid4())
        active_model_id = self.active_model_id
        adapter_sha256 = self.active_backend.adapter_sha256
        runtime_backend = self.active_backend_name
        runtime_version = self.active_backend.runtime_version
        model_sha256 = self.active_backend.model_sha256

        def _safe_log(
            *,
            status: str,
            latency_ms: float,
            device: str,
            input_tokens: int = 0,
            output_tokens: int = 0,
            tokens_per_second: Optional[float] = None,
            peak_vram_mb: Optional[float] = None,
            error_type: Optional[str] = None,
            torch_mod: Any = None,
            log_model_id: Optional[str] = None,
            log_backend: Optional[str] = None,
            log_runtime_version: Optional[str] = None,
            log_model_sha256: Optional[str] = None,
            log_request_id: Optional[str] = None,
        ) -> None:
            if self._monitor is None:
                return
            self._monitor.log_inference(
                request_id=log_request_id or request_id,
                model_id=log_model_id or active_model_id,
                adapter_sha256=adapter_sha256,
                prompt_version=PROMPT_VERSION,
                safety_policy_version=SAFETY_POLICY_VERSION,
                device=device,
                inference_status=status,
                latency_ms=latency_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                tokens_per_second=tokens_per_second,
                peak_vram_mb=peak_vram_mb,
                error_type=error_type,
                runtime_backend=log_backend or runtime_backend,
                runtime_version=(
                    log_runtime_version
                    if log_runtime_version is not None
                    else runtime_version
                ),
                model_sha256=(
                    log_model_sha256 if log_model_sha256 is not None else model_sha256
                ),
                torch_module=torch_mod,
            )

        # 1. Pre-generation safety screening (outside model weights)
        assessment = self._safety.assess_user_input(cleaned_message)
        if (
            assessment.action
            in (SafetyAction.CRISIS_INTERVENTION, SafetyAction.BLOCK_AND_REDIRECT)
            and assessment.override_response
        ):
            elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
            logger.info(
                "Inference intercepted by safety layer (req=%s, risk=%s, action=%s, latency=%.1f ms)",
                request_id[:8],
                assessment.risk_level.value,
                assessment.action.value,
                elapsed_ms,
            )
            _safe_log(
                status="safety_intercepted",
                latency_ms=elapsed_ms,
                device="safety_local",
            )
            return InferenceResult(
                response_text=assessment.override_response,
                latency_ms=round(elapsed_ms, 2),
                prompt_tokens=0,
                generated_tokens=0,
                peak_vram_mb=None,
                used_model=False,
                safety_action=assessment.action,
                risk_level=assessment.risk_level,
                thinking_disabled=True,
                model_id=active_model_id,
                device=self.active_backend.device,
                dtype=self.active_backend.dtype_name,
                post_safety_override=False,
                request_id=request_id,
                adapter_sha256=adapter_sha256,
                tokens_per_second=None,
                resolution_source="safety_layer",
                runtime_backend=runtime_backend,
                runtime_version=runtime_version,
                model_sha256=model_sha256,
            )

        def _local_result(text: str, source: str) -> InferenceResult:
            elapsed = (time.perf_counter() - start_ts) * 1000.0
            _safe_log(status="success", latency_ms=elapsed, device=source)
            return InferenceResult(
                response_text=text,
                latency_ms=round(elapsed, 2),
                prompt_tokens=0,
                generated_tokens=0,
                peak_vram_mb=None,
                used_model=False,
                safety_action=assessment.action,
                risk_level=assessment.risk_level,
                thinking_disabled=True,
                model_id=active_model_id,
                device=source,
                dtype=self.active_backend.dtype_name,
                request_id=request_id,
                adapter_sha256=adapter_sha256,
                resolution_source=source,
                runtime_backend=runtime_backend,
                runtime_version=runtime_version,
                model_sha256=model_sha256,
            )

        # 1.2 Limits of the active speaker, answered without the model: it cannot see other
        # people's conversations and would rather guess than say so
        if identity is not None:
            manager = self._memory_retriever.manager
            other = find_asked_about_person(cleaned_message, manager)
            if other is not None:
                return _local_result(
                    other_person_privacy_reply(
                        other, identity.speaker, identity.owner.preferred_name
                    ),
                    "speaker_privacy",
                )
            if self._asks_for_locked_address(cleaned_message, identity):
                return _local_result(sensitive_data_reply(identity.speaker), "speaker_privacy")

        # 1.3 What the message says about people is stored before the reply, so that the model
        # knows it and does not ask for it again
        talked_before = self._talked_before()
        told = self._learn_about_people(
            cleaned_message, history=history, request_id=request_id, keep=keep_message
        )
        may_ask = may_ask and not told.needs_no_question

        # 1.5 Deterministic personal fact lookup from verified local SQLite memories
        if self._fact_resolver is not None:
            det_strategy = self._decide_conversation_strategy(
                cleaned_message, history=history, may_ask=may_ask, talked_before=talked_before
            )
            det_override = (det_strategy.explicit_user_override or "").lower()
            skip_det_for_expansion = bool(
                det_override == "detailed"
                or det_override.startswith("explanatory_persona")
                or det_strategy.response_scope
                in (ResponseScope.ANALYSIS, ResponseScope.ACTION_PLANNING, ResponseScope.EXPLANATION)
            )
            resolution = None
            if not skip_det_for_expansion:
                try:
                    resolution = self._fact_resolver.resolve(
                        cleaned_message, request_id=request_id
                    )
                except Exception as exc:
                    logger.warning(
                        "PersonalFactResolver skipped safely (%s): %s",
                        type(exc).__name__,
                        exc,
                    )
                    resolution = None

            if (
                resolution is not None
                and resolution.status == "unknown"
                and identity is not None
                and not identity.profile.persists_memory
            ):
                # Nothing is ever stored for this speaker; the session history may know.
                resolution = None

            if resolution is not None and resolution.matched:
                elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
                logger.info(
                    "Personal fact resolved deterministically | req=%s intent=%s status=%s mem_hits=%d latency=%.1f ms",
                    request_id[:8],
                    resolution.intent.value if resolution.intent else "none",
                    resolution.status,
                    len(resolution.memory_ids),
                    elapsed_ms,
                )
                # Record local-only diagnostic trace for deterministic personal fact lookup
                if self._memory_retriever is not None and hasattr(
                    self._memory_retriever, "record_diagnostic_trace"
                ):
                    try:
                        from continual_learning.memory.context_assembler import (
                            CandidateRecord,
                            QueryScope,
                            RetrievalDiagnosticTrace,
                            SensitiveFilterDecision,
                            make_trace_id,
                            utc_now_iso,
                        )

                        owner_nm = getattr(
                            self._memory_retriever.manager.active_profile, "preferred_name", ""
                        )
                        subj_lbl = f"DEVICE_OWNER ({owner_nm})" if owner_nm else "DEVICE_OWNER"
                        sel_cands = tuple(
                            CandidateRecord(
                                source_type="memory_item",
                                record_id=mid,
                                subject=subj_lbl,
                                fact_key=(
                                    resolution.target_keys[idx]
                                    if idx < len(resolution.target_keys)
                                    else (resolution.target_keys[0] if resolution.target_keys else "personal_fact")
                                ),
                                summary=(
                                    resolution.resolved_values[idx]
                                    if idx < len(resolution.resolved_values)
                                    else ""
                                ),
                                score=1.0,
                            )
                            for idx, mid in enumerate(resolution.memory_ids)
                        )
                        det_words = len(re.findall(r"[A-Za-z0-9']+", resolution.response_text or ""))
                        self._memory_retriever.record_diagnostic_trace(
                            RetrievalDiagnosticTrace(
                                trace_id=make_trace_id(),
                                request_id=request_id,
                                timestamp_utc=utc_now_iso(),
                                original_query=cleaned_message,
                                detected_intent=(
                                    resolution.intent.value if resolution.intent else "personal_fact_lookup"
                                ),
                                query_scope=QueryScope.SPECIFIC_ATTRIBUTE.value,
                                resolved_subject=subj_lbl,
                                requested_fact_keys=tuple(resolution.target_keys),
                                requested_categories=(),
                                retrieved_candidates=sel_cands,
                                selected_facts=sel_cands,
                                rejected_facts=(),
                                sensitive_filter_decision=SensitiveFilterDecision(
                                    evaluated_count=0,
                                    blocked_count=0,
                                    allowed_domains=(),
                                    blocked_domains=(),
                                    summary="Deterministic personal fact lookup (exact key match only)",
                                ),
                                tokens_before_filtering=0,
                                tokens_after_filtering=0,
                                missing_requested_fact=(resolution.status == "unknown"),
                                resolution_path="personal_fact_resolver",
                                subject_scope="DEVICE_OWNER",
                                detected_conversation_depth=det_strategy.conversation_level.value,
                                detected_response_scope=det_strategy.response_scope.value,
                                selected_response_length=det_strategy.response_length.value,
                                explicit_user_override=det_strategy.explicit_user_override,
                                response_budget=(
                                    det_strategy.response_budget.summary
                                    if det_strategy.response_budget is not None
                                    else ""
                                ),
                                actual_response_length=det_words,
                                question_budget=0,
                                final_response=resolution.response_text,
                            )
                        )
                    except Exception:
                        pass
                _safe_log(
                    status="success",
                    latency_ms=elapsed_ms,
                    device="memory_local",
                )
                return InferenceResult(
                    response_text=resolution.response_text,
                    latency_ms=round(elapsed_ms, 2),
                    prompt_tokens=0,
                    generated_tokens=0,
                    peak_vram_mb=None,
                    used_model=False,
                    safety_action=assessment.action,
                    risk_level=assessment.risk_level,
                    thinking_disabled=True,
                    model_id=active_model_id,
                    device="memory_local",
                    dtype=self.active_backend.dtype_name,
                    post_safety_override=False,
                    request_id=request_id,
                    adapter_sha256=adapter_sha256,
                    tokens_per_second=None,
                    retrieved_memory_ids=resolution.memory_ids,
                    resolution_source="personal_memory",
                    runtime_backend=runtime_backend,
                    runtime_version=runtime_version,
                    model_sha256=model_sha256,
                    conversation_level=det_strategy.conversation_level.value,
                    response_length_mode=det_strategy.response_length.value,
                    interaction_style=det_strategy.interaction_style.value,
                    question_strategy=det_strategy.question_strategy.value,
                    response_scope=det_strategy.response_scope.value,
                    explicit_user_override=det_strategy.explicit_user_override,
                    people_learned=len(told.learned_ids or told.person_ids) if keep_message else 0,
                    rag_route="personal_only",
                    rag_used_external_web=False,
                    response_depth=ResponseDepthTier.QUICK.value,
                    deliberate_telemetry=DeliberateTurnTelemetry(
                        response_depth=ResponseDepthTier.QUICK.value,
                        detected_intent_count=1,
                        required_answer_slots=(
                            resolution.intent.value if resolution.intent else "personal_fact_lookup",
                        ),
                        retrieval_operations=("personal_fact_resolver",),
                        tool_rounds=0,
                        validation_passed=True,
                        validation_missing_slots=(),
                        revision_count=0,
                        total_preparation_time_ms=round(elapsed_ms, 2),
                        thinking_enabled_for_turn=False,
                        date_calculation_used=(
                            resolution.intent is not None
                            and resolution.intent.value in ("age_calculation", "next_birthday_lookup", "birth_date_lookup")
                        ),
                        phases_executed=("Memahami permintaan", "Mengumpulkan konteks", "Menjawab"),
                    ).to_dict(),
                    rag_diagnostics={
                        "route": "personal_only",
                        "knowledge_mode": "PERSONAL_ONLY",
                        "knowledge_intent": "personal_owner_recall",
                        "source_classes": ["PERSONAL_MEMORY"],
                        "evidence_found": resolution.status == "resolved",
                        "used_external_web": False,
                        "memory_retrieval_trace": {
                            "request_id": request_id,
                            "active_profile_id": (
                                getattr(
                                    getattr(getattr(self._memory_retriever, "manager", None), "active_profile", None),
                                    "profile_id",
                                    None,
                                )
                                if self._memory_retriever is not None
                                else None
                            ),
                            "authorized_scope": (
                                identity.speaker.role.value
                                if (identity is not None and getattr(identity, "speaker", None))
                                else "owner"
                            ),
                            "retrieval_executed": True,
                            "resolution_path": "personal_fact_resolver",
                            "detected_intent": resolution.intent.value if resolution.intent else "personal_fact_lookup",
                            "query_scope": "specific_attribute",
                            "subject_scope": "DEVICE_OWNER",
                            "candidate_count": len(resolution.memory_ids),
                            "selected_fact_ids": list(resolution.memory_ids),
                            "selected_fact_keys": list(resolution.target_keys),
                            "selected_subject_ids": [
                                str(
                                    getattr(
                                        getattr(self._memory_retriever, "manager", None),
                                        "active_profile_id",
                                        "owner",
                                    )
                                    or "owner"
                                )
                            ],
                            "source_classes": ["PERSONAL_MEMORY"],
                            "missing_requested_fact": resolution.status == "unknown",
                            "context_included": resolution.status == "resolved",
                            "prompt_included": False,
                            "exclusion_reasons": ["fact_not_stored"] if resolution.status == "unknown" else [],
                        },
                    },
                )

        # 1b. Priority 2 & 3 (M5.3.4 / M5.3.5): Persistent InteractionRuleEngine (Pre-Inference)
        # Priority order: Safety (1) -> Explicit current rule command (2) -> Matching fixed_response rule (3)
        if self._memory_retriever is not None:
            try:
                from continual_learning.memory.interaction_rules import (
                    RULE_CREATE_LIFECYCLE,
                    RULE_DELETE_LIFECYCLE,
                    extract_interaction_rule_command,
                    extract_interaction_rule_delete_command,
                )
                from continual_learning.memory.memory_manager import MemoryPolicyRejectedError

                rule_engine = self._memory_retriever.manager.interaction_rule_engine
                rule_store = rule_engine.store
                create_cmd = extract_interaction_rule_command(cleaned_message)
                delete_cmd = extract_interaction_rule_delete_command(cleaned_message)

                if (
                    create_cmd is not None
                    and identity is not None
                    and not identity.profile.persists_memory
                ):
                    return _local_result(
                        "Aturan balasan tidak bisa kusimpan, karena "
                        + (
                            "isi obrolan ini tidak disimpan."
                            if not identity.profile.has_memory_space
                            else "pemilik perangkat menonaktifkan memori untukmu."
                        ),
                        "interaction_rule_unavailable",
                    )

                if create_cmd is not None:
                    trig, resp = create_cmd
                    try:
                        saved_rule = rule_store.save_rule(
                            trigger_text=trig,
                            response_text=resp,
                            rule_type="phrase_response",
                            trigger_mode="exact",
                            action_type="fixed_response",
                            source_provenance="explicit_user_instruction",
                            source_request_id=request_id,
                        )
                        rule_engine.ensure_consistent()
                    except MemoryPolicyRejectedError as exc:
                        rule_engine.record_persistence_error("validation_failed", str(exc))
                        self._memory_retriever.manager.record_write_event(
                            state="policy_rejected",
                            intent_type="interaction_rule_save",
                            target_type="interaction_rule",
                            source_request_id=request_id,
                            topic="phrase_response",
                            state_history=["received", "extracting", "validation_failed"],
                            reason_code=exc.reason_code,
                            reason_detail=exc.detail,
                        )
                        raise
                    except Exception as exc:
                        rule_engine.record_persistence_error(
                            "persistence_failed", f"{type(exc).__name__}: {exc}"
                        )
                        self._memory_retriever.manager.record_write_event(
                            state="persistence_failed",
                            intent_type="interaction_rule_save",
                            target_type="interaction_rule",
                            source_request_id=request_id,
                            topic="phrase_response",
                            state_history=["received", "extracting", "validated", "saving", "persistence_failed"],
                            reason_code="persistence_failed",
                            reason_detail=f"{type(exc).__name__}: {exc}",
                        )
                        raise

                    self._memory_retriever.manager.record_write_event(
                        state="committed",
                        intent_type="interaction_rule_save",
                        target_type="interaction_rule",
                        source_request_id=request_id,
                        target_id=saved_rule.rule_id,
                        topic=saved_rule.rule_type,
                        state_history=list(RULE_CREATE_LIFECYCLE),
                        reason_code="rule_committed_and_loaded",
                        reason_detail="Aturan interaksi persisten tersimpan di SQLite dan dimuat ke runtime.",
                    )
                    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
                    _safe_log(
                        status="success",
                        latency_ms=elapsed_ms,
                        device="rule_local",
                    )
                    return InferenceResult(
                        response_text=(
                            f"Siap, aturan tersimpan permanen: setiap kamu kirim \"{saved_rule.trigger_text}\", "
                            f"aku akan menjawab persis \"{saved_rule.response_text}\"."
                        ),
                        latency_ms=round(elapsed_ms, 2),
                        prompt_tokens=0,
                        generated_tokens=0,
                        peak_vram_mb=None,
                        used_model=False,
                        safety_action=assessment.action,
                        risk_level=assessment.risk_level,
                        thinking_disabled=True,
                        model_id=active_model_id,
                        device="rule_local",
                        dtype=self.active_backend.dtype_name,
                        post_safety_override=False,
                        request_id=request_id,
                        adapter_sha256=adapter_sha256,
                        tokens_per_second=None,
                        resolution_source="interaction_rule_saved",
                        runtime_backend=runtime_backend,
                        runtime_version=runtime_version,
                        model_sha256=model_sha256,
                    )

                if delete_cmd is not None:
                    removed = rule_store.delete_rule_by_trigger(
                        delete_cmd, source_request_id=request_id
                    )
                    rule_engine.ensure_consistent()
                    self._memory_retriever.manager.record_write_event(
                        state="committed" if removed > 0 else "cancelled",
                        intent_type="interaction_rule_delete",
                        target_type="interaction_rule",
                        source_request_id=request_id,
                        topic="phrase_response",
                        state_history=(
                            list(RULE_DELETE_LIFECYCLE)
                            if removed > 0
                            else ["delete_requested", "cancelled"]
                        ),
                        reason_code="deletion_confirmed" if removed > 0 else "not_found",
                        reason_detail=(
                            "Aturan interaksi dihapus dari SQLite dan cache runtime diperbarui."
                            if removed > 0
                            else "Aturan tidak ditemukan."
                        ),
                    )
                    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
                    _safe_log(
                        status="success",
                        latency_ms=elapsed_ms,
                        device="rule_local",
                    )
                    msg = (
                        f"Aturan untuk \"{delete_cmd}\" sudah dihapus."
                        if removed > 0
                        else f"Tidak ditemukan aturan aktif untuk \"{delete_cmd}\"."
                    )
                    return InferenceResult(
                        response_text=msg,
                        latency_ms=round(elapsed_ms, 2),
                        prompt_tokens=0,
                        generated_tokens=0,
                        peak_vram_mb=None,
                        used_model=False,
                        safety_action=assessment.action,
                        risk_level=assessment.risk_level,
                        thinking_disabled=True,
                        model_id=active_model_id,
                        device="rule_local",
                        dtype=self.active_backend.dtype_name,
                        post_safety_override=False,
                        request_id=request_id,
                        adapter_sha256=adapter_sha256,
                        tokens_per_second=None,
                        resolution_source="interaction_rule_deleted",
                        runtime_backend=runtime_backend,
                        runtime_version=runtime_version,
                        model_sha256=model_sha256,
                    )

                rule_eval = rule_engine.evaluate(cleaned_message, request_id=request_id)
                if rule_eval.matched and rule_eval.response_text is not None:
                    # Deterministic fixed_response execution: bypass LLM completely,
                    # return EXACT response_text with zero intro/paraphrase/commentary.
                    elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
                    _safe_log(
                        status="success",
                        latency_ms=elapsed_ms,
                        device="rule_local",
                    )
                    return InferenceResult(
                        response_text=rule_eval.response_text,
                        latency_ms=round(elapsed_ms, 2),
                        prompt_tokens=0,
                        generated_tokens=0,
                        peak_vram_mb=None,
                        used_model=False,
                        safety_action=assessment.action,
                        risk_level=assessment.risk_level,
                        thinking_disabled=True,
                        model_id=active_model_id,
                        device="rule_local",
                        dtype=self.active_backend.dtype_name,
                        post_safety_override=False,
                        request_id=request_id,
                        adapter_sha256=adapter_sha256,
                        tokens_per_second=None,
                        resolution_source="interaction_rule",
                        runtime_backend=runtime_backend,
                        runtime_version=runtime_version,
                        model_sha256=model_sha256,
                    )
            except Exception as exc:
                logger.warning("Interaction rule check skipped safely: %s", exc)

        # 2. Acquire exclusive model lock so no concurrent GPU generation occurs
        with self._inference_lock:
            active_model_id = self.active_model_id
            adapter_sha256 = self.active_backend.adapter_sha256
            runtime_backend = self.active_backend_name
            runtime_version = self.active_backend.runtime_version
            model_sha256 = self.active_backend.model_sha256

            if cancel_event is not None and cancel_event.is_set():
                _safe_log(
                    status="cancelled",
                    latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    device=self.active_backend.device,
                    error_type="InferenceCancelledError",
                )
                raise InferenceCancelledError("Permintaan dibatalkan.")

            # 2a. llama.cpp backend path (Qwen3.5-4B Q4_K_M + optional policy-gated tools)
            if self._active_backend_name == "llama.cpp" and self._llama_backend is not None:
                llama_result = self._run_llama_cpp_locked(
                    cleaned_message=cleaned_message,
                    history=history,
                    assessment=assessment,
                    request_id=request_id,
                    start_ts=start_ts,
                    status_callback=status_callback,
                    cancel_event=cancel_event,
                    max_new_tokens=max_new_tokens,
                    safe_log=_safe_log,
                    seed=seed,
                    identity=identity,
                    may_ask=may_ask,
                    told=told,
                    talked_before=talked_before,
                    keep_message=keep_message,
                    image_paths=image_paths,
                )
                if llama_result is not None:
                    return llama_result
                # Automatic fallback switched active backend to Transformers -> refresh metadata
                active_model_id = self.active_model_id
                adapter_sha256 = self.active_backend.adapter_sha256
                runtime_backend = self.active_backend_name
                runtime_version = self.active_backend.runtime_version
                model_sha256 = self.active_backend.model_sha256

            # Ensure llama-server is not running concurrently before loading Transformers
            if self._llama_backend is not None and (
                self._llama_backend.is_loaded
                or self._llama_backend.server_manager.is_process_alive
            ):
                self._llama_backend.unload()

            if not self._loader.is_loaded and status_callback is not None:
                status_callback(f"Memuat model lokal {active_model_id}...")

            try:
                model, tokenizer = self._loader.load()
            except (
                CudaUnavailableError,
                ModelOOMError,
                AdapterLoadError,
                ModelLoaderError,
            ) as exc:
                _safe_log(
                    status="error",
                    latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    device=self._loader.device,
                    error_type=type(exc).__name__,
                )
                raise

            if cancel_event is not None and cancel_event.is_set():
                _safe_log(
                    status="cancelled",
                    latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    device=self._loader.device,
                    error_type="InferenceCancelledError",
                )
                raise InferenceCancelledError("Permintaan dibatalkan.")

            if status_callback is not None:
                status_callback("CASSANDRA sedang menyusun respons...")

            # 3. Determine adaptive conversation strategy (M5.1) & retrieve relevant personal memories
            strategy = self._decide_conversation_strategy(
                cleaned_message, history=history, may_ask=may_ask, talked_before=talked_before
            )
            memory_context_block: Optional[str] = None
            retrieved_memory_ids: tuple[str, ...] = ()
            resolved_people_for_turn: Sequence[Any] = ()
            if self._memory_retriever is not None and strategy.memory_relevance_allowed:
                try:
                    retrieval = self._memory_retriever.retrieve(
                        cleaned_message,
                        request_id=request_id,
                        max_context_tokens=self._max_memory_context_tokens,
                        tokenizer=tokenizer,
                        history=history,
                        **({"people_told": told.person_ids} if told.person_ids else {}),
                    )
                    if retrieval.context_block:
                        memory_context_block = retrieval.context_block
                        retrieved_memory_ids = retrieval.memory_ids
                    resolved_people_for_turn = getattr(retrieval, "resolved_people", ())
                except Exception as exc:
                    logger.warning(
                        "Personal memory retrieval skipped safely (%s): %s",
                        type(exc).__name__,
                        exc,
                    )

            # 4. Build bounded Qwen3.5 non-thinking Indonesian prompt with ACI strategy & working state card
            tx_sync_batch: Optional[Any] = None
            tx_is_explicit_save = False
            tx_save_guidance = ""
            if keep_message and self._memory_retriever is not None:
                tx_sync_batch, tx_is_explicit_save, tx_save_guidance = (
                    self._run_sync_explicit_memory_commit(
                        cleaned_message=cleaned_message,
                        history=history,
                        request_id=request_id,
                    )
                )
            allow_state_card = bool(
                strategy.memory_relevance_allowed
                or strategy.user_need.value == "correct_assistant"
            )
            conv_context_card, _state_ambig = self._sync_conversation_state_card(
                history=history,
                cleaned_message=cleaned_message,
                resolved_people=resolved_people_for_turn,
                allow_card=allow_state_card,
                active_speaker=identity.speaker.name if identity else None,
            )
            people_in_talk = self._people_in_talk(told, resolved_people_for_turn)
            effective_mem_tokens = (
                max(self._max_memory_context_tokens, 500)
                if (resolved_people_for_turn or (memory_context_block and "CONFIRMED_USER_FACTS:" in memory_context_block))
                else self._max_memory_context_tokens
            )
            built = self._prompt_manager.build_prompt(
                user_message=cleaned_message,
                history=history,
                tokenizer=tokenizer,
                extra_safety_note=assessment.extra_system_instruction,
                memory_context=memory_context_block,
                max_memory_tokens=effective_mem_tokens,
                conversation_guidance="\n".join(
                    filter(None, (strategy.instruction_block, people_guidance(told), tx_save_guidance))
                ),
                conversation_context=conv_context_card or None,
                identity_block=identity.prompt_block if identity else None,
                reply_language=strategy.reply_language,
            )

            torch_module = self._loader._get_torch()
            effective_max_new = (
                max(16, int(max_new_tokens))
                if max_new_tokens is not None
                else strategy.max_new_tokens
            )
            prompt_token_count = 0

            # Guard against critically low memory before allocating generation tensors
            mem_pre = measure_memory_snapshot(
                torch_module=torch_module, allow_import=False
            )
            if (
                mem_pre.vram_free_mb is not None
                and mem_pre.vram_free_mb < self._critical_min_free_vram_mb
            ):
                err_msg = (
                    f"Memori GPU (VRAM) sangat rendah ({mem_pre.vram_free_mb:.0f} MiB bebas). "
                    "Inferensi ditunda sementara agar aplikasi tetap stabil."
                )
                _safe_log(
                    status="error",
                    latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    device=self._loader.device,
                    error_type="InferenceOOMError",
                    torch_mod=torch_module,
                )
                raise InferenceOOMError(err_msg)
            if (
                mem_pre.ram_available_mb is not None
                and mem_pre.ram_available_mb < self._critical_min_free_ram_mb
            ):
                err_msg = (
                    f"RAM sistem sangat rendah ({mem_pre.ram_available_mb:.0f} MiB bebas). "
                    "Tutup aplikasi berat lain lalu kirim pesan kembali."
                )
                _safe_log(
                    status="error",
                    latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    device=self._loader.device,
                    error_type="InferenceOOMError",
                    torch_mod=torch_module,
                )
                raise InferenceOOMError(err_msg)

            encoded: Any = None
            input_ids: Any = None
            output_ids: Any = None
            new_tokens: Any = None

            try:
                cuda_available = (
                    hasattr(torch_module, "cuda")
                    and torch_module.cuda.is_available()
                )
                effective_device = self._loader.device if cuda_available else "cpu"
                if cuda_available and hasattr(
                    torch_module.cuda, "reset_peak_memory_stats"
                ):
                    torch_module.cuda.reset_peak_memory_stats()

                encoded = tokenizer(
                    built.formatted_text,
                    return_tensors="pt",
                    add_special_tokens=False,
                )
                input_ids = encoded["input_ids"]
                if hasattr(input_ids, "to"):
                    encoded = {
                        k: v.to(self._loader.device) if hasattr(v, "to") else v
                        for k, v in encoded.items()
                    }
                    input_ids = encoded["input_ids"]

                prompt_token_count = int(input_ids.shape[-1])

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": effective_max_new,
                    "do_sample": self._do_sample,
                    "repetition_penalty": self._repetition_penalty,
                }
                if self._do_sample:
                    gen_kwargs["temperature"] = self._temperature
                    gen_kwargs["top_p"] = self._top_p
                    gen_kwargs["top_k"] = self._top_k

                pad_id = getattr(tokenizer, "pad_token_id", None)
                eos_id = getattr(tokenizer, "eos_token_id", None)
                if pad_id is None and eos_id is not None:
                    pad_id = eos_id
                if pad_id is not None:
                    gen_kwargs["pad_token_id"] = pad_id
                if eos_id is not None:
                    gen_kwargs["eos_token_id"] = eos_id

                ctx = (
                    torch_module.inference_mode()
                    if hasattr(torch_module, "inference_mode")
                    else nullcontext()
                )
                gen_start = time.perf_counter()
                with ctx:
                    output_ids = model.generate(**encoded, **gen_kwargs)
                if cuda_available and hasattr(torch_module.cuda, "synchronize"):
                    torch_module.cuda.synchronize()
                gen_elapsed_ms = (time.perf_counter() - gen_start) * 1000.0

                new_tokens = output_ids[0][prompt_token_count:]
                generated_token_count = int(len(new_tokens))
                tps = (
                    round(generated_token_count / (gen_elapsed_ms / 1000.0), 2)
                    if generated_token_count > 0 and gen_elapsed_ms > 0
                    else None
                )

                raw_text = tokenizer.decode(
                    new_tokens,
                    skip_special_tokens=True,
                )
                cleaned_reply = self._check_reply(
                    str(raw_text),
                    strategy=strategy,
                    user_message=cleaned_message,
                    resolved_people=resolved_people_for_turn,
                    people=people_in_talk,
                    history=history,
                ) or acknowledge(people_in_talk[0])

                # Guard against small-LLM in-context verbatim echoing of the prior assistant turn
                if _is_near_duplicate_of_last_assistant(cleaned_reply, history):
                    logger.info(
                        "Detected near-duplicate of prior assistant turn (req=%s); regenerating cleanly.",
                        request_id[:8],
                    )
                    retry_built = self._prompt_manager.build_prompt(
                        user_message=cleaned_message,
                        history=None,
                        tokenizer=tokenizer,
                        extra_safety_note=assessment.extra_system_instruction,
                        memory_context=memory_context_block,
                        max_memory_tokens=self._max_memory_context_tokens,
                        identity_block=identity.prompt_block if identity else None,
                        reply_language=strategy.reply_language,
                    )
                    retry_encoded = tokenizer(
                        retry_built.formatted_text,
                        return_tensors="pt",
                        add_special_tokens=False,
                    )
                    retry_input_ids = retry_encoded["input_ids"]
                    if hasattr(retry_input_ids, "to"):
                        retry_encoded = {
                            k: v.to(self._loader.device) if hasattr(v, "to") else v
                            for k, v in retry_encoded.items()
                        }
                        retry_input_ids = retry_encoded["input_ids"]
                    retry_prompt_tok = int(retry_input_ids.shape[-1])
                    retry_kwargs = dict(gen_kwargs)
                    retry_kwargs["repetition_penalty"] = max(
                        float(gen_kwargs.get("repetition_penalty", 1.08)), 1.18
                    )
                    if retry_kwargs.get("do_sample", False):
                        retry_kwargs["temperature"] = max(
                            float(retry_kwargs.get("temperature", 0.7)), 0.85
                        )
                    retry_start = time.perf_counter()
                    with ctx:
                        retry_out = model.generate(**retry_encoded, **retry_kwargs)
                    if cuda_available and hasattr(torch_module.cuda, "synchronize"):
                        torch_module.cuda.synchronize()
                    gen_elapsed_ms += (time.perf_counter() - retry_start) * 1000.0
                    retry_new = retry_out[0][retry_prompt_tok:]
                    retry_gen_tokens = int(len(retry_new))
                    retry_text = PromptManager.strip_markdown_markers(
                        PromptManager.strip_residual_think_tags(
                            str(tokenizer.decode(retry_new, skip_special_tokens=True))
                        )
                    )
                    del retry_new
                    del retry_out
                    del retry_input_ids
                    del retry_encoded
                    if retry_text:
                        cleaned_reply = retry_text
                        generated_token_count = retry_gen_tokens
                        tps = (
                            round(generated_token_count / (gen_elapsed_ms / 1000.0), 2)
                            if generated_token_count > 0 and gen_elapsed_ms > 0
                            else tps
                        )

                peak_vram_mb: Optional[float] = None
                if cuda_available and hasattr(
                    torch_module.cuda, "max_memory_allocated"
                ):
                    peak_vram_mb = round(
                        torch_module.cuda.max_memory_allocated() / (1024**2), 2
                    )

                # 4. Post-generation safety verification & honest save-confirmation guard
                cleaned_reply = enforce_honest_save_confirmation(
                    cleaned_reply, tx_sync_batch, is_explicit_save=tx_is_explicit_save
                )
                if identity is not None:
                    cleaned_reply = identity.clean_reply(
                        cleaned_reply, user_message=cleaned_message, history=history
                    )
                post_check = self._safety.validate_assistant_output(
                    cleaned_reply, assessment=assessment
                )

                logger.info(
                    "Local inference done | req=%s model=%s prompt_tok=%d gen_tok=%d mem_hits=%d latency=%.1f ms peak_vram=%.1f MiB safety_post_ok=%s",
                    request_id[:8],
                    active_model_id,
                    prompt_token_count,
                    generated_token_count,
                    len(retrieved_memory_ids),
                    gen_elapsed_ms,
                    peak_vram_mb or 0.0,
                    post_check.passed,
                )

                _safe_log(
                    status="success",
                    latency_ms=gen_elapsed_ms,
                    device=effective_device,
                    input_tokens=prompt_token_count,
                    output_tokens=generated_token_count,
                    tokens_per_second=tps,
                    peak_vram_mb=peak_vram_mb,
                    torch_mod=torch_module,
                )

                return InferenceResult(
                    response_text=post_check.final_text,
                    latency_ms=round(gen_elapsed_ms, 2),
                    prompt_tokens=prompt_token_count,
                    generated_tokens=generated_token_count,
                    peak_vram_mb=peak_vram_mb,
                    used_model=True,
                    safety_action=assessment.action,
                    risk_level=assessment.risk_level,
                    thinking_disabled=built.thinking_disabled,
                    model_id=active_model_id,
                    device=effective_device,
                    dtype=self._loader.dtype_name,
                    post_safety_override=not post_check.passed,
                    request_id=request_id,
                    adapter_sha256=adapter_sha256,
                    tokens_per_second=tps,
                    retrieved_memory_ids=retrieved_memory_ids,
                    runtime_backend="transformers",
                    runtime_version=self._transformers_backend.runtime_version,
                    model_sha256=None,
                    conversation_level=strategy.conversation_level.value,
                    response_length_mode=strategy.response_length.value,
                    interaction_style=strategy.interaction_style.value,
                    question_strategy=strategy.question_strategy.value,
                    response_scope=strategy.response_scope.value,
                    explicit_user_override=strategy.explicit_user_override,
                    precommitted_memory_batch=tx_sync_batch,
                )

            except Exception as exc:
                err_elapsed = (time.perf_counter() - start_ts) * 1000.0
                if _is_cuda_oom_exception(exc, torch_module):
                    try:
                        if (
                            hasattr(torch_module, "cuda")
                            and torch_module.cuda.is_available()
                        ):
                            torch_module.cuda.empty_cache()
                    except Exception:
                        pass
                    _safe_log(
                        status="error",
                        latency_ms=err_elapsed,
                        device=self._loader.device,
                        input_tokens=prompt_token_count,
                        error_type="InferenceOOMError",
                        torch_mod=torch_module,
                    )
                    msg = (
                        "Memori GPU (VRAM) penuh saat menyusun respons. "
                        "Coba kirim pesan lebih singkat atau muat ulang model."
                    )
                    logger.error("CUDA OOM during generation: %s", exc)
                    raise InferenceOOMError(msg) from exc

                _safe_log(
                    status="error",
                    latency_ms=err_elapsed,
                    device=self._loader.device,
                    input_tokens=prompt_token_count,
                    error_type=type(exc).__name__,
                    torch_mod=torch_module,
                )
                logger.error("Local generation error: %s", exc)
                raise InferenceError(
                    f"Gagal menghasilkan respons lokal: {exc}"
                ) from exc
            finally:
                # Release intermediate generation tensors promptly between turns
                del new_tokens
                del output_ids
                del input_ids
                del encoded

    def _run_sync_explicit_memory_commit(
        self,
        *,
        cleaned_message: str,
        history: Optional[Sequence[dict[str, str]]],
        request_id: str,
    ) -> tuple[Optional[Any], bool, str]:
        """Synchronously commit explicit save/forget requests BEFORE generating the reply.

        Returns ``(sync_batch, is_explicit_save, guidance_block)`` so the LLM reply
        is strictly synchronized with actual SQLite batch persistence outcomes.
        """
        if self._memory_retriever is None:
            return None, False, ""
        try:
            from continual_learning.memory.memory_extractor import (
                MemoryExtractor,
                detect_explicit_story_forget_intent,
                detect_explicit_story_save_intent,
                detect_story_development_intent,
            )

            is_explicit_save = detect_explicit_story_save_intent(cleaned_message)
            is_story_dev = detect_story_development_intent(cleaned_message)
            forget_target = detect_explicit_story_forget_intent(cleaned_message)
            if not (is_explicit_save or is_story_dev or forget_target is not None):
                return None, False, ""

            recent_user_msgs = _recent_user_messages(history)
            sync_extractor = MemoryExtractor(self._memory_retriever.manager)
            sync_batch = sync_extractor.process_turn(
                user_message=cleaned_message,
                source_request_id=request_id,
                recent_user_messages=recent_user_msgs,
            )
            try:
                from core.memory_diagnostics import emit_memory_trace_event

                emit_memory_trace_event(
                    stage="save",
                    request_id=request_id,
                    db_path=self._memory_retriever.manager.db_path,
                    extraction_trigger="sync_explicit_precommit",
                    explicit_save_detected=is_explicit_save,
                    preceding_user_messages_recovered=len(recent_user_msgs),
                    episodic_candidates_created=sync_batch.episodes_saved,
                    policy_result=(
                        f"rejected:{sync_batch.explicit_save_reason or 'policy'}"
                        if sync_batch.write_state == "policy_rejected"
                        else "allowed"
                    ),
                    write_state=sync_batch.write_state,
                    transaction_committed=sync_batch.explicit_save_committed,
                    created_episode_id=sync_batch.explicit_save_episode_id,
                    linked_thread_id=sync_batch.explicit_save_thread_id,
                )
            except Exception:
                pass
            guidance = build_verified_save_guidance(
                sync_batch,
                is_explicit_save=is_explicit_save,
                forget_target=forget_target,
            )
            return sync_batch, is_explicit_save, guidance
        except Exception as exc:
            logger.warning("Explicit memory persistence pre-commit failed safely: %s", exc)
            return None, False, ""

    def _run_llama_cpp_locked(
        self,
        *,
        cleaned_message: str,
        history: Optional[Sequence[dict[str, str]]],
        assessment: Any,
        request_id: str,
        start_ts: float,
        status_callback: Optional[Callable[[str], None]],
        cancel_event: Optional[threading.Event],
        max_new_tokens: Optional[int],
        safe_log: Callable[..., None],
        seed: Optional[int] = None,
        identity: Optional[ActiveIdentity] = None,
        may_ask: bool = True,
        told: PeopleTold = PeopleTold(),
        talked_before: Optional[bool] = None,
        keep_message: bool = True,
        image_paths: Optional[Sequence[str]] = None,
    ) -> Optional[InferenceResult]:
        """Execute one turn through LlamaCppBackend (+ optional ToolOrchestrator).

        Returns ``None`` ONLY when startup fails and an explicit Transformers
        fallback model is configured so the caller can complete the turn on it.
        """
        assert self._llama_backend is not None
        llama = self._llama_backend
        active_model_id = llama.active_model_id

        # Ensure Transformers weights are never resident alongside llama-server
        if self._transformers_backend.is_loaded:
            self._transformers_backend.unload()

        if not llama.is_loaded:
            if status_callback is not None:
                status_callback(f"Memulai llama-server untuk {active_model_id}...")
            try:
                llama.load()
                if self._registry is not None:
                    try:
                        self._registry.update_runtime_metadata(
                            active_model_id,
                            runtime_version=llama.runtime_version,
                            model_sha256=llama.model_sha256,
                        )
                    except Exception:
                        pass
            except ModelLoaderError as exc:
                err_ms = (time.perf_counter() - start_ts) * 1000.0
                safe_log(
                    status="error",
                    latency_ms=err_ms,
                    device=llama.device,
                    error_type=type(exc).__name__,
                    log_model_id=active_model_id,
                    log_backend="llama.cpp",
                    log_runtime_version=llama.runtime_version,
                    log_model_sha256=llama.model_sha256,
                    log_request_id=f"{request_id}-fallback-src"
                    if self._fallback_version is not None
                    else request_id,
                )
                llama.unload()

                # Automatic recorded fallback when an explicit fallback_version is configured
                if (
                    self._fallback_version is not None
                    and (self._fallback_version.runtime_backend or "transformers").lower()
                    == "transformers"
                ):
                    logger.warning(
                        "llama.cpp load failed for '%s' (%s); auto-falling back to '%s'.",
                        active_model_id,
                        exc,
                        self._fallback_version.model_id,
                    )
                    self.configure_active_version(self._fallback_version)
                    if self._registry is not None:
                        try:
                            if self._registry.get_model(self._fallback_version.model_id) is not None:
                                self._registry.set_active_model(self._fallback_version.model_id)
                            self._registry.record_switch_event(
                                from_model_id=active_model_id,
                                to_model_id=self._fallback_version.model_id,
                                status="fallback",
                                reason=str(exc)[:240],
                            )
                        except Exception as reg_exc:
                            logger.warning("Failed to record auto-fallback switch event: %s", reg_exc)
                    if status_callback is not None:
                        status_callback(
                            f"{active_model_id} gagal dimuat; beralih otomatis ke {self._fallback_version.model_id}..."
                        )
                    return None
                raise

        if cancel_event is not None and cancel_event.is_set():
            safe_log(
                status="cancelled",
                latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                device=llama.device,
                error_type="InferenceCancelledError",
                log_model_id=active_model_id,
                log_backend="llama.cpp",
                log_runtime_version=llama.runtime_version,
                log_model_sha256=llama.model_sha256,
            )
            raise InferenceCancelledError("Permintaan dibatalkan.")

        prep_start_ts = time.perf_counter()
        phases_executed: list[str] = []

        def _emit_phase(phase_label: str) -> None:
            if not phases_executed or phases_executed[-1] != phase_label:
                phases_executed.append(phase_label)
            if status_callback is not None:
                status_callback(phase_label)

        _emit_phase("Memahami permintaan")

        # Determine adaptive conversation strategy (M5.1) & M6.7 knowledge domain classification
        strategy = self._decide_conversation_strategy(
            cleaned_message, history=history, may_ask=may_ask, talked_before=talked_before
        )
        m67_decision: Optional[Any] = None
        m67_known_names: list[str] = []
        if self._rag_orchestrator is not None and hasattr(self._rag_orchestrator, "_collect_known_person_names"):
            try:
                m67_known_names = list(self._rag_orchestrator._collect_known_person_names())
            except Exception:
                m67_known_names = []
        elif self._memory_retriever is not None and hasattr(self._memory_retriever, "manager"):
            try:
                long_store = getattr(self._memory_retriever.manager, "longitudinal", None)
                if long_store is not None and hasattr(long_store, "list_people"):
                    for p in long_store.list_people(limit=60):
                        for nm in (
                            getattr(p, "canonical_name", None),
                            getattr(p, "preferred_reference", None),
                            *(getattr(p, "aliases", ()) or ()),
                        ):
                            c_nm = str(nm or "").strip()
                            if len(c_nm) >= 2 and c_nm not in m67_known_names:
                                m67_known_names.append(c_nm)
            except Exception:
                pass
        try:
            from rag.knowledge_router import KnowledgeRetrievalMode, classify_knowledge_domain

            m67_decision = classify_knowledge_domain(
                cleaned_message,
                known_person_names=m67_known_names,
                has_history=bool(history),
            )
        except Exception:
            m67_decision = None

        # Deliberate Response & Multi-Intent Decomposition (QUICK | DELIBERATE | DEEP)
        intent_decomp = decompose_user_intent(
            cleaned_message,
            known_person_names=m67_known_names,
            has_history=bool(history),
        )
        # Upgrade depth to DEEP if M6.7 detected hybrid personal+external
        if (
            m67_decision is not None
            and m67_decision.mode.value == "HYBRID_PERSONAL_AND_EXTERNAL"
            and intent_decomp.depth_tier != ResponseDepthTier.DEEP
        ):
            intent_decomp = dataclass_replace(
                intent_decomp,
                depth_tier=ResponseDepthTier.DEEP,
                is_hybrid_personal_external=True,
                needs_personal_retrieval=True,
                needs_external_research=True,
            )

        # M6.7 + P0 + Multi-Intent Domain Independence:
        if intent_decomp.needs_personal_retrieval or intent_decomp.needs_date_calculation or intent_decomp.is_hybrid_personal_external:
            should_retrieve_personal = True
        elif m67_decision is not None and m67_decision.mode.value == "HYBRID_PERSONAL_AND_EXTERNAL":
            should_retrieve_personal = True
        elif m67_decision is not None and m67_decision.mode.value in ("GENERAL_EXTERNAL", "MODEL_KNOWLEDGE"):
            should_retrieve_personal = False
        elif (
            m67_decision is not None
            and m67_decision.mode.value == "PERSONAL_ONLY"
            and m67_decision.needs_personal_memory
            and m67_decision.intent_type in ("personal_person_recall", "personal_owner_recall")
            and (
                strategy.memory_relevance_allowed
                or "?" in cleaned_message
                or strategy.reason in ("simple_direct_question", "simple_direct_question_during_deep_talk")
                or bool(_IMPERATIVE_PERSONAL_LOOKUP_RE.search(cleaned_message))
            )
        ):
            should_retrieve_personal = True
        else:
            should_retrieve_personal = bool(strategy.memory_relevance_allowed)

        retrieval_ops: list[str] = []
        if should_retrieve_personal or intent_decomp.needs_date_calculation or intent_decomp.needs_external_research or (
            m67_decision is not None and m67_decision.needs_external_search
        ):
            _emit_phase("Mengumpulkan konteks")

        # Read-only deterministic slot enrichment (multi-slot owner facts + dynamic date/age/next-birthday)
        allow_mem_for_slots = bool(
            self._memory_retriever is not None
            and getattr(
                getattr(getattr(self._memory_retriever, "manager", None), "active_profile", None),
                "has_memory_space",
                True,
            )
        )
        enriched_slots, birth_schedule, deliberate_grounding_block = enrich_slots_with_verified_grounding(
            intent_decomp,
            memory_manager=self._memory_retriever.manager if allow_mem_for_slots else None,
        )
        if birth_schedule is not None:
            retrieval_ops.append("deterministic_date_calc")
        if enriched_slots and any(s.deterministic_value and s.domain == "personal_memory" for s in enriched_slots):
            retrieval_ops.append("multi_slot_fact_lookup")

        memory_context_block: Optional[str] = None
        retrieved_memory_ids: tuple[str, ...] = ()
        resolved_people_for_turn: Sequence[Any] = ()
        retrieval_trace: Optional[Any] = None
        turn_guidance = strategy.instruction_block
        if self._memory_retriever is not None and should_retrieve_personal:
            try:
                mem_query = cleaned_message
                if (
                    m67_decision is not None
                    and m67_decision.mode.value == "HYBRID_PERSONAL_AND_EXTERNAL"
                    and m67_decision.needs_personal_topic_derivation
                ):
                    mem_query = f"{cleaned_message} kuliah jurusan magang proyek"
                retrieval = self._memory_retriever.retrieve(
                    mem_query,
                    request_id=request_id,
                    max_context_tokens=self._max_memory_context_tokens,
                    tokenizer=None,
                    history=history,
                    **({"people_told": told.person_ids} if told.person_ids else {}),
                )
                retrieval_trace = getattr(retrieval, "diagnostic_trace", None)
                if retrieval.context_block:
                    memory_context_block = retrieval.context_block
                    retrieved_memory_ids = retrieval.memory_ids
                    retrieval_ops.append("personal_memory_retriever")
                if getattr(retrieval, "ambiguous_entity", False):
                    cands = getattr(retrieval, "ambiguous_candidates", ())
                    if len(cands) >= 2:
                        opts = " atau ".join(
                            getattr(c, "display_label", str(c)) for c in cands[:3]
                        )
                        clarify_text = (
                            f"Biar aku nggak salah tangkap, maksudmu {opts}?"
                        )
                        elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
                        safe_log(
                            status="success",
                            latency_ms=elapsed_ms,
                            device="memory_local",
                            log_model_id=active_model_id,
                            log_backend="llama.cpp",
                            log_runtime_version=llama.runtime_version,
                            log_model_sha256=llama.model_sha256,
                        )
                        return InferenceResult(
                            response_text=clarify_text,
                            latency_ms=round(elapsed_ms, 2),
                            prompt_tokens=0,
                            generated_tokens=0,
                            peak_vram_mb=None,
                            used_model=False,
                            safety_action=assessment.action,
                            risk_level=assessment.risk_level,
                            thinking_disabled=True,
                            model_id=active_model_id,
                            device="memory_local",
                            dtype=llama.dtype_name,
                            post_safety_override=False,
                            request_id=request_id,
                            adapter_sha256=None,
                            tokens_per_second=None,
                            retrieved_memory_ids=retrieved_memory_ids,
                            resolution_source="personal_memory",
                            runtime_backend="llama.cpp",
                            runtime_version=llama.runtime_version,
                            model_sha256=llama.model_sha256,
                            conversation_level=strategy.conversation_level.value,
                            response_length_mode=strategy.response_length.value,
                            interaction_style=strategy.interaction_style.value,
                            question_strategy=strategy.question_strategy.value,
                        )
                    if getattr(retrieval, "clarification_hint", None):
                        turn_guidance += (
                            "\n- PENTING (KLARIFIKASI AMBIGUITAS): "
                            f"{retrieval.clarification_hint} "
                            "Sebutkan pilihan kandidat secara singkat dalam 1 pertanyaan klarifikasi."
                        )
                elif getattr(retrieval, "resolved_people", ()) or getattr(
                    retrieval, "retrieved_episodes", ()
                ):
                    rp_list = getattr(retrieval, "resolved_people", ())
                    resolved_people_for_turn = rp_list
                    if len(rp_list) == 1 and not told.people:
                        p0 = rp_list[0]
                        pref_ref = getattr(p0, "effective_reference", None) or getattr(p0, "canonical_name", "")
                        all_nms = getattr(p0, "all_names", (getattr(p0, "canonical_name", ""),))
                        alias_clause = (
                            f" ({' dan '.join(all_nms[:4])} adalah SATU ORANG yang sama)"
                            if len(all_nms) >= 2
                            else ""
                        )
                        turn_guidance += (
                            f"\n- ATURAN REFERENSI ORANG TUNGGAL: Konteks ini membahas SATU orang terkonfirmasi: "
                            f"{pref_ref}{alias_clause}. Utamakan menyebut \"{pref_ref}\" secara natural, gunakan "
                            "kata ganti tunggal \"dia\" bila sesuai, dan JANGAN PERNAH menyebut satu orang ini "
                            "sebagai \"mereka\". Jangan berulang kali mengumumkan bahwa kamu mengingat namanya."
                        )
                    # Somebody this very message introduced is nobody to remember yet.
                    # For single-attribute factual queries and person_profile_recall, rely on the
                    # dedicated M5.7/M5.7.4 grounding rules instead of generic continuity prompts.
                    known_before = [
                        p for p in rp_list if getattr(p, "source_request_id", None) != request_id
                    ]
                    is_focused_recall = (
                        retrieval_trace is not None
                        and getattr(retrieval_trace, "query_scope", "")
                        in ("specific_attribute", "person_profile_recall")
                    )
                    if (
                        not told.is_introduction
                        and not is_focused_recall
                        and (known_before or getattr(retrieval, "retrieved_episodes", ()))
                    ):
                        turn_guidance += (
                            "\n- KONTINUITAS MEMORI LONGITUDINAL: Pesan pengguna terhubung dengan orang/cerita "
                            "terverifikasi di REFERENSI DATA PENGGUNA. Tunjukkan bahwa kamu mengingat konteks "
                            "sebelumnya secara natural (misalnya menyebut nama panggilan orang atau inti cerita sebelumnya "
                            "secara singkat), jangan bertanya ulang siapa orang itu atau hal yang sudah dijelaskan. "
                            "ATURAN AKURASI MEMORI: Pertahankan fakta PERSIS seperti yang tertulis di REFERENSI DATA PENGGUNA; "
                            "JANGAN mengarang linimasa (seperti 'sejak lama' atau 'beberapa bulan'), "
                            "JANGAN mengasumsikan perasaan yang tidak dinyatakan pengguna, "
                            "JANGAN mengklaim masalah sudah selesai jika status masih aktif/belum selesai, "
                            "dan JANGAN tertukar antara sudut pandang pengguna ('kamu/dirimu') dengan dirimu ('aku')."
                        )
                # Privacy-safe retrieval diagnostic trace (metadata only)
                try:
                    from core.memory_diagnostics import emit_memory_trace_event

                    ep_ids = [
                        getattr(ep, "episode_id", "")
                        for ep in getattr(retrieval, "retrieved_episodes", ())
                    ]
                    emit_memory_trace_event(
                        stage="retrieve",
                        request_id=request_id,
                        db_path=self._memory_retriever.manager.db_path,
                        retrieval_query_category=getattr(retrieval, "detected_categories", ()),
                        retrieved_episode_ids=ep_ids,
                        episode_context_injected=bool(ep_ids and memory_context_block),
                    )
                except Exception:
                    pass
            except Exception as exc:
                logger.warning(
                    "Personal memory retrieval skipped safely (%s): %s",
                    type(exc).__name__,
                    exc,
                )

        if told.people:
            turn_guidance += f"\n{people_guidance(told)}"

        if re.search(r"\bpanggil\s+(?:aku|saya|gue)\b", cleaned_message, re.IGNORECASE):
            turn_guidance += (
                "\n- PEMBARUAN NAMA PANGGILAN PENGGUNA: Pengguna sedang menetapkan cara KAMU (CASSANDRA) "
                "memanggil PENGGUNA. Konfirmasi bahwa kamu akan memanggil pengguna dengan nama barunya "
                "(jangan tertukar menyebut nama pengguna sebagai namamu)."
            )

        # M5.7 + M5.7.5: Scope-aware Response Grounding (specific vs simple social vs multi/broad/analysis)
        trace_scope = getattr(retrieval_trace, "query_scope", "") if retrieval_trace is not None else ""
        if retrieval_trace is not None:
            try:
                from continual_learning.memory.context_assembler import (
                    build_response_grounding_instruction,
                )

                grounding_note = build_response_grounding_instruction(
                    retrieval_trace,
                    response_scope=strategy.response_scope.value,
                    explicit_user_override=strategy.explicit_user_override,
                )
                if grounding_note:
                    turn_guidance += f"\n- {grounding_note}"
            except Exception:
                pass

        # M5.3.4 + M5.7.5 + ACI-POLISH-1: Contextual Response Proportionality & Closing-Question Control
        has_ambiguity_clarification = "KLARIFIKASI AMBIGUITAS" in turn_guidance
        is_completed_deliverable_task = bool(
            intent_decomp.depth_tier in (ResponseDepthTier.DELIBERATE, ResponseDepthTier.DEEP)
            and enriched_slots
            and strategy.conversation_level != ConversationLevel.REFLECTIVE
            and strategy.interaction_style not in (
                InteractionStyle.EMPATHETIC_REFLECTIVE,
                InteractionStyle.LISTENING_ONLY,
                InteractionStyle.DEEP_COLLABORATIVE,
            )
        )
        suppress_direct_fact_questions = bool(
            not has_ambiguity_clarification
            and (
                strategy.max_questions == 0
                or strategy.reason == "gratitude_or_closing_ack"
                or strategy.response_scope == ResponseScope.DIRECT_FACT
                or strategy.explicit_user_override == "concise"
                or is_completed_deliverable_task
                or (
                    trace_scope == "specific_attribute"
                    and not getattr(retrieval_trace, "missing_requested_fact", False)
                )
            )
        )
        effective_q_budget = 0 if suppress_direct_fact_questions else strategy.max_questions
        apply_prop_guidance = bool(
            trace_scope not in ("broad_recall", "multi_attribute", "person_profile_recall")
            or strategy.response_scope in (ResponseScope.SIMPLE_SOCIAL, ResponseScope.DIRECT_FACT, ResponseScope.ANALYSIS, ResponseScope.ACTION_PLANNING, ResponseScope.EXPLANATION)
            or strategy.explicit_user_override is not None
        )
        if apply_prop_guidance:
            try:
                from core.conversation_policy import build_response_relevance_guidance

                prop_guidance = build_response_relevance_guidance(
                    conversation_level=strategy.conversation_level.value,
                    response_length=strategy.response_length.value,
                    interaction_style=strategy.interaction_style.value,
                    max_questions=effective_q_budget,
                    response_scope=strategy.response_scope.value,
                    explicit_user_override=strategy.explicit_user_override,
                )
                turn_guidance += f"\n- {prop_guidance}"
            except Exception:
                pass

        # Synchronous verifiable commit for explicit save / forget requests
        # so CASSANDRA ONLY confirms persistence AFTER actual SQLite batch commit.
        llama_sync_batch: Optional[Any] = None
        llama_is_explicit_save = False
        if keep_message and self._memory_retriever is not None:
            llama_sync_batch, llama_is_explicit_save, save_guidance = (
                self._run_sync_explicit_memory_commit(
                    cleaned_message=cleaned_message,
                    history=history,
                    request_id=request_id,
                )
            )
            # M-P0.2: Ambiguous retrospective explicit save -> ask clarification directly (zero wrong DB write!)
            if (
                llama_is_explicit_save
                and llama_sync_batch is not None
                and getattr(llama_sync_batch, "clarification_needed", False)
                and getattr(llama_sync_batch, "clarification_question", None)
            ):
                clarify_q = str(llama_sync_batch.clarification_question)
                elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
                safe_log(
                    status="success",
                    latency_ms=elapsed_ms,
                    device="memory_local",
                    log_model_id=active_model_id,
                    log_backend="llama.cpp",
                    log_runtime_version=llama.runtime_version,
                    log_model_sha256=llama.model_sha256,
                )
                return InferenceResult(
                    response_text=clarify_q,
                    latency_ms=round(elapsed_ms, 2),
                    prompt_tokens=0,
                    generated_tokens=0,
                    peak_vram_mb=None,
                    used_model=False,
                    safety_action=assessment.action,
                    risk_level=assessment.risk_level,
                    thinking_disabled=True,
                    model_id=active_model_id,
                    device="memory_local",
                    dtype=llama.dtype_name,
                    post_safety_override=False,
                    request_id=request_id,
                    adapter_sha256=None,
                    tokens_per_second=None,
                    retrieved_memory_ids=(),
                    resolution_source="personal_memory",
                    runtime_backend="llama.cpp",
                    runtime_version=llama.runtime_version,
                    model_sha256=llama.model_sha256,
                    conversation_level=strategy.conversation_level.value,
                    response_length_mode=strategy.response_length.value,
                    interaction_style=strategy.interaction_style.value,
                    question_strategy=strategy.question_strategy.value,
                    response_scope=strategy.response_scope.value,
                    precommitted_memory_batch=llama_sync_batch,
                )
            if llama_is_explicit_save and llama_sync_batch is not None:
                # M-P0.2: Clear stale pre-commit retrieved episodes/memories so Gemma NEVER
                # hallucinates that unrelated older facts (e.g. university/internship) were just saved!
                memory_context_block = None
                retrieved_memory_ids = ()
            if save_guidance:
                turn_guidance += save_guidance

        if deliberate_grounding_block and not llama_is_explicit_save:
            turn_guidance += f"\n{deliberate_grounding_block}"

        # Build bounded OpenAI-style messages reusing PromptManager, ACI strategy & fixed safety
        tools_active = bool(
            self._tool_calling_enabled
            and self._tool_orchestrator is not None
            and self._tool_orchestrator.list_allowed_openai_tools()
        )
        extra_note = assessment.extra_system_instruction
        if tools_active:
            tool_guidance = (
                "Jika pertanyaan pengguna membutuhkan data faktual yang tersedia pada "
                "fungsi/tool terdaftar, panggil tool yang paling relevan terlebih dahulu "
                "sebelum menjawab."
            )
            extra_note = (
                f"{extra_note}\n{tool_guidance}" if extra_note else tool_guidance
            )
        # Sync M5.3.6 Working Conversation State & build compact grounded Context Card
        retrieved_eps_for_turn: Sequence[Any] = ()
        if self._memory_retriever is not None and strategy.memory_relevance_allowed:
            try:
                retrieved_eps_for_turn = getattr(retrieval, "retrieved_episodes", ())
            except UnboundLocalError:
                retrieved_eps_for_turn = ()
        trace_intent = getattr(retrieval_trace, "detected_intent", "") if retrieval_trace is not None else ""
        allow_state_card = bool(
            (strategy.memory_relevance_allowed or strategy.user_need.value == "correct_assistant")
            and trace_scope != "person_profile_recall"
            and trace_intent not in ("OWNER_IDENTITY_RECALL", "person.interaction_history", "relationship.family")
        )
        conv_context_card, state_ambig_hint = self._sync_conversation_state_card(
            history=history,
            cleaned_message=cleaned_message,
            resolved_people=resolved_people_for_turn,
            retrieved_episodes=retrieved_eps_for_turn,
            allow_card=allow_state_card,
            active_speaker=identity.speaker.name if identity else None,
        )
        if state_ambig_hint and "KLARIFIKASI AMBIGUITAS" not in turn_guidance and not told.people:
            turn_guidance += (
                f"\n- PENTING (KLARIFIKASI AMBIGUITAS): {state_ambig_hint} "
                "Tanyakan klarifikasi singkat tanpa menebak."
            )
            suppress_direct_fact_questions = False
            effective_q_budget = max(1, strategy.max_questions)
        people_in_talk = self._people_in_talk(told, resolved_people_for_turn)

        trace_subj_scope = getattr(retrieval_trace, "subject_scope", "") if retrieval_trace is not None else ""
        perspective_ctx = self._build_perspective_context(
            identity=identity,
            resolved_people=resolved_people_for_turn,
            enriched_slots=enriched_slots,
            subject_scope=trace_subj_scope,
            user_message=cleaned_message,
        )
        needs_perspective_anchor = bool(
            should_retrieve_personal
            or intent_decomp.needs_date_calculation
            or resolved_people_for_turn
            or enriched_slots
            or (identity is not None and not identity.speaker.is_owner)
        )
        if needs_perspective_anchor and not llama_is_explicit_save:
            persp_guide = build_perspective_guidance(perspective_ctx)
            if persp_guide:
                turn_guidance += f"\n- {persp_guide}"
        effective_mem_tokens = (
            max(self._max_memory_context_tokens, 760)
            if (trace_subj_scope == "BOTH" and resolved_people_for_turn)
            else (
                max(self._max_memory_context_tokens, 700)
                if (resolved_people_for_turn and (memory_context_block and "CONFIRMED_USER_FACTS:" in memory_context_block))
                else (
                    max(self._max_memory_context_tokens, 560)
                    if (
                        resolved_people_for_turn
                        or trace_scope in ("person_profile_recall", "broad_recall", "multi_attribute")
                        or (memory_context_block and "CONFIRMED_USER_FACTS:" in memory_context_block)
                    )
                    else self._max_memory_context_tokens
                )
            )
        )
        # M6.5 Single Agentic RAG Orchestration (Local Knowledge, Visual Re-inspection, Video Frames, Opt-In Exa)
        rag_res: Optional[Any] = None
        rag_context_block: Optional[str] = None
        rag_attach_images: list[str] = []
        exa_provider = getattr(self._rag_orchestrator, "exa_provider", None) if self._rag_orchestrator is not None else None
        exa_enabled = bool(exa_provider is not None and exa_provider.is_enabled)
        exa_configured = bool(exa_provider is not None and exa_provider.is_configured)
        exa_search_calls_before = int(getattr(exa_provider, "_session_search_calls", 0) or 0) if exa_provider is not None else 0
        exa_contents_calls_before = int(getattr(exa_provider, "_session_contents_calls", 0) or 0) if exa_provider is not None else 0
        if self._rag_orchestrator is not None:
            try:
                rag_res = self._rag_orchestrator.orchestrate(
                    cleaned_message,
                    user_attached_images=tuple(image_paths or ()),
                    status_callback=status_callback,
                    history=history,
                    known_person_names=m67_known_names,
                )
                if getattr(rag_res, "evidence_context_block", ""):
                    rag_context_block = rag_res.evidence_context_block
                if getattr(rag_res, "used_local_knowledge", False):
                    retrieval_ops.append("local_knowledge_rag")
                if getattr(rag_res, "used_external_web", False):
                    retrieval_ops.append("exa_web_search")
                rag_attach_images = list(getattr(rag_res, "attach_image_paths", ()) or ())
            except Exception as exc:
                logger.warning("Agentic RAG orchestration skipped safely: %s", exc)
        elif image_paths:
            rag_attach_images = [str(p) for p in image_paths if p]

        # Inject concise truthful 1-line Exa capability note when user asks about internet/web capability
        if (
            not rag_context_block
            and self._rag_orchestrator is not None
            and hasattr(self._rag_orchestrator, "external_capability_note")
            and re.search(
                r"\b(?:internet|online|offline|browsing|browse|web|google|exa|akses\s+web|terhubung)\b",
                cleaned_message,
                re.IGNORECASE,
            )
        ):
            cap_note = self._rag_orchestrator.external_capability_note()
            if cap_note:
                rag_context_block = cap_note

        built = self._prompt_manager.build_prompt(
            user_message=cleaned_message,
            history=history,
            tokenizer=None,
            extra_safety_note=extra_note,
            memory_context=memory_context_block,
            external_context=rag_context_block,
            max_memory_tokens=effective_mem_tokens,
            max_external_tokens=680,
            conversation_guidance=turn_guidance,
            conversation_context=conv_context_card or None,
            identity_block=identity.prompt_block if identity else None,
            reply_language=strategy.reply_language,
        )

        # Enforce critical low-memory guard before calling llama-server
        mem_pre = llama._memory_probe()
        if (
            mem_pre.vram_free_mb is not None
            and mem_pre.vram_free_mb < self._critical_min_free_vram_mb
        ):
            err_msg = (
                f"Memori GPU (VRAM) sangat rendah ({mem_pre.vram_free_mb:.0f} MiB bebas). "
                "Inferensi ditunda sementara agar aplikasi tetap stabil."
            )
            safe_log(
                status="error",
                latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                device=llama.device,
                error_type="InferenceOOMError",
                log_model_id=active_model_id,
                log_backend="llama.cpp",
                log_runtime_version=llama.runtime_version,
                log_model_sha256=llama.model_sha256,
            )
            raise InferenceOOMError(err_msg)
        if (
            mem_pre.ram_available_mb is not None
            and mem_pre.ram_available_mb < self._critical_min_free_ram_mb
        ):
            err_msg = (
                f"RAM sistem sangat rendah ({mem_pre.ram_available_mb:.0f} MiB bebas). "
                "Tutup aplikasi berat lain lalu kirim pesan kembali."
            )
            safe_log(
                status="error",
                latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                device=llama.device,
                error_type="InferenceOOMError",
                log_model_id=active_model_id,
                log_backend="llama.cpp",
                log_runtime_version=llama.runtime_version,
                log_model_sha256=llama.model_sha256,
            )
            raise InferenceOOMError(err_msg)

        effective_max_new = (
            max(16, int(max_new_tokens))
            if max_new_tokens is not None
            else strategy.max_new_tokens
        )
        effective_temp = min(self._temperature, strategy.temperature_cap)
        if max_new_tokens is None:
            override = (strategy.explicit_user_override or "").lower()
            if override == "concise":
                effective_max_new = min(effective_max_new, 96)
                effective_temp = min(effective_temp, 0.35)
            elif override == "detailed" or override.startswith("explanatory_persona"):
                effective_max_new = max(
                    effective_max_new, self._conversation_controller.deep_max_new_tokens
                )
            elif strategy.response_scope == ResponseScope.DIRECT_FACT or trace_scope == "specific_attribute":
                effective_max_new = min(effective_max_new, 108)
                effective_temp = min(effective_temp, 0.35)
            elif strategy.response_scope == ResponseScope.SIMPLE_SOCIAL and strategy.response_length == ResponseLength.VERY_SHORT:
                effective_max_new = min(effective_max_new, 92)
                effective_temp = min(effective_temp, 0.40)
            elif strategy.response_length == ResponseLength.DEEP or strategy.response_scope in (
                ResponseScope.ANALYSIS,
                ResponseScope.ACTION_PLANNING,
            ):
                effective_max_new = max(
                    effective_max_new, self._conversation_controller.deep_max_new_tokens
                )
            elif trace_scope in ("broad_recall", "multi_attribute", "person_profile_recall"):
                effective_max_new = max(effective_max_new, 240)
                effective_temp = min(effective_temp, 0.40)
            if rag_res is not None and (
                getattr(rag_res, "used_local_knowledge", False)
                or getattr(rag_res, "used_external_web", False)
                or getattr(rag_res, "used_visual_reinspection", False)
                or getattr(rag_res, "used_video_frames", False)
            ):
                if override != "concise":
                    k_intent = str(getattr(rag_res, "knowledge_intent", "") or "")
                    if (
                        getattr(rag_res, "knowledge_mode", "") == "GENERAL_EXTERNAL"
                        and k_intent in ("current_public_figure", "live_market_weather")
                        and override != "detailed"
                    ):
                        # M6.7 Section 7: Simple current fact -> concise answer with web evidence
                        effective_max_new = min(max(effective_max_new, 140), 192)
                    else:
                        effective_max_new = max(effective_max_new, 320)
                    effective_temp = min(effective_temp, 0.35)

            # Deliberate Response & Reasoning Optimization token budgets:
            # Never choke multi-intent, coding, or deep analytical answers to 108/256 tokens.
            if override != "concise":
                if intent_decomp.depth_tier == ResponseDepthTier.DEEP:
                    effective_max_new = max(effective_max_new, 1152)
                    effective_temp = min(effective_temp, 0.38)
                elif intent_decomp.depth_tier == ResponseDepthTier.DELIBERATE:
                    if intent_decomp.needs_coding_analysis:
                        effective_max_new = max(effective_max_new, 1024)
                        effective_temp = min(effective_temp, 0.30)
                    elif intent_decomp.is_multi_intent or intent_decomp.needs_date_calculation:
                        effective_max_new = max(effective_max_new, 480)
                        effective_temp = min(effective_temp, 0.35)
                    else:
                        effective_max_new = max(effective_max_new, 384)
                elif intent_decomp.is_brief_social_or_ack:
                    effective_max_new = min(effective_max_new, 96)
                    effective_temp = min(effective_temp, 0.40)

        # Attach actual local/retrieved images to the final user turn when Vision is active
        payload_messages: list[dict[str, Any]] = [dict(m) for m in built.messages]
        attached_visual_count = 0
        if image_paths:
            srv_mgr = getattr(llama, "server_manager", None)
            srv_cfg = getattr(srv_mgr, "config", None) if srv_mgr is not None else None
            vision_allowed = bool(
                (srv_mgr is not None and getattr(srv_mgr, "vision_enabled", False))
                or (
                    srv_cfg is not None
                    and not getattr(srv_cfg, "no_mmproj", True)
                    and bool(getattr(srv_cfg, "mmproj_path", None))
                )
            )
            if not vision_allowed:
                active_prof = self.active_profile
                prof_label = active_prof.display_name if active_prof is not None else active_model_id
                raise InferenceError(
                    f"Mode Vision tidak aktif pada profil '{prof_label}' (Text-Only). "
                    "Buka menu Monitoring / Model Switcher lalu pilih 'Gemma 4 E4B — Experimental / Vision' "
                    "atau kembali ke 'Qwen3.5-4B — Production' untuk mengirim gambar."
                )

        if rag_attach_images and payload_messages and payload_messages[-1].get("role") == "user":
            vision_ready = bool(getattr(llama.server_manager, "vision_enabled", False))
            if vision_ready:
                try:
                    from core.vision_client import (
                        build_multimodal_user_content,
                        encode_image_to_data_url,
                    )

                    encoded_imgs = []
                    for img_p in rag_attach_images[:2]:
                        try:
                            encoded_imgs.append(encode_image_to_data_url(img_p, max_edge=896))
                        except Exception as enc_exc:
                            logger.debug("Skipping unencodable attached image '%s': %s", img_p, enc_exc)
                    if encoded_imgs:
                        orig_text = str(payload_messages[-1].get("content") or cleaned_message)
                        payload_messages[-1] = {
                            "role": "user",
                            "content": build_multimodal_user_content(orig_text, encoded_imgs),
                        }
                        attached_visual_count = len(encoded_imgs)
                except Exception as vis_exc:
                    logger.warning("Multimodal image attachment skipped safely: %s", vis_exc)

        # Depth-aware thinking control:
        # - QUICK / brief social turns ALWAYS keep enable_thinking=False for crisp fast replies.
        # - DELIBERATE / DEEP enable hidden thinking ONLY when the active llama-server profile
        #   explicitly configured reasoning_mode in ('auto', 'on') (or engine._enable_thinking=True).
        srv_cfg_cur = getattr(getattr(llama, "server_manager", None), "config", None)
        srv_reasoning_mode = str(getattr(srv_cfg_cur, "reasoning_mode", "off") or "off").strip().lower()
        if intent_decomp.depth_tier == ResponseDepthTier.QUICK or intent_decomp.is_brief_social_or_ack:
            turn_enable_thinking = False
        elif srv_reasoning_mode in ("auto", "on"):
            turn_enable_thinking = True
        else:
            turn_enable_thinking = bool(self._enable_thinking)

        req = BackendGenerateRequest(
            messages=payload_messages,
            max_new_tokens=effective_max_new,
            temperature=effective_temp,
            top_p=self._top_p,
            top_k=self._top_k,
            repetition_penalty=self._repetition_penalty,
            presence_penalty=self._presence_penalty,
            do_sample=self._do_sample,
            enable_thinking=turn_enable_thinking,
            cancel_event=cancel_event,
            thinking_disabled=not turn_enable_thinking,
            seed=seed,
            reuse_prompt_cache=(not self._drop_prompt_cache) and (attached_visual_count == 0),
        )
        self._drop_prompt_cache = False

        tool_rounds = 0
        tool_names_executed: tuple[str, ...] = ()
        llm_tool_traces: tuple[Any, ...] = ()
        registered_tool_names: list[str] = (
            [
                str(t.get("function", {}).get("name", ""))
                for t in self._tool_orchestrator.list_allowed_openai_tools()
                if isinstance(t, dict)
            ]
            if self._tool_orchestrator is not None
            else []
        )
        # Allow Qwen3.5-4B to invoke policy-gated Exa tools directly on open-world turns
        # when Exa is explicitly enabled and deterministic pre-retrieval did not already handle it.
        allow_dynamic_exa_tools = bool(
            exa_configured
            and self._tool_orchestrator is not None
            and ("exa_search" in registered_tool_names or "exa_get_contents" in registered_tool_names)
            and (
                rag_res is None
                or (
                    not getattr(rag_res, "used_external_web", False)
                    and not getattr(rag_res, "external_search_blocked_reason", None)
                    and getattr(rag_res, "route", "none") == "none"
                )
            )
            and strategy.response_scope not in (ResponseScope.SIMPLE_SOCIAL,)
            and trace_scope not in ("specific_attribute", "person_profile_recall", "person_fact_lookup")
            and not retrieved_memory_ids
        )
        try:
            _emit_phase("Menyusun jawaban")

            def _open_gpu_slot() -> Any:
                return (
                    self._gpu_gate.interactive_slot()
                    if self._gpu_gate is not None and hasattr(self._gpu_gate, "interactive_slot")
                    else nullcontext()
                )

            with _open_gpu_slot():
                if (
                    (self._tool_calling_enabled or allow_dynamic_exa_tools)
                    and self._tool_orchestrator is not None
                    and registered_tool_names
                ):
                    orch = self._tool_orchestrator.run(llama, req, enable_tools=True)
                    resp = orch.response
                    tool_rounds = orch.tool_rounds
                    llm_tool_traces = tuple(orch.traces)
                    tool_names_executed = tuple(
                        t.tool_name for t in orch.traces if t.status == "executed"
                    )
                else:
                    resp = llama.generate(req)

            def _checked(text: str) -> str:
                stripped_vis, _ = strip_reasoning_from_content(text)
                stripped_vis = PromptManager.strip_residual_think_tags(stripped_vis)
                return self._check_reply(
                    stripped_vis,
                    strategy=strategy,
                    user_message=cleaned_message,
                    resolved_people=resolved_people_for_turn,
                    people=people_in_talk,
                    history=history,
                    max_questions_override=0 if suppress_direct_fact_questions else None,
                )

            cleaned_reply = _trim_incomplete_tail_if_truncated(
                _checked(resp.content),
                finish_reason=getattr(resp, "finish_reason", None),
            )

            # Bounded Answer Completeness & Perspective Validation (MAX 1 controlled revision)
            validation_passed = True
            validation_missing: tuple[str, ...] = ()
            perspective_passed = True
            perspective_violations: tuple[str, ...] = ()
            revision_count = 0
            should_validate_completeness = bool(
                intent_decomp.depth_tier in (ResponseDepthTier.DELIBERATE, ResponseDepthTier.DEEP)
                and enriched_slots
                and not llama_is_explicit_save
            )
            if should_validate_completeness:
                _emit_phase("Memeriksa kelengkapan")
                used_ext_now = bool(
                    (rag_res is not None and getattr(rag_res, "used_external_web", False))
                    or any(
                        getattr(t, "tool_name", "") in ("exa_search", "exa_get_contents")
                        and getattr(t, "status", "") == "executed"
                        for t in llm_tool_traces
                    )
                )
                has_ext_cits_now = bool(
                    rag_res is not None
                    and any(
                        isinstance(c, dict) and c.get("domain") == "external_web"
                        for c in (getattr(rag_res, "citations", ()) or ())
                    )
                )
                val_res = validate_answer_completeness(
                    cleaned_reply,
                    decomposition=intent_decomp,
                    enriched_slots=enriched_slots,
                    used_external_web=used_ext_now,
                    external_available=exa_configured,
                    has_external_citations=has_ext_cits_now,
                    perspective_context=perspective_ctx,
                )
                validation_passed = val_res.passed
                validation_missing = val_res.missing_slots
                perspective_passed = val_res.perspective_passed
                perspective_violations = val_res.perspective_violations

                if val_res.needs_revision and revision_count < MAX_COMPLETENESS_REVISIONS:
                    revision_count += 1
                    rev_messages = [
                        *payload_messages,
                        {"role": "assistant", "content": cleaned_reply or "(jawaban sebelumnya belum lengkap)"},
                        {"role": "user", "content": val_res.revision_instruction},
                    ]
                    rev_req = BackendGenerateRequest(
                        messages=rev_messages,
                        max_new_tokens=max(effective_max_new, 512),
                        temperature=0.25,
                        top_p=self._top_p,
                        top_k=self._top_k,
                        repetition_penalty=self._repetition_penalty,
                        presence_penalty=self._presence_penalty,
                        do_sample=True,
                        enable_thinking=False,  # Direct bounded repair without burning a second thought budget
                        cancel_event=cancel_event,
                        thinking_disabled=True,
                        seed=seed,
                        reuse_prompt_cache=False,
                    )
                    with _open_gpu_slot():
                        rev_resp = llama.generate(rev_req)
                    rev_text = _trim_incomplete_tail_if_truncated(
                        _checked(rev_resp.content),
                        finish_reason=getattr(rev_resp, "finish_reason", None),
                    )
                    if rev_text:
                        cleaned_reply = rev_text
                        resp = rev_resp
                    val_after = validate_answer_completeness(
                        cleaned_reply,
                        decomposition=intent_decomp,
                        enriched_slots=enriched_slots,
                        used_external_web=used_ext_now,
                        external_available=exa_configured,
                        has_external_citations=has_ext_cits_now,
                        perspective_context=perspective_ctx,
                    )
                    validation_passed = val_after.passed
                    validation_missing = val_after.missing_slots
                    perspective_passed = val_after.perspective_passed
                    perspective_violations = val_after.perspective_violations

                    # Safety net: if even after 1 controlled revision a verified deterministic personal/date
                    # slot was still dropped, append those exact missing deterministic facts cleanly.
                    if not validation_passed and validation_missing:
                        missing_det_slots = [
                            s
                            for s in enriched_slots
                            if s.slot_id in validation_missing and s.deterministic_value
                        ]
                        if missing_det_slots:
                            det_patch = build_deterministic_slot_fallback(missing_det_slots)
                            if det_patch:
                                cleaned_reply = (
                                    f"{cleaned_reply.rstrip()}\n\n{det_patch}"
                                    if cleaned_reply.strip()
                                    else det_patch
                                )
                                val_final = validate_answer_completeness(
                                    cleaned_reply,
                                    decomposition=intent_decomp,
                                    enriched_slots=enriched_slots,
                                    used_external_web=used_ext_now,
                                    external_available=exa_configured,
                                    has_external_citations=has_ext_cits_now,
                                    perspective_context=perspective_ctx,
                                )
                                validation_passed = val_final.passed
                                validation_missing = val_final.missing_slots
                                perspective_passed = val_final.perspective_passed
                                perspective_violations = val_final.perspective_violations
            elif not llama_is_explicit_save and cleaned_reply:
                # Lightweight (<0.2ms) speaker/subject perspective guard on QUICK & single-fact turns;
                # triggers zero extra LLM calls when clean, max 1 controlled revision only on real violation.
                persp_check = check_perspective_consistency(cleaned_reply, perspective_ctx)
                perspective_passed = persp_check.passed
                perspective_violations = persp_check.violation_messages
                if not persp_check.passed and revision_count < MAX_COMPLETENESS_REVISIONS:
                    revision_count += 1
                    rev_messages = [
                        *payload_messages,
                        {"role": "assistant", "content": cleaned_reply},
                        {"role": "user", "content": persp_check.revision_instruction},
                    ]
                    rev_req = BackendGenerateRequest(
                        messages=rev_messages,
                        max_new_tokens=max(effective_max_new, 160),
                        temperature=0.25,
                        top_p=self._top_p,
                        top_k=self._top_k,
                        repetition_penalty=self._repetition_penalty,
                        presence_penalty=self._presence_penalty,
                        do_sample=True,
                        enable_thinking=False,
                        cancel_event=cancel_event,
                        thinking_disabled=True,
                        seed=seed,
                        reuse_prompt_cache=False,
                    )
                    with _open_gpu_slot():
                        rev_resp = llama.generate(rev_req)
                    rev_text = _trim_incomplete_tail_if_truncated(
                        _checked(rev_resp.content),
                        finish_reason=getattr(rev_resp, "finish_reason", None),
                    )
                    if rev_text:
                        cleaned_reply = rev_text
                        resp = rev_resp
                    persp_after = check_perspective_consistency(cleaned_reply, perspective_ctx)
                    perspective_passed = persp_after.passed
                    perspective_violations = persp_after.violation_messages
                    validation_passed = persp_after.passed

            # Guard against verbatim echo of the immediately preceding assistant turn, and
            # against a reply that only asked for what the user told already
            only_asked_again = bool(people_in_talk[0] and resp.content.strip()) and not cleaned_reply
            if only_asked_again or _is_near_duplicate_of_last_assistant(cleaned_reply, history):
                logger.info(
                    "%s on llama.cpp (req=%s); regenerating.",
                    "Reply only asked for known details"
                    if only_asked_again
                    else "Detected near-duplicate of prior assistant turn",
                    request_id[:8],
                )
                retry_built = self._prompt_manager.build_prompt(
                    user_message=cleaned_message,
                    history=None,
                    tokenizer=None,
                    extra_safety_note=assessment.extra_system_instruction,
                    memory_context=memory_context_block,
                    max_memory_tokens=effective_mem_tokens,
                    conversation_guidance=turn_guidance,
                    conversation_context=conv_context_card or None,
                    identity_block=identity.prompt_block if identity else None,
                    reply_language=strategy.reply_language,
                )
                retry_req = BackendGenerateRequest(
                    messages=retry_built.messages,
                    max_new_tokens=effective_max_new,
                    temperature=max(self._temperature, 0.85),
                    top_p=self._top_p,
                    top_k=self._top_k,
                    repetition_penalty=max(self._repetition_penalty, 1.15),
                    presence_penalty=max(self._presence_penalty, 0.5),
                    do_sample=True,
                    enable_thinking=self._enable_thinking,
                    cancel_event=cancel_event,
                    thinking_disabled=not self._enable_thinking,
                )
                retry_resp = llama.generate(retry_req)
                retry_text = _checked(retry_resp.content)
                if retry_text:
                    cleaned_reply = retry_text
                    resp = retry_resp
                elif only_asked_again:
                    cleaned_reply = acknowledge(people_in_talk[0])

            cleaned_reply = enforce_honest_save_confirmation(
                cleaned_reply, llama_sync_batch, is_explicit_save=llama_is_explicit_save
            )
            if identity is not None:
                cleaned_reply = identity.clean_reply(
                    cleaned_reply, user_message=cleaned_message, history=history
                )
            post_check = self._safety.validate_assistant_output(
                cleaned_reply, assessment=assessment
            )
            if self._memory_retriever is not None and hasattr(
                self._memory_retriever, "attach_final_response"
            ):
                try:
                    self._memory_retriever.attach_final_response(
                        request_id,
                        post_check.final_text,
                        conversation_depth=strategy.conversation_level.value,
                        response_scope=strategy.response_scope.value,
                        response_length=strategy.response_length.value,
                        explicit_user_override=strategy.explicit_user_override,
                        response_budget=(
                            strategy.response_budget.summary
                            if strategy.response_budget is not None
                            else ""
                        ),
                        question_budget=effective_q_budget,
                        original_query=cleaned_message,
                        resolution_path="context_assembly_llm",
                    )
                except Exception:
                    pass

            logger.info(
                "Local llama.cpp inference done | req=%s model=%s level=%s len=%s prompt_tok=%d gen_tok=%d tools=%d mem_hits=%d latency=%.1f ms tps=%s vram=%.1f MiB safety_post_ok=%s",
                request_id[:8],
                active_model_id,
                strategy.conversation_level.value,
                strategy.response_length.value,
                resp.prompt_tokens,
                resp.generated_tokens,
                tool_rounds,
                len(retrieved_memory_ids),
                resp.latency_ms,
                resp.tokens_per_second,
                resp.peak_vram_mb or 0.0,
                post_check.passed,
            )

            safe_log(
                status="success",
                latency_ms=resp.latency_ms,
                device=resp.device,
                input_tokens=resp.prompt_tokens,
                output_tokens=resp.generated_tokens,
                tokens_per_second=resp.tokens_per_second,
                peak_vram_mb=resp.peak_vram_mb,
                log_model_id=active_model_id,
                log_backend="llama.cpp",
                log_runtime_version=resp.runtime_version,
                log_model_sha256=resp.model_sha256,
            )

            # EXA-TOOLS-1.1 Sanitized Per-Turn Agentic Tool Diagnostics (zero personal data / API keys)
            rag_tool_calls = tuple(getattr(rag_res, "tool_calls", ()) or ()) if rag_res is not None else ()
            exa_rag_calls = [
                t for t in rag_tool_calls if getattr(t, "tool_name", "") in ("exa_search", "exa_get_contents", "search_external_web_exa")
            ]
            llm_selected_tools = [getattr(t, "tool_name", "") for t in llm_tool_traces if getattr(t, "tool_name", "")]
            exa_llm_traces = [t for t in llm_tool_traces if getattr(t, "tool_name", "") in ("exa_search", "exa_get_contents")]
            exa_search_calls_after = int(getattr(exa_provider, "_session_search_calls", 0) or 0) if exa_provider is not None else 0
            exa_contents_calls_after = int(getattr(exa_provider, "_session_contents_calls", 0) or 0) if exa_provider is not None else 0
            provider_delta = (exa_search_calls_after - exa_search_calls_before) + (exa_contents_calls_after - exa_contents_calls_before)

            blocked_reason = getattr(rag_res, "external_search_blocked_reason", None) if rag_res is not None else None
            provider_error_code: Optional[str] = None
            if blocked_reason:
                br_low = str(blocked_reason).lower()
                if "awaiting_explicit_user_confirmation" in br_low or "awaiting_confirmation" in br_low:
                    provider_error_code = "awaiting_confirmation"
                else:
                    for code_candidate in (
                        "invalid_api_key",
                        "disabled",
                        "missing_api_key",
                        "rate_limited",
                        "timeout",
                        "network_failure",
                        "service_unavailable",
                        "budget_exceeded",
                        "privacy_blocked",
                        "bad_request",
                    ):
                        if code_candidate in br_low:
                            provider_error_code = code_candidate
                            break
                if provider_error_code is None:
                    provider_error_code = str(blocked_reason)[:64]

            used_ext_web_final = bool(
                (rag_res is not None and getattr(rag_res, "used_external_web", False))
                or any(t.status == "executed" for t in exa_llm_traces)
            )
            evidence_count = len(getattr(rag_res, "citations", ()) or ()) if rag_res is not None else 0
            if exa_rag_calls or exa_llm_traces:
                all_statuses = [getattr(t, "status", "") for t in exa_rag_calls] + [getattr(t, "status", "") for t in exa_llm_traces]
                if any(s == "rejected_policy" for s in all_statuses):
                    tool_policy_result = "rejected_policy"
                elif any(s == "rejected_malformed" for s in all_statuses):
                    tool_policy_result = "rejected_malformed"
                elif provider_error_code == "disabled":
                    tool_policy_result = "blocked_disabled"
                elif provider_error_code == "awaiting_confirmation":
                    tool_policy_result = "blocked_permission"
                elif any(s == "executed" for s in all_statuses):
                    tool_policy_result = "executed"
                else:
                    tool_policy_result = all_statuses[-1] or "not_invoked"
            else:
                tool_policy_result = "allowed_standby" if allow_dynamic_exa_tools else "not_invoked"

            permission_granted = bool(
                exa_configured
                and provider_error_code not in ("disabled", "awaiting_confirmation", "missing_api_key")
            )
            provider_call_started = bool(
                provider_delta > 0
                or (
                    bool(exa_rag_calls)
                    and provider_error_code not in ("disabled", "awaiting_confirmation", "missing_api_key")
                )
                or bool(exa_llm_traces)
            )
            provider_call_completed = bool(used_ext_web_final or (provider_delta > 0 and provider_error_code is None))

            exa_turn_diagnostics = {
                "external_search_enabled": exa_enabled,
                "permission_granted": permission_granted,
                "tool_definitions_registered": list(registered_tool_names),
                "tool_selected_by_llm": llm_selected_tools,
                "tool_policy_result": tool_policy_result,
                "provider_call_started": provider_call_started,
                "provider_call_completed": provider_call_completed,
                "provider_error_code": provider_error_code,
                "evidence_count": evidence_count,
                "knowledge_mode": (
                    getattr(rag_res, "knowledge_mode", None)
                    if rag_res is not None
                    else (m67_decision.mode.value if m67_decision is not None else "PERSONAL_ONLY")
                ),
                "knowledge_intent": (
                    getattr(rag_res, "knowledge_intent", "")
                    if rag_res is not None
                    else (m67_decision.intent_type if m67_decision is not None else "")
                ),
                "source_classes": list(
                    getattr(rag_res, "source_classes", ())
                    if rag_res is not None and getattr(rag_res, "source_classes", ())
                    else (
                        ["PERSONAL_MEMORY"]
                        if retrieved_memory_ids
                        else ["MODEL_KNOWLEDGE"]
                    )
                ),
                "evidence_sufficiency": getattr(rag_res, "evidence_sufficiency", None) if rag_res is not None else None,
            }
            logger.info(
                "EXA_TURN_DIAGNOSTICS %s",
                json.dumps(exa_turn_diagnostics, ensure_ascii=False),
            )
            if self._rag_orchestrator is not None and hasattr(self._rag_orchestrator, "record_turn_diagnostics"):
                try:
                    self._rag_orchestrator.record_turn_diagnostics(exa_turn_diagnostics)
                except Exception:
                    pass

            # P0 Privacy-safe Retrieval Diagnostic Trace (IDs, keys, categories, scopes ONLY — zero raw fact values)
            active_prof_id = (
                getattr(
                    getattr(getattr(self._memory_retriever, "manager", None), "active_profile", None),
                    "profile_id",
                    None,
                )
                if self._memory_retriever is not None
                else None
            )
            speaker_role_lbl = (
                identity.speaker.role.value if (identity is not None and getattr(identity, "speaker", None)) else "owner"
            )
            source_classes_active: list[str] = []
            if retrieved_memory_ids or ("multi_slot_fact_lookup" in retrieval_ops) or (birth_schedule is not None):
                source_classes_active.append("PERSONAL_MEMORY")
            if resolved_people_for_turn:
                source_classes_active.append("PERSON_FACT")
                source_classes_active.append("SOCIAL_MEMORY")
            if rag_res is not None and getattr(rag_res, "used_local_knowledge", False):
                source_classes_active.append("LOCAL_KNOWLEDGE")
            if used_ext_web_final:
                source_classes_active.append("EXTERNAL_WEB")
            if not source_classes_active:
                source_classes_active.append("MODEL_KNOWLEDGE")

            sel_fact_ids: list[str] = list(retrieved_memory_ids)
            sel_fact_keys: list[str] = []
            sel_subj_ids: list[str] = []
            excl_reasons: list[str] = []
            cand_count = 0
            if retrieval_trace is not None:
                cand_count = len(getattr(retrieval_trace, "retrieved_candidates", ()) or ())
                for sf in getattr(retrieval_trace, "selected_facts", ()) or ():
                    rid = str(getattr(sf, "record_id", "") or "")
                    fk = str(getattr(sf, "fact_key", "") or "")
                    sid = str(getattr(sf, "subject_id", "") or "")
                    if rid and rid not in sel_fact_ids:
                        sel_fact_ids.append(rid)
                    if fk and fk not in sel_fact_keys:
                        sel_fact_keys.append(fk)
                    if sid and sid not in sel_subj_ids:
                        sel_subj_ids.append(sid)
                for rf in getattr(retrieval_trace, "rejected_facts", ()) or ():
                    rc = str(getattr(rf, "reason_code", "") or "")
                    if rc and rc not in excl_reasons:
                        excl_reasons.append(rc)
            elif not should_retrieve_personal:
                excl_reasons.append(
                    f"retrieval_skipped:{m67_decision.mode.value if m67_decision is not None else strategy.reason}"
                )

            memory_retrieval_trace = {
                "request_id": request_id,
                "active_profile_id": active_prof_id,
                "authorized_scope": speaker_role_lbl,
                "retrieval_executed": bool(self._memory_retriever is not None and should_retrieve_personal),
                "resolution_path": "context_assembly_llm",
                "detected_intent": getattr(retrieval_trace, "detected_intent", None) if retrieval_trace is not None else None,
                "query_scope": getattr(retrieval_trace, "query_scope", None) if retrieval_trace is not None else None,
                "subject_scope": getattr(retrieval_trace, "subject_scope", None) if retrieval_trace is not None else None,
                "candidate_count": cand_count,
                "selected_fact_ids": sel_fact_ids[:16],
                "selected_fact_keys": sel_fact_keys[:16],
                "selected_subject_ids": sel_subj_ids[:8],
                "source_classes": list(dict.fromkeys(source_classes_active)),
                "missing_requested_fact": bool(getattr(retrieval_trace, "missing_requested_fact", False)) if retrieval_trace is not None else False,
                "context_included": bool(memory_context_block),
                "prompt_included": bool(getattr(built, "memory_context_included", False)),
                "exclusion_reasons": excl_reasons[:12],
            }

            prep_elapsed_ms = (time.perf_counter() - prep_start_ts) * 1000.0
            deliberate_tel = DeliberateTurnTelemetry(
                response_depth=intent_decomp.depth_tier.value,
                detected_intent_count=intent_decomp.intent_count,
                required_answer_slots=tuple(s.slot_id for s in enriched_slots),
                retrieval_operations=tuple(dict.fromkeys(retrieval_ops)),
                tool_rounds=tool_rounds + (1 if used_ext_web_final and tool_rounds == 0 else 0),
                validation_passed=validation_passed,
                validation_missing_slots=validation_missing,
                revision_count=revision_count,
                total_preparation_time_ms=round(prep_elapsed_ms, 2),
                thinking_enabled_for_turn=turn_enable_thinking,
                date_calculation_used=birth_schedule is not None,
                phases_executed=tuple([*phases_executed, "Menjawab"]),
                perspective_passed=perspective_passed,
                perspective_violations=perspective_violations,
            ).to_dict()

            final_rag_diag: Optional[dict[str, Any]] = (
                rag_res.to_diagnostics_dict()
                if rag_res is not None and hasattr(rag_res, "to_diagnostics_dict")
                else {}
            )
            if isinstance(final_rag_diag, dict):
                final_rag_diag["exa_turn_diagnostics"] = exa_turn_diagnostics
                final_rag_diag["memory_retrieval_trace"] = memory_retrieval_trace
                final_rag_diag["deliberate_telemetry"] = deliberate_tel

            final_response_text = post_check.final_text
            if used_ext_web_final and rag_res is not None:
                ext_cits = [
                    c for c in (getattr(rag_res, "citations", ()) or ())
                    if isinstance(c, dict) and c.get("domain") == "external_web" and c.get("url")
                ]
                if ext_cits and not any(str(c["url"]) in final_response_text for c in ext_cits):
                    src_lines = [
                        f"- {str(c.get('title') or c.get('source_domain') or 'Sumber web')[:90]}: {c['url']}"
                        for c in ext_cits[:3]
                    ]
                    final_response_text = f"{final_response_text.rstrip()}\n\nSumber web (Exa):\n" + "\n".join(src_lines)

            return InferenceResult(
                response_text=final_response_text,
                latency_ms=resp.latency_ms,
                prompt_tokens=resp.prompt_tokens,
                generated_tokens=resp.generated_tokens,
                peak_vram_mb=resp.peak_vram_mb,
                used_model=True,
                safety_action=assessment.action,
                risk_level=assessment.risk_level,
                thinking_disabled=resp.thinking_disabled,
                model_id=active_model_id,
                device=resp.device,
                dtype=resp.dtype,
                post_safety_override=not post_check.passed,
                request_id=request_id,
                adapter_sha256=None,
                tokens_per_second=resp.tokens_per_second,
                retrieved_memory_ids=retrieved_memory_ids,
                runtime_backend="llama.cpp",
                runtime_version=resp.runtime_version,
                model_sha256=resp.model_sha256,
                tool_rounds=tool_rounds,
                tool_names_executed=tool_names_executed,
                conversation_level=strategy.conversation_level.value,
                response_length_mode=strategy.response_length.value,
                interaction_style=strategy.interaction_style.value,
                question_strategy=strategy.question_strategy.value,
                response_scope=strategy.response_scope.value,
                explicit_user_override=strategy.explicit_user_override,
                precommitted_memory_batch=llama_sync_batch,
                rag_route=getattr(rag_res, "route", None) if rag_res is not None else None,
                rag_citations=getattr(rag_res, "citations", ()) if rag_res is not None else (),
                rag_used_local_knowledge=bool(getattr(rag_res, "used_local_knowledge", False)) if rag_res is not None else False,
                rag_used_visual_reinspection=bool(attached_visual_count > 0 or (rag_res is not None and getattr(rag_res, "used_visual_reinspection", False))),
                rag_used_video_frames=bool(getattr(rag_res, "used_video_frames", False)) if rag_res is not None else False,
                rag_used_external_web=used_ext_web_final,
                rag_diagnostics=final_rag_diag,
                response_depth=intent_decomp.depth_tier.value,
                deliberate_telemetry=deliberate_tel,
            )
        except BackendCancelledError as exc:
            err_elapsed = (time.perf_counter() - start_ts) * 1000.0
            safe_log(
                status="cancelled",
                latency_ms=err_elapsed,
                device=llama.device,
                error_type="InferenceCancelledError",
                log_model_id=active_model_id,
                log_backend="llama.cpp",
                log_runtime_version=llama.runtime_version,
                log_model_sha256=llama.model_sha256,
            )
            raise InferenceCancelledError(str(exc)) from exc
        except (BackendTimeoutError, BackendError) as exc:
            err_elapsed = (time.perf_counter() - start_ts) * 1000.0
            safe_log(
                status="error",
                latency_ms=err_elapsed,
                device=llama.device,
                error_type=type(exc).__name__,
                log_model_id=active_model_id,
                log_backend="llama.cpp",
                log_runtime_version=llama.runtime_version,
                log_model_sha256=llama.model_sha256,
            )
            raise InferenceError(str(exc)) from exc
        except Exception as exc:
            err_elapsed = (time.perf_counter() - start_ts) * 1000.0
            safe_log(
                status="error",
                latency_ms=err_elapsed,
                device=llama.device,
                error_type=type(exc).__name__,
                log_model_id=active_model_id,
                log_backend="llama.cpp",
                log_runtime_version=llama.runtime_version,
                log_model_sha256=llama.model_sha256,
            )
            raise InferenceError(f"Gagal menghasilkan respons llama.cpp: {exc}") from exc
