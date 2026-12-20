"""Runtime Model Profiles, Preflight RAM/VRAM Guards & Session Preference Store.

Extends CASSANDRA's existing ModelRegistry + LlamaServerManager architecture
without creating a parallel inference stack or mutating ``data/cassandra.db``:

- Profile A (Production Default): ``qwen35-4b-q4-k-m`` (Qwen3.5-4B Q4_K_M), unchanged.
- Profile B (Experimental Text): ``gemma4-e4b-q4-k-m-text`` (Gemma 4 E4B Q4_K_M,
  mandatory ``--lazy-mode on``, ``--no-mmproj``, provisional RAM >= 3,800 MiB).
- Profile C (Experimental Vision): ``gemma4-e4b-q4-k-m-vision`` (Gemma 4 E4B Q4_K_M +
  ``mmproj-F16.gguf``, mandatory ``--lazy-mode on``, ``--mmproj-offload``,
  ``--image-max-tokens 512``, provisional RAM >= 4,500 MiB, audio UI disabled).

All profile-specific flags remain strictly isolated inside each ``ModelProfile`` so
Gemma flags/templates are NEVER applied globally to Qwen and vice versa.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional

from core.llama_server_manager import LlamaServerConfig
from core.model_loader import MemorySnapshot
from core.model_registry import ModelVersion, resolve_local_path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNTIME_PROFILES_PATH = PROJECT_ROOT / "configs" / "runtime_profiles.json"
DEFAULT_EXPERIMENTAL_PROFILES_PATH = PROJECT_ROOT / "configs" / "experimental_model_profiles.json"
DEFAULT_RUNTIME_PREF_PATH = PROJECT_ROOT / "data" / "runtime_model_pref.json"

GEMMA4_FULL_VRAM_MODEL_ID = "gemma4-e4b-q4-k-m-text-fullvram"
GEMMA4_AUDIO_FULL_VRAM_MODEL_ID = "gemma4-e4b-q4-k-m-audio-fullvram"
PRODUCTION_QWEN_MODEL_ID = "qwen35-4b-q4-k-m"
GEMMA4_TEXT_MODEL_ID = "gemma4-e4b-q4-k-m-text"
GEMMA4_VISION_MODEL_ID = "gemma4-e4b-q4-k-m-vision"

PRIMARY_MODEL_ID = GEMMA4_FULL_VRAM_MODEL_ID
FALLBACK_MODEL_ID = PRODUCTION_QWEN_MODEL_ID
GEMMA4_D3_OVERRIDE_TENSOR = r"token_embd\.weight=CUDA0,per_layer_token_embd\.weight=CUDA0"

# Verified local Gemma 4 E4B artifacts from RUNTIME benchmark reports
GEMMA4_EXPECTED_MODEL_SIZE_BYTES = 4977171584
GEMMA4_EXPECTED_MODEL_SHA256 = (
    "85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87"
)
GEMMA4_EXPECTED_MMPROJ_SIZE_BYTES = 990372672
GEMMA4_EXPECTED_MMPROJ_SHA256 = (
    "ddf46c21d7078e95338cfc22306b19b276a29a5ad089023449dd54d4b6170a51"
)


@dataclass(frozen=True)
class ModelProfile:
    """Complete per-profile runtime, artifact, and preflight specification."""

    model_id: str
    display_name: str
    short_label: str
    tier: str  # "production" | "experimental"
    status: str  # "stable" | "experimental"
    modality: str  # "text" | "vision"
    base_model: str
    base_model_revision: Optional[str]
    runtime_backend: str
    quantization: str
    expected_architecture: Optional[str]
    model_path: str
    model_sha256: Optional[str]
    model_size_bytes: Optional[int] = None
    context_length: int = 4096
    n_gpu_layers: int = 99
    batch_size: Optional[int] = None
    ubatch_size: Optional[int] = None
    parallel_slots: int = 1
    jinja: bool = True
    reasoning_mode: Optional[str] = "off"
    reasoning_format: Optional[str] = None
    reasoning_budget: Optional[int] = None
    reasoning_budget_message: Optional[str] = None
    spec_type: Optional[str] = None
    cache_ram_mib: Optional[int] = 512
    flash_attn: Optional[str] = "auto"
    lazy_mode: Optional[str] = None
    load_mode: Optional[str] = None
    fit_mode: Optional[str] = None
    override_tensor: Optional[str] = None
    no_webui: bool = True
    no_mmproj: bool = True
    mmproj_path: Optional[str] = None
    mmproj_sha256: Optional[str] = None
    mmproj_size_bytes: Optional[int] = None
    mmproj_offload: bool = True
    image_max_tokens: Optional[int] = None
    strict_mmproj: bool = False
    audio_enabled: bool = False
    extra_args: tuple[str, ...] = ()
    min_free_ram_mb: float = 512.0
    min_free_vram_mb: float = 1600.0
    warn_free_ram_mb: float = 384.0
    warn_free_vram_mb: float = 512.0
    preflight_provisional: bool = False
    evaluation_report_path: Optional[str] = None
    experimental_warning: str = ""
    notes: str = ""

    @property
    def is_experimental(self) -> bool:
        return self.tier.strip().lower() in ("experimental", "vision") or self.status.strip().lower() == "experimental"

    @property
    def is_primary(self) -> bool:
        return self.tier.strip().lower() in ("primary", "production") and self.status.strip().lower() == "stable"

    @property
    def is_fallback(self) -> bool:
        return self.tier.strip().lower() == "fallback"

    @property
    def is_production(self) -> bool:
        return not self.is_experimental

    @property
    def is_full_vram(self) -> bool:
        return bool(
            self.load_mode == "dio"
            and self.lazy_mode == "off"
            and self.override_tensor
            and "per_layer_token_embd" in self.override_tensor
        )

    @property
    def supports_vision(self) -> bool:
        return (not self.no_mmproj) and bool(self.mmproj_path) and self.modality.strip().lower() == "vision"

    def format_status_badge(self, *, online: bool, vision_active: Optional[bool] = None) -> str:
        """Build clear active-model badge for UI status bar and monitoring dialog."""
        t_low = self.tier.strip().lower()
        state_tag = "ONLINE" if online else "OFFLINE"
        if t_low == "primary":
            mode_tag = "FULL-VRAM TEXT" if self.is_full_vram else ("VISION" if self.supports_vision else "TEXT MODE")
            return f"{self.short_label} | PRIMARY | {mode_tag} | {state_tag}"
        if t_low == "fallback":
            if online and vision_active:
                return f"{self.short_label} | FALLBACK | VISION | {state_tag}"
            return f"{self.short_label} | FALLBACK | {state_tag}"
        if t_low == "vision":
            mode_tag = "VISION UNAVAILABLE" if (online and vision_active is False) else "HYBRID VISION"
            return f"{self.short_label} | {mode_tag} | {state_tag}"
        if self.is_experimental:
            if self.supports_vision:
                mode_tag = "VISION UNAVAILABLE" if (online and vision_active is False) else "VISION MODE"
            else:
                mode_tag = "TEXT MODE"
            return f"{self.short_label} | EXPERIMENTAL | {mode_tag} | {state_tag}"
        if online and vision_active:
            return f"{self.short_label} | PRODUCTION | VISION | {state_tag}"
        return f"{self.short_label} | PRODUCTION | {state_tag}"

    def to_model_version(self, *, active_status: bool = False) -> ModelVersion:
        """Represent this profile as a ModelVersion compatible with existing controllers."""
        return ModelVersion(
            model_id=self.model_id,
            display_name=self.display_name,
            base_model=self.base_model,
            base_model_revision=self.base_model_revision,
            adapter_path=None,
            adapter_sha256=None,
            training_stage="experimental" if self.is_experimental else "base",
            parent_model_id=None,
            registration_timestamp="",
            evaluation_report_path=self.evaluation_report_path,
            active_status=active_status,
            notes=self.notes,
            runtime_backend=self.runtime_backend,
            quantization=self.quantization,
            model_path=self.model_path,
            model_sha256=self.model_sha256,
            context_length=self.context_length,
            runtime_version=None,
            status=self.status,
        )

    def to_server_config(self, base_config: LlamaServerConfig) -> LlamaServerConfig:
        """Build an isolated LlamaServerConfig strictly scoped to this profile."""
        return replace(
            base_config,
            model_path=self.model_path,
            model_alias=self.model_id,
            expected_architecture=self.expected_architecture,
            expected_sha256=self.model_sha256,
            n_gpu_layers=int(self.n_gpu_layers),
            context_length=int(self.context_length),
            batch_size=self.batch_size,
            ubatch_size=self.ubatch_size,
            parallel_slots=max(1, int(self.parallel_slots)),
            jinja=bool(self.jinja),
            reasoning_mode=self.reasoning_mode,
            reasoning_format=self.reasoning_format,
            reasoning_budget=self.reasoning_budget,
            reasoning_budget_message=self.reasoning_budget_message,
            spec_type=self.spec_type,
            cache_ram_mib=self.cache_ram_mib,
            flash_attn=self.flash_attn,
            lazy_mode=self.lazy_mode,
            load_mode=self.load_mode,
            fit_mode=self.fit_mode,
            override_tensor=self.override_tensor,
            no_webui=bool(self.no_webui),
            no_mmproj=bool(self.no_mmproj),
            mmproj_path=None if self.no_mmproj else self.mmproj_path,
            mmproj_sha256=None if self.no_mmproj else self.mmproj_sha256,
            mmproj_offload=bool(self.mmproj_offload) if not self.no_mmproj else False,
            image_max_tokens=None if self.no_mmproj else self.image_max_tokens,
            strict_mmproj=bool(self.strict_mmproj) if not self.no_mmproj else False,
            extra_args=tuple(self.extra_args),
        )


@dataclass(frozen=True)
class PreflightCheckResult:
    """Measured preflight RAM/VRAM gate outcome for a target ModelProfile."""

    ok: bool
    profile_id: str
    profile_name: str
    ram_available_mb: Optional[float]
    ram_total_mb: Optional[float]
    vram_free_mb: Optional[float]
    vram_used_mb: Optional[float]
    vram_total_mb: Optional[float]
    required_ram_mb: float
    required_vram_mb: float
    provisional: bool
    blocking_reason: Optional[str] = None
    recovery_hint: Optional[str] = None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "profile_id": self.profile_id,
            "profile_name": self.profile_name,
            "ram_available_mb": self.ram_available_mb,
            "ram_total_mb": self.ram_total_mb,
            "vram_free_mb": self.vram_free_mb,
            "vram_used_mb": self.vram_used_mb,
            "vram_total_mb": self.vram_total_mb,
            "required_ram_mb": self.required_ram_mb,
            "required_vram_mb": self.required_vram_mb,
            "provisional": self.provisional,
            "blocking_reason": self.blocking_reason,
            "recovery_hint": self.recovery_hint,
            "warnings": list(self.warnings),
        }


def evaluate_profile_preflight(
    profile: ModelProfile,
    snapshot: MemorySnapshot,
) -> PreflightCheckResult:
    """Evaluate actual host RAM and NVIDIA VRAM against the profile's thresholds.

    Never auto-bypasses insufficient RAM/VRAM. Explains exact measured availability,
    minimum threshold (marking provisional thresholds explicitly), and concrete steps
    to free resources and retry.
    """
    issues: list[str] = []
    warnings: list[str] = []
    prov_tag = " (provisional)" if profile.preflight_provisional else ""

    ram_avail = snapshot.ram_available_mb
    vram_free = snapshot.vram_free_mb

    if ram_avail is not None and ram_avail < profile.min_free_ram_mb:
        deficit = profile.min_free_ram_mb - ram_avail
        issues.append(
            f"RAM bebas saat ini {ram_avail:.0f} MiB, di bawah ambang minimum "
            f"{profile.display_name} sebesar {profile.min_free_ram_mb:.0f} MiB{prov_tag} "
            f"(kurang {deficit:.0f} MiB)."
        )
    elif ram_avail is not None and ram_avail < (profile.min_free_ram_mb + 400.0):
        warnings.append(
            f"Headroom RAM tipis ({ram_avail:.0f} MiB bebas; ambang {profile.min_free_ram_mb:.0f} MiB{prov_tag})."
        )

    if vram_free is not None and vram_free < profile.min_free_vram_mb:
        deficit_v = profile.min_free_vram_mb - vram_free
        issues.append(
            f"VRAM GPU bebas saat ini {vram_free:.0f} MiB, di bawah ambang minimum "
            f"{profile.display_name} sebesar {profile.min_free_vram_mb:.0f} MiB{prov_tag} "
            f"(kurang {deficit_v:.0f} MiB)."
        )
    elif vram_free is not None and vram_free < (profile.min_free_vram_mb + 350.0):
        warnings.append(
            f"Headroom VRAM GPU tipis ({vram_free:.0f} MiB bebas; ambang {profile.min_free_vram_mb:.0f} MiB{prov_tag})."
        )

    if issues:
        hint = (
            "Cara membebaskan memori sebelum mencoba lagi: tutup tab browser/IDE/aplikasi berat, "
            "pastikan proses GPU lain berhenti, atau pilih profil 'Gemma 4 E4B — Experimental / Text' "
            "(butuh RAM lebih rendah dibanding Vision) atau tetap gunakan 'Qwen3.5-4B — Production'."
        )
        return PreflightCheckResult(
            ok=False,
            profile_id=profile.model_id,
            profile_name=profile.display_name,
            ram_available_mb=ram_avail,
            ram_total_mb=snapshot.ram_total_mb,
            vram_free_mb=vram_free,
            vram_used_mb=snapshot.vram_allocated_mb,
            vram_total_mb=snapshot.vram_total_mb,
            required_ram_mb=profile.min_free_ram_mb,
            required_vram_mb=profile.min_free_vram_mb,
            provisional=profile.preflight_provisional,
            blocking_reason=" ".join(issues),
            recovery_hint=hint,
            warnings=tuple(warnings),
        )

    return PreflightCheckResult(
        ok=True,
        profile_id=profile.model_id,
        profile_name=profile.display_name,
        ram_available_mb=ram_avail,
        ram_total_mb=snapshot.ram_total_mb,
        vram_free_mb=vram_free,
        vram_used_mb=snapshot.vram_allocated_mb,
        vram_total_mb=snapshot.vram_total_mb,
        required_ram_mb=profile.min_free_ram_mb,
        required_vram_mb=profile.min_free_vram_mb,
        provisional=profile.preflight_provisional,
        blocking_reason=None,
        recovery_hint=None,
        warnings=tuple(warnings),
    )


def evaluate_runtime_memory_warning(
    profile: Optional[ModelProfile],
    snapshot: MemorySnapshot,
) -> Optional[str]:
    """Return a non-blocking warning when live RAM or VRAM approaches unsafe limits."""
    warn_ram = profile.warn_free_ram_mb if profile is not None else 384.0
    warn_vram = profile.warn_free_vram_mb if profile is not None else 512.0
    parts: list[str] = []
    if snapshot.ram_available_mb is not None and snapshot.ram_available_mb < warn_ram:
        parts.append(
            f"RAM bebas rendah ({snapshot.ram_available_mb:.0f} MiB < {warn_ram:.0f} MiB)"
        )
    if snapshot.vram_free_mb is not None and snapshot.vram_free_mb < warn_vram:
        parts.append(
            f"VRAM bebas rendah ({snapshot.vram_free_mb:.0f} MiB < {warn_vram:.0f} MiB)"
        )
    if not parts:
        return None
    return "Peringatan memori runtime: " + "; ".join(parts) + ". Pertimbangkan menutup aplikasi berat atau kembali ke Qwen3.5-4B."


def check_profile_artifacts(
    profile: ModelProfile,
    *,
    project_root: Optional[Path] = None,
) -> tuple[bool, str]:
    """Check whether a profile's required GGUF (and mmproj for Vision) exist with expected size."""
    root = project_root or PROJECT_ROOT
    model_p = resolve_local_path(profile.model_path, project_root=root)
    if model_p is None or not model_p.is_file():
        return False, f"File model GGUF belum ditemukan di '{profile.model_path}'."
    actual_size = model_p.stat().st_size
    if profile.model_size_bytes is not None and actual_size != int(profile.model_size_bytes):
        return (
            False,
            f"Ukuran file '{model_p.name}' tidak sesuai ({actual_size:,} B != {profile.model_size_bytes:,} B).",
        )

    if profile.supports_vision:
        mm_p = resolve_local_path(profile.mmproj_path, project_root=root)
        if mm_p is None or not mm_p.is_file():
            return False, f"File multimodal projector tidak ditemukan di '{profile.mmproj_path}'."
        mm_size = mm_p.stat().st_size
        if profile.mmproj_size_bytes is not None and mm_size != int(profile.mmproj_size_bytes):
            return (
                False,
                f"Ukuran projector '{mm_p.name}' tidak sesuai ({mm_size:,} B != {profile.mmproj_size_bytes:,} B).",
            )
        return (
            True,
            f"GGUF ({actual_size / (1024**2):.0f} MiB) + mmproj ({mm_size / (1024**2):.0f} MiB) siap",
        )

    return True, f"GGUF lokal siap ({actual_size / (1024**2):.0f} MiB, Text-Only)"


def build_production_qwen_profile(app_config: Optional[dict[str, Any]] = None) -> ModelProfile:
    """Build Profile A (Qwen3.5-4B Production) directly from app_config.json unchanged."""
    cfg = app_config or {}
    lc = cfg.get("llama_cpp", {}) if isinstance(cfg.get("llama_cpp"), dict) else {}
    reg = cfg.get("model_registry", {}) if isinstance(cfg.get("model_registry"), dict) else {}
    model_id = str(
        reg.get("default_active_model_id")
        or lc.get("model_alias")
        or PRODUCTION_QWEN_MODEL_ID
    ).strip()
    no_mmproj = bool(lc.get("no_mmproj", False))
    mmproj_path = (
        str(lc["mmproj_path"]).strip()
        if lc.get("mmproj_path") is not None and str(lc.get("mmproj_path")).strip()
        else None
    )
    has_vision = (not no_mmproj) and bool(mmproj_path)
    return ModelProfile(
        model_id=model_id,
        display_name="Qwen3.5-4B — Production",
        short_label="QWEN3.5-4B",
        tier="production",
        status="stable",
        modality="vision" if has_vision else "text",
        base_model=str(lc.get("base_model", "Qwen/Qwen3.5-4B")),
        base_model_revision="ggml-org/Qwen3.5-4B-GGUF",
        runtime_backend="llama.cpp",
        quantization=str(lc.get("quantization", "Q4_K_M")),
        expected_architecture=lc.get("expected_architecture", "qwen35"),
        model_path=str(lc.get("model_path", "models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf")),
        model_sha256=lc.get("expected_sha256"),
        context_length=int(lc.get("context_length", 4096)),
        n_gpu_layers=int(lc.get("n_gpu_layers", 99)),
        batch_size=int(lc["batch_size"]) if lc.get("batch_size") is not None else None,
        ubatch_size=int(lc["ubatch_size"]) if lc.get("ubatch_size") is not None else None,
        parallel_slots=max(1, int(lc.get("parallel_slots", 1))),
        jinja=bool(lc.get("jinja", True)),
        reasoning_mode=lc.get("reasoning_mode", "off"),
        reasoning_format=lc.get("reasoning_format", "deepseek"),
        spec_type=lc.get("spec_type", "none"),
        cache_ram_mib=(
            int(lc["cache_ram_mib"]) if lc.get("cache_ram_mib") is not None else 512
        ),
        flash_attn=lc.get("flash_attn", "auto"),
        lazy_mode=lc.get("lazy_mode"),
        no_webui=bool(lc.get("no_webui", True)),
        no_mmproj=no_mmproj,
        mmproj_path=mmproj_path,
        mmproj_sha256=lc.get("mmproj_sha256"),
        mmproj_offload=bool(lc.get("mmproj_offload", True)),
        image_max_tokens=(
            int(lc["image_max_tokens"]) if lc.get("image_max_tokens") is not None else 512
        ),
        strict_mmproj=False,
        audio_enabled=False,
        extra_args=tuple(str(x) for x in (lc.get("extra_args") or ())),
        min_free_ram_mb=float(reg.get("min_free_ram_mb", 512.0)),
        min_free_vram_mb=float(reg.get("min_free_vram_mb", 1600.0)),
        warn_free_ram_mb=384.0,
        warn_free_vram_mb=512.0,
        preflight_provisional=False,
        evaluation_report_path="docs/benchmarks/QWEN35_4B_BASELINE.md",
        experimental_warning="",
        notes=(
            "Model produksi default CASSANDRA (Qwen3.5-4B Q4_K_M via llama.cpp CUDA, "
            "33/33 GPU layers, ctx=4096)."
        ),
    )


def _profile_from_dict(raw: dict[str, Any]) -> ModelProfile:
    pre = raw.get("preflight") if isinstance(raw.get("preflight"), dict) else {}
    return ModelProfile(
        model_id=str(raw["model_id"]).strip(),
        display_name=str(raw.get("display_name") or raw["model_id"]).strip(),
        short_label=str(raw.get("short_label") or raw.get("display_name") or raw["model_id"]).strip(),
        tier=str(raw.get("tier", "experimental")).strip().lower(),
        status=str(raw.get("status", "experimental")).strip().lower(),
        modality=str(raw.get("modality", "text")).strip().lower(),
        base_model=str(raw.get("base_model", "google/gemma-4-E4B-it")).strip(),
        base_model_revision=raw.get("base_model_revision"),
        runtime_backend=str(raw.get("runtime_backend", "llama.cpp")).strip().lower(),
        quantization=str(raw.get("quantization", "Q4_K_M")).strip(),
        expected_architecture=raw.get("expected_architecture"),
        model_path=str(raw["model_path"]).strip(),
        model_sha256=raw.get("model_sha256"),
        model_size_bytes=(
            int(raw["model_size_bytes"]) if raw.get("model_size_bytes") is not None else None
        ),
        context_length=int(raw.get("context_length", 4096)),
        n_gpu_layers=int(raw.get("n_gpu_layers", 99)),
        batch_size=int(raw["batch_size"]) if raw.get("batch_size") is not None else None,
        ubatch_size=int(raw["ubatch_size"]) if raw.get("ubatch_size") is not None else None,
        parallel_slots=max(1, int(raw.get("parallel_slots", 1))),
        jinja=bool(raw.get("jinja", True)),
        reasoning_mode=raw.get("reasoning_mode", "off"),
        reasoning_format=raw.get("reasoning_format"),
        reasoning_budget=(
            int(raw["reasoning_budget"]) if raw.get("reasoning_budget") is not None else None
        ),
        reasoning_budget_message=raw.get("reasoning_budget_message"),
        spec_type=raw.get("spec_type"),
        cache_ram_mib=(
            int(raw["cache_ram_mib"]) if raw.get("cache_ram_mib") is not None else 512
        ),
        flash_attn=raw.get("flash_attn", "auto"),
        lazy_mode=raw.get("lazy_mode"),
        load_mode=raw.get("load_mode"),
        fit_mode=raw.get("fit_mode"),
        override_tensor=raw.get("override_tensor"),
        no_webui=bool(raw.get("no_webui", True)),
        no_mmproj=bool(raw.get("no_mmproj", True)),
        mmproj_path=raw.get("mmproj_path"),
        mmproj_sha256=raw.get("mmproj_sha256"),
        mmproj_size_bytes=(
            int(raw["mmproj_size_bytes"]) if raw.get("mmproj_size_bytes") is not None else None
        ),
        mmproj_offload=bool(raw.get("mmproj_offload", True)),
        image_max_tokens=(
            int(raw["image_max_tokens"]) if raw.get("image_max_tokens") is not None else None
        ),
        strict_mmproj=bool(raw.get("strict_mmproj", False)),
        audio_enabled=bool(raw.get("audio_enabled", False)),
        extra_args=tuple(str(x) for x in (raw.get("extra_args") or ())),
        min_free_ram_mb=float(pre.get("min_free_ram_mb", 3800.0)),
        min_free_vram_mb=float(pre.get("min_free_vram_mb", 3200.0)),
        warn_free_ram_mb=float(pre.get("warn_free_ram_mb", 600.0)),
        warn_free_vram_mb=float(pre.get("warn_free_vram_mb", 512.0)),
        preflight_provisional=bool(pre.get("provisional", True)),
        evaluation_report_path=raw.get("evaluation_report_path"),
        experimental_warning=str(raw.get("experimental_warning") or ""),
        notes=str(raw.get("notes") or ""),
    )


def default_experimental_profiles() -> tuple[ModelProfile, ...]:
    """Built-in verified Gemma 4 E4B experimental profiles (Text & Vision)."""
    return (
        ModelProfile(
            model_id=GEMMA4_TEXT_MODEL_ID,
            display_name="Gemma 4 E4B — Experimental / Text",
            short_label="GEMMA 4 E4B",
            tier="experimental",
            status="experimental",
            modality="text",
            base_model="google/gemma-4-E4B-it",
            base_model_revision="unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3",
            runtime_backend="llama.cpp",
            quantization="Q4_K_M",
            expected_architecture="gemma4",
            model_path="models/gguf/gemma4-e4b/gemma-4-E4B-it-Q4_K_M.gguf",
            model_sha256=GEMMA4_EXPECTED_MODEL_SHA256,
            model_size_bytes=GEMMA4_EXPECTED_MODEL_SIZE_BYTES,
            context_length=4096,
            n_gpu_layers=99,
            batch_size=512,
            ubatch_size=256,
            parallel_slots=1,
            jinja=True,
            reasoning_mode="off",
            reasoning_format=None,
            spec_type=None,
            cache_ram_mib=512,
            flash_attn="auto",
            lazy_mode="on",
            no_webui=True,
            no_mmproj=True,
            mmproj_path=None,
            mmproj_sha256=None,
            mmproj_offload=False,
            image_max_tokens=None,
            strict_mmproj=False,
            audio_enabled=False,
            min_free_ram_mb=3800.0,
            min_free_vram_mb=3200.0,
            warn_free_ram_mb=600.0,
            warn_free_vram_mb=512.0,
            preflight_provisional=True,
            evaluation_report_path="docs/benchmarks/GEMMA4_E4B_Q4KM.md",
            experimental_warning=(
                "Model eksperimental (Text-Only). Memerlukan --lazy-mode on dan RAM bebas "
                ">= 3.800 MiB (provisional). Vision tidak aktif pada profil ini."
            ),
            notes="Gemma 4 E4B Q4_K_M (Experimental Text-Only, --lazy-mode on, ctx=4096).",
        ),
        ModelProfile(
            model_id=GEMMA4_VISION_MODEL_ID,
            display_name="Gemma 4 E4B — Experimental / Vision",
            short_label="GEMMA 4 E4B",
            tier="experimental",
            status="experimental",
            modality="vision",
            base_model="google/gemma-4-E4B-it",
            base_model_revision="unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3",
            runtime_backend="llama.cpp",
            quantization="Q4_K_M",
            expected_architecture="gemma4",
            model_path="models/gguf/gemma4-e4b/gemma-4-E4B-it-Q4_K_M.gguf",
            model_sha256=GEMMA4_EXPECTED_MODEL_SHA256,
            model_size_bytes=GEMMA4_EXPECTED_MODEL_SIZE_BYTES,
            context_length=4096,
            n_gpu_layers=99,
            batch_size=512,
            ubatch_size=256,
            parallel_slots=1,
            jinja=True,
            reasoning_mode="off",
            reasoning_format=None,
            spec_type=None,
            cache_ram_mib=512,
            flash_attn="auto",
            lazy_mode="on",
            no_webui=True,
            no_mmproj=False,
            mmproj_path="models/gguf/gemma4-e4b/mmproj-F16.gguf",
            mmproj_sha256=GEMMA4_EXPECTED_MMPROJ_SHA256,
            mmproj_size_bytes=GEMMA4_EXPECTED_MMPROJ_SIZE_BYTES,
            mmproj_offload=True,
            image_max_tokens=512,
            strict_mmproj=True,
            audio_enabled=False,
            min_free_ram_mb=4500.0,
            min_free_vram_mb=4400.0,
            warn_free_ram_mb=650.0,
            warn_free_vram_mb=512.0,
            preflight_provisional=True,
            evaluation_report_path="docs/benchmarks/GEMMA4_E4B_Q4KM.md",
            experimental_warning=(
                "Model eksperimental (Vision Mode). Memuat mmproj-F16 (~944 MiB, peak VRAM ~4,34 GiB) "
                "dan membutuhkan RAM bebas >= 4.500 MiB (provisional). Audio tidak diaktifkan."
            ),
            notes="Gemma 4 E4B Q4_K_M + mmproj-F16 (Experimental Vision, --lazy-mode on, audio OFF).",
        ),
    )


def build_gemma4_audio_fullvram_profile(primary: Optional[ModelProfile] = None) -> ModelProfile:
    """Build on-demand Gemma 4 E4B Full-VRAM + CPU-projector Native Audio/Vision profile.

    Preserves the exact verified Full-VRAM D3 GPU tensor layout (0 MiB extra VRAM) while
    attaching ``mmproj-F16.gguf`` with ``--no-mmproj-offload`` so Gemma 4's native audio
    encoder handles local Indonesian/English STT (~0.85s) without installing another model.
    """
    if primary is not None and primary.expected_architecture == "gemma4" and primary.is_full_vram:
        return replace(
            primary,
            model_id=GEMMA4_AUDIO_FULL_VRAM_MODEL_ID,
            display_name="Gemma 4 E4B — Full VRAM + Native Audio",
            modality="multimodal",
            no_mmproj=False,
            mmproj_path="models/gguf/gemma4-e4b/mmproj-F16.gguf",
            mmproj_sha256=GEMMA4_EXPECTED_MMPROJ_SHA256,
            mmproj_size_bytes=GEMMA4_EXPECTED_MMPROJ_SIZE_BYTES,
            mmproj_offload=False,
            image_max_tokens=512,
            strict_mmproj=True,
            audio_enabled=True,
            min_free_ram_mb=1500.0,
            min_free_vram_mb=5200.0,
            warn_free_ram_mb=550.0,
            warn_free_vram_mb=400.0,
            notes=(
                "On-demand Gemma 4 E4B Full-VRAM D3 + CPU mmproj-F16 (--no-mmproj-offload): "
                "native audio STT + vision with ~4.98 GiB VRAM (0 MiB extra VRAM) and ~1.5-1.8 GiB RAM."
            ),
        )
    return ModelProfile(
        model_id=GEMMA4_AUDIO_FULL_VRAM_MODEL_ID,
        display_name="Gemma 4 E4B — Full VRAM + Native Audio",
        short_label="GEMMA 4 E4B",
        tier="primary",
        status="experimental",
        modality="multimodal",
        base_model="google/gemma-4-E4B-it",
        base_model_revision="unsloth/gemma-4-E4B-it-GGUF@bfc15c382204943c3a8fff0c750b94ae2364d7a3",
        runtime_backend="llama.cpp",
        quantization="Q4_K_M",
        expected_architecture="gemma4",
        model_path="models/gguf/gemma4-e4b/gemma-4-E4B-it-Q4_K_M.gguf",
        model_size_bytes=GEMMA4_EXPECTED_MODEL_SIZE_BYTES,
        model_sha256=GEMMA4_EXPECTED_MODEL_SHA256,
        context_length=4096,
        n_gpu_layers=99,
        batch_size=256,
        ubatch_size=128,
        parallel_slots=1,
        jinja=True,
        reasoning_mode="off",
        reasoning_format=None,
        spec_type=None,
        cache_ram_mib=512,
        flash_attn="auto",
        lazy_mode="off",
        load_mode="dio",
        fit_mode="off",
        override_tensor=GEMMA4_D3_OVERRIDE_TENSOR,
        no_webui=True,
        no_mmproj=False,
        mmproj_path="models/gguf/gemma4-e4b/mmproj-F16.gguf",
        mmproj_sha256=GEMMA4_EXPECTED_MMPROJ_SHA256,
        mmproj_size_bytes=GEMMA4_EXPECTED_MMPROJ_SIZE_BYTES,
        mmproj_offload=False,
        image_max_tokens=512,
        strict_mmproj=True,
        audio_enabled=True,
        min_free_ram_mb=1500.0,
        min_free_vram_mb=5200.0,
        warn_free_ram_mb=550.0,
        warn_free_vram_mb=400.0,
    )


class ModelProfileCatalog:
    """Unified catalog of Production default + optional Experimental model profiles.

    Session override semantics:
    - Fresh application launch ALWAYS defaults to Production Qwen3.5-4B unless the
      owner explicitly opted into remembering another profile in ``runtime_model_pref.json``.
    - Never alters ``data/cassandra.db`` schema or promotes experimental models to default.
    """

    def __init__(
        self,
        production_profile: ModelProfile,
        experimental_profiles: tuple[ModelProfile, ...] = (),
        *,
        fallback_profile: Optional[ModelProfile] = None,
        vision_profile_id: Optional[str] = GEMMA4_VISION_MODEL_ID,
        project_root: Optional[Path] = None,
        pref_path: Optional[Path] = None,
    ) -> None:
        self._project_root = project_root or PROJECT_ROOT
        self._pref_path = pref_path or (self._project_root / "data" / "runtime_model_pref.json")
        self._production = production_profile
        self._fallback = fallback_profile or production_profile
        self._vision_profile_id = vision_profile_id
        self._profiles: dict[str, ModelProfile] = {production_profile.model_id: production_profile}
        for prof in experimental_profiles:
            if prof.model_id and prof.model_id not in self._profiles:
                self._profiles[prof.model_id] = prof
        if self._fallback.model_id not in self._profiles:
            self._profiles[self._fallback.model_id] = self._fallback

    @classmethod
    def from_app_config(
        cls,
        app_config: Optional[dict[str, Any]] = None,
        *,
        project_root: Optional[Path] = None,
        experimental_config_path: Optional[Path] = None,
        runtime_profiles_path: Optional[Path] = None,
        pref_path: Optional[Path] = None,
    ) -> "ModelProfileCatalog":
        root = project_root or PROJECT_ROOT
        qwen_base = build_production_qwen_profile(app_config)

        # Milestone 1 Gemma-First Runtime: load configs/runtime_profiles.json when no
        # explicit legacy experimental_config_path override is provided.
        rt_path = runtime_profiles_path or (root / "configs" / "runtime_profiles.json")
        if experimental_config_path is None and rt_path.is_file():
            try:
                raw = json.loads(rt_path.read_text(encoding="utf-8"))
                items = raw.get("profiles") if isinstance(raw, dict) else None
                if isinstance(items, list) and items:
                    parsed = [
                        _profile_from_dict(item)
                        for item in items
                        if isinstance(item, dict) and item.get("model_id") and item.get("model_path")
                    ]
                    primary_id = str(raw.get("primary_model_id") or GEMMA4_FULL_VRAM_MODEL_ID).strip()
                    vision_id = str(raw.get("vision_model_id") or GEMMA4_VISION_MODEL_ID).strip()
                    qwen_fb = replace(
                        qwen_base,
                        display_name="Qwen3.5-4B — Fallback",
                        tier="fallback",
                        status="stable",
                        notes="Preserved stable Qwen3.5-4B Q4_K_M fallback profile (Vision + Text, 33/33 GPU layers, ctx=4096).",
                    )
                    by_id = {p.model_id: p for p in parsed}
                    primary = by_id.get(primary_id) or qwen_fb
                    ordered_others: list[ModelProfile] = []
                    for p in parsed:
                        if p.model_id != primary.model_id:
                            ordered_others.append(p)
                    if qwen_fb.model_id != primary.model_id:
                        # Place Qwen fallback right after Vision profile for clear UX hierarchy
                        insert_at = 1 if (ordered_others and ordered_others[0].model_id == vision_id) else 0
                        ordered_others.insert(insert_at, qwen_fb)
                    return cls(
                        production_profile=primary,
                        experimental_profiles=tuple(ordered_others),
                        fallback_profile=qwen_fb,
                        vision_profile_id=vision_id,
                        project_root=root,
                        pref_path=pref_path,
                    )
            except Exception as exc:
                logger.warning("Could not parse runtime_profiles.json (%s); falling back to legacy profiles.", exc)

        exp_path = experimental_config_path or (root / "configs" / "experimental_model_profiles.json")
        exp_profiles: list[ModelProfile] = []
        if exp_path.is_file():
            try:
                raw = json.loads(exp_path.read_text(encoding="utf-8"))
                items = raw.get("experimental_profiles") if isinstance(raw, dict) else None
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict) and item.get("model_id") and item.get("model_path"):
                            exp_profiles.append(_profile_from_dict(item))
            except Exception as exc:
                logger.warning("Could not parse experimental_model_profiles.json (%s); using defaults.", exc)

        if not exp_profiles:
            exp_profiles = list(default_experimental_profiles())

        return cls(
            production_profile=qwen_base,
            experimental_profiles=tuple(exp_profiles),
            fallback_profile=qwen_base,
            vision_profile_id=GEMMA4_VISION_MODEL_ID,
            project_root=root,
            pref_path=pref_path,
        )

    @property
    def project_root(self) -> Path:
        return self._project_root

    @property
    def primary_profile(self) -> ModelProfile:
        return self._production

    @property
    def production_profile(self) -> ModelProfile:
        return self._production

    @property
    def fallback_profile(self) -> ModelProfile:
        return self._fallback

    @property
    def vision_profile(self) -> Optional[ModelProfile]:
        if self._vision_profile_id:
            p = self.get_profile(self._vision_profile_id)
            if p is not None:
                return p
        for p in self._profiles.values():
            if p.supports_vision:
                return p
        return None

    @property
    def audio_full_vram_profile(self) -> ModelProfile:
        """On-demand Gemma 4 E4B Full-VRAM D3 + CPU mmproj profile for native local STT."""
        base = self.get_profile(GEMMA4_FULL_VRAM_MODEL_ID) or self._production
        return build_gemma4_audio_fullvram_profile(base)

    def list_profiles(self) -> list[ModelProfile]:
        """Return ordered profiles: Primary first, then Vision, Fallback, and optional profiles."""
        return list(self._profiles.values())

    def get_profile(self, model_id: Optional[str]) -> Optional[ModelProfile]:
        if not model_id:
            return None
        key = str(model_id).strip()
        if key == GEMMA4_AUDIO_FULL_VRAM_MODEL_ID:
            return self.audio_full_vram_profile
        return self._profiles.get(key)

    def resolve_startup_profile(self) -> ModelProfile:
        """Resolve which profile to boot on fresh launch (Primary default unless explicitly remembered)."""
        remembered, model_id = self.read_remembered_selection()
        if remembered and model_id:
            prof = self.get_profile(model_id)
            if prof is not None:
                avail, _ = check_profile_artifacts(prof, project_root=self._project_root)
                if avail:
                    return prof
        avail_primary, _ = check_profile_artifacts(self._production, project_root=self._project_root)
        if avail_primary:
            return self._production
        return self._fallback

    def read_remembered_selection(self) -> tuple[bool, Optional[str]]:
        """Read optional opt-in remembered model choice (default: False -> always Production)."""
        if not self._pref_path.is_file():
            return False, None
        try:
            data = json.loads(self._pref_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and bool(data.get("remember_selection", False)):
                mid = str(data.get("model_id") or "").strip() or None
                if mid and mid in self._profiles:
                    return True, mid
        except Exception:
            pass
        return False, None

    def save_remembered_selection(self, *, remember: bool, model_id: Optional[str]) -> None:
        """Persist or clear the optional opt-in startup override without touching app_config or DB."""
        try:
            self._pref_path.parent.mkdir(parents=True, exist_ok=True)
            if not remember or not model_id or model_id == self._production.model_id:
                payload = {
                    "remember_selection": False,
                    "model_id": self._production.model_id,
                }
            else:
                payload = {
                    "remember_selection": True,
                    "model_id": str(model_id).strip(),
                }
            self._pref_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        except Exception as exc:
            logger.warning("Could not persist runtime model preference: %s", exc)
