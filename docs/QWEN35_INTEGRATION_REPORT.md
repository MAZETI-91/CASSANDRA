# CASSANDRA — Qwen3.5-2B Desktop Runtime Integration Report

**Branch:** `feature/qwen35-runtime`  
**Project Root:** `D:\Experiment Area\Project\CASSANDRA`  
**Status:** Code & unit integration complete (`101/101` tests passing); **Qwen3.5-2B remains registered (`status: experimental`) and INACTIVE (`base-qwen3-0.6b` remains active default)** pending Windows Smart App Control resolution for unsigned `llama-server.exe`.

---

## 1. Architecture & Scope Implemented

- **Pluggable Backend Abstraction (`core/backends/`):**
  - `core/backends/base_backend.py`: `InferenceBackend` protocol, `ToolCall`, `BackendGenerateRequest`, `BackendGenerateResponse`, `BackendError` / `BackendTimeoutError` / `BackendCancelledError`.
  - `core/backends/transformers_backend.py`: Thin adapter wrapping existing `ModelLoader` (zero breaking changes to M1–M4.2.1 and zero `.venv` package upgrades).
  - `core/backends/llama_cpp_backend.py`: Zero-dependency stdlib (`http.client` / `json`) client for `POST http://127.0.0.1:<port>/v1/chat/completions`, reasoning/`<think>` stripping, strict tool-call JSON argument parsing, and lightweight `nvidia-smi` VRAM telemetry without importing PyTorch.
  - `core/llama_server_manager.py`: Managed CASSANDRA-owned subprocess controller (`127.0.0.1` loopback-only enforcement, `/health` + `/v1/models` readiness polling, reuse of healthy owned server, foreign-port non-interference, graceful `terminate -> kill` shutdown, WinError 4551 Smart App Control detection, GPU offloaded layer parsing).
  - `core/gguf_inspector.py`: Zero-dependency GGUF v2/v3 binary header reader + streaming SHA-256 verifier (`general.architecture == "qwen35"` check before server start).
  - `core/tool_orchestrator.py`: Policy-gated Python tool execution loop (allowlist + JSON schema validation, malformed JSON rejection, `parallel_tool_calls=False`, strictly bounded `MAX_TOOL_ROUNDS = 3`).
- **Non-Destructive Registry & Monitoring Migration (`v2`):**
  - `continual_learning/experience_store.py`: Non-destructive `monitoring_schema_migrations` v2 adding `runtime_backend`, `quantization`, `model_path`, `model_sha256`, `context_length`, `runtime_version`, `model_status` to `model_registry`, and `runtime_backend`, `runtime_version`, `model_sha256` to `inference_logs`. Existing `data/cassandra.db` rows are untouched.
  - `core/model_registry.py`: Extended `ModelVersion`, GGUF availability checks, and adapter-base incompatibility guard blocking `Qwen3-0.6B` M1/M2 adapters from attaching to `Qwen3.5-2B`.
  - `core/model_monitor.py`: Persists and exports (`CSV`/`JSON`) `runtime_backend`, `runtime_version`, and `model_sha256` strictly metadata-only (never logging raw prompts, responses, or personal memories).
  - `core/inference.py`: Unified pipeline preserving fixed `SafetyGuard`, `PersonalFactResolver`, `MemoryRetriever`, `PromptManager`, single-model VRAM guard (never loading two backends concurrently), and recorded automatic fallback to `base-qwen3-0.6b`.
  - `desktop/main.py` & `desktop/ui/monitoring_dialog.py`: Keeps `_PythonWorkerThread` (`threading.Thread` + FIFO `queue.Queue`, never Qt `QThread`), exposes `Qwen3.5-2B Q4_K_M` in the UI switcher, displays live backend/server status, and ensures `llama-server.exe` is stopped cleanly on app exit.
- **Multimodal Scope Boundary:** Initial scope is strictly **text/chat + function/tool calling**. Local vision/audio is NOT active (`--no-mmproj` passed, no `mmproj` downloaded).

---

## 2. Verified Artifacts (Phase 1)

| Artifact | Verified Source | Size | Verified SHA-256 |
| --- | --- | --- | --- |
| `llama.cpp` CUDA 12.4 binary | `ggml-org/llama.cpp` release **`b12973`** (commit `59b716523f1ba73be12a9f0f51eb4c072b7fa523`, 2026-12-03) — `llama-b12973-bin-win-cuda-12.4-x64.zip` | `358.15 MiB` | `a66111df88e53aef4cfb17309be34b5f368b8a072168efbf8764b49a7dff7aa2` |
| CUDA 12.4 Runtime DLLs | `ggml-org/llama.cpp` release **`b12973`** — `cudart-llama-bin-win-cuda-12.4-x64.zip` | `373.31 MiB` | `8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6` |
| Qwen3.5-2B GGUF (`Q4_K_M`) | `gguf/Qwen3.5-2B-GGUF` (commit `47f5192dcee31b32db0ba0acc04cccef89cb4b2c`, `qwen3.5-2b-Q4_K_M.gguf`) | `1251.38 MiB` (`1,312,164,352` bytes) | `9a3d0aa6c920f096441139b6a254542da855223fdad06855ea00c6c087fd713d` |
| HF Post-Trained Reference | `Qwen/Qwen3.5-2B` | — | Revision SHA: `15852e8c16360a2fea060d615a32b45270f8a8fc` |

**Verified GGUF Header Metadata (`core/gguf_inspector.py`):**
- `general.architecture = "qwen35"`
- `general.file_type = 15` (`Q4_K_M`), `general.quantization_version = 2`
- `qwen35.block_count = 25` (24 language layers + extra block), `qwen35.context_length = 262144`
- `qwen35.ssm.group_count = 16`, `qwen35.ssm.time_step_rank = 16`, `qwen35.ssm.state_size = 128`, `qwen35.full_attention_interval = 4`
- Embedded `tokenizer.chat_template`: present (`tools`, `tool_call`, and `enable_thinking` supported).

**Exact Launch Arguments Configured (`core/llama_server_manager.py`):**
```powershell
D:\Experiment Area\Project\CASSANDRA\tools\llama.cpp\llama-server.exe `
  -m "D:\Experiment Area\Project\CASSANDRA\models\gguf\qwen35-2b\Qwen3.5-2B-Q4_K_M.gguf" `
  --host 127.0.0.1 `
  --port 12345 `
  -ngl 99 `
  -c 4096 `
  -np 1 `
  --jinja `
  -a qwen35-2b-q4-k-m `
  --reasoning off `
  --reasoning-format deepseek `
  --spec-type none `
  -cram 512 `
  -fa auto `
  --no-webui `
  --no-mmproj `
  --log-verbosity 3
```

---

## 3. Phase 5 — Continual Learning Compatibility Analysis (No Training Executed)

1. **Legacy Adapter Incompatibility Enforced:** M1 (`m1-bootstrap-lora`), M2-A (`m2a-naive-lora`), and M2-B (`m2b-replay-lora`) were trained on `Qwen/Qwen3-0.6B` and are **strictly incompatible** with `Qwen/Qwen3.5-2B`. `validate_adapter_compatibility()` in `core/model_registry.py` and `InferenceEngine.switch_model()` / `configure_active_version()` reject any pairing between `Qwen3-0.6B` adapters and `Qwen3.5-2B` (and also verify `adapter_config.json["base_model_name_or_path"]`).
2. **Future Qwen3.5 Training Baseline:**
   - Parent checkpoint: exact post-trained `Qwen/Qwen3.5-2B` at revision SHA `15852e8c16360a2fea060d615a32b45270f8a8fc`.
   - Loss masking: **assistant-only loss masking** (never compute SFT loss on system or user turns).
   - Required provenance metadata per training run: `base_model`, `base_model_revision`, `adapter_config` (rank `r`, `lora_alpha`, `lora_dropout`), `target_modules`, `tokenizer`/`chat_template` version, `dataset_sha256`, `seed`, `optimizer_steps`, `precision`, `metrics`, and for GGUF adapters: target base GGUF `model_id` + `model_sha256`.
   - Kaggle Qwen3.5-2B PEFT smoke test is treated as an early feasibility signal only, not a production adapter.
3. **`convert_lora_to_gguf.py` Compatibility Status at `llama.cpp b12973` (`59b716523`):**
   - **Code-level inspection (`convert_lora_to_gguf.py` + `conversion/qwen.py`):**
     - `Qwen3_5TextModel` is registered for `Qwen3_5ForConditionalGeneration` / `Qwen3_5ForCausalLM` / `Qwen3_5TextModel` (`model_arch = gguf.MODEL_ARCH.QWEN35`).
     - `_LinearAttentionVReorderBase._reorder_v_heads()` (lines 566–576) explicitly handles `LoraTorchTensor` (`hasattr(tensor, "get_lora_A_B")`) for `dim == 0` and `dim == -1`, and `_merge_shared_input()` (line 527) skips merging for LoRA tensors. For `Qwen3.5-2B`, `linear_num_key_heads == linear_num_value_heads == 16`, so V-head reordering is skipped.
     - **Important caveat:** `Qwen3_5TextModel._SHARED_INPUT_MERGES` (lines 761–763) fuses `ATTN_QKV + ATTN_GATE -> ATTN_QKV_GATE` and `SSM_BETA + SSM_ALPHA -> SSM_BETA_ALPHA_CAT` in base GGUF conversion while skipping fusion for LoRA tensors; adapters targeting fused Gated DeltaNet input projections may encounter tensor-name mismatch at runtime unless targeting standard unfused projections or merging via `merge_and_unload()` + `convert_hf_to_gguf.py`.
   - **Runtime conversion & `--lora` load verification:** **NOT YET VERIFIED** (no Qwen3.5 PEFT adapter trained in this task per Phase 5.8, and live `llama-server.exe --lora` verification is blocked by Windows Smart App Control below). Until verified with a real mini adapter smoke test, LoRA runtime integration on `llama.cpp` is NOT claimed complete; Transformers remains available as the adapter fallback path.

---

## 4. Measured Hardware Blocker (Windows Smart App Control)

On this Windows 11 laptop, executing `tools/llama.cpp/llama-server.exe` fails at the OS kernel level before the process starts:

- **Error:** `An Application Control policy has blocked this file` (`WinError 4551`)
- **OS Policy Evidence (read-only inspection):**
  - `HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy\VerifiedAndReputablePolicyState = 1` (Windows Smart App Control **Enforced**)
  - `Win32_DeviceGuard.UsermodeCodeIntegrityPolicyEnforcementStatus = 2` (Enforced)
  - `Get-AuthenticodeSignature tools\llama.cpp\llama-server.exe`: `Status = NotSigned`
  - WinGet package `ggml.llamacpp` (`b12939`) distributes the same unsigned GitHub release archive (`llama-b12939-bin-win-vulkan-x64.zip`).
- **Observed Desktop App Behavior (`scripts/verify_qwen35_live.py`):**
  - `Qwen3.5-2B Q4_K_M` is selectable in `ModelMonitoringDialog` (`availability_ok = true`, `1251 MiB, Q4_K_M`).
  - Attempting to switch to `qwen35-2b-q4-k-m` cleanly catches `WinError 4551`, displays an actionable Indonesian error banner, keeps the desktop app open, automatically rolls back active model to `base-qwen3-0.6b`, and records a `fallback` audit event in `model_switch_events`.
  - Baseline measured hardware headroom during test: RTX 3050 6 GB (`6002 MiB` free VRAM / `0 MiB` used), system RAM `1506–1608 MiB` available out of `11996 MiB` total (IDE open).

### How to Complete Live RTX 3050 Acceptance Once Unblocked

If the user chooses to run a digitally signed `llama-server.exe` build (or adjusts Windows Security → App & browser control → Smart App Control on their machine — note Microsoft requires a clean Windows reinstall to re-enable SAC once turned off):

1. Run the repeatable live verification harness (uses an isolated temporary DB and never modifies `data/cassandra.db`):
   ```powershell
   & "D:\Experiment Area\Project\CASSANDRA\.venv\Scripts\python.exe" "D:\Experiment Area\Project\CASSANDRA\scripts\verify_qwen35_live.py"
   ```
2. Verify all 10 live GUI turns, personal memory grounding, mock tool-call round-trip, VRAM/RAM headroom, and zero raw-text monitoring leak pass.
3. Only after live verification passes, update `default_active_model_id` in `configs/app_config.json` from `"base-qwen3-0.6b"` to `"qwen35-2b-q4-k-m"` and `status` to `"stable"`.
