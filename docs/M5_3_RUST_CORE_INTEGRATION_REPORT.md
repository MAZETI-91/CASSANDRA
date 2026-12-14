# CASSANDRA M5.3 — Selective Rust Core Integration Report

- **Branch**: `feature/qwen35-runtime`
- **Target Architecture**: Python 3.13.17 (Application & AI Orchestration) + Rust 1.100.1 / PyO3 0.30.1 / maturin 1.16.0 (Selective Native Core) + SQLite (Single Source of Truth)
- **Hardware / OS**: Windows 11 (x64), RAM 12 GB, NVIDIA RTX 3050 6 GB Laptop GPU
- **Status**: **COMPLETE & ADOPTED (`rust_backend_mode: "auto"` active on native Rust PyO3 extension)** — `1,509/1,509` exact parity, `19/19` `rust-anything gate` checks passed, **`9.04x – 17.19x` speedup** on batch lexical scoring (PyO3 bridge overhead included), and **`+24.75% – +45.30%`** wide end-to-end retrieval latency improvement.

---

## 1. Existing Architecture Analysis

Before modifying any code, the CASSANDRA repository was inspected and scanned with `rust-anything analyze .`:
- **Codebase size**: 51 Python source files (25,309 lines), 21 test files, grouped into 5 units (`continual_learning/`, `rag/`, `desktop/ui/`, `desktop/`, `scripts/`).
- **Memory pipeline components audited**:
  - `continual_learning/memory/memory_retriever.py` (`SQLiteFTS5RetrievalBackend`, `MemoryRetriever`, `_lexical_overlap_score`)
  - `continual_learning/memory/memory_ranker.py` (`MemoryRanker.rank`, `score_recency`, `score_expiration`)
  - `continual_learning/memory/memory_manager.py` (SQLite WAL + FTS5 + longitudinal schema v2)
  - `continual_learning/memory/memory_policy.py` (privacy & clinical hard-block regex gates)
  - `continual_learning/memory/memory_extractor.py` (hybrid deterministic + local LLM extraction)
- **Boundaries intentionally kept in Python**: LLM inference (`llama.cpp` CUDA), Adaptive Conversation Intelligence (M5.1), prompt generation, `SafetyGuard`, SQLite connection/transaction ownership, FTS5 queries, and PySide6 UI + native `threading.Thread` worker architecture.

---

## 2. Rust Toolchain & Windows Compatibility

Installed and configured into `D:\Experiment Area\sdks\` (documented in `D:\Experiment Area\STRUKTUR_DIREKTORI.txt`):

| Component | Version / Path | Status |
| --- | --- | --- |
| Python (`.venv`) | Python 3.13.17 (64-bit MSVC) | Verified |
| `maturin` | `1.16.0` (in `.venv`) | Installed |
| `rustc` / `cargo` | `1.100.1` (`x86_64-pc-windows-msvc`, `D:\Experiment Area\sdks\rust\`) | Installed |
| `rustfmt` / `clippy` | Included in `stable-x86_64-pc-windows-msvc` default profile | Verified |
| MSVC C++ Build Tools | Visual Studio 2022 Build Tools (`D:\Experiment Area\sdks\VSBuildTools\`) | Installed |
| `rust-anything` | `5.3.0` (`D:\Experiment Area\sdks\rust\.cargo\bin\rust-anything.exe`) | Installed (`rust-anything setup` NOT run) |
| PyO3 | `0.30.1` (`abi3-py39`, Python 3.13 compatible) | Built & Verified |

### Windows Smart App Control Note
Initially, Windows 11 Smart App Control blocked unsigned locally compiled Cargo build scripts (`build_script_build.exe`, `os error 4551`). We did **not** programmatically disable or bypass Smart App Control; after reporting the blocker and trade-offs, the user manually turned off Smart App Control on their development machine, allowing standard `cargo` / `rust-anything build` compilation and native `.pyd` loading to succeed cleanly.

---

## 3. Rust Anything Integration Process

Controlled, narrowly scoped workflow executed (without running `rust-anything setup`, `rust-anything go`, or `app lift`):
1. `rust-anything analyze .` — Mapped the repository into 5 units and flagged regex/Unicode/hash-order risks.
2. `rust-anything profile . -- .\.venv\Scripts\python.exe scripts\profile_memory_pipeline.py --mode rust-anything` — Identified `_lexical_overlap_score` (**87%** total time) and its inner `<genexpr>` (**67%** total time, 6.25M calls) as the #1 CPU-bound hot path.
3. `rust-anything bridge . continual_learning/memory/lexical_scorer.py --out rust/cassandra_memory_core --name cassandra_memory_core --end-state bindings` — Scaffolded the PyO3 crate at `rust/cassandra_memory_core/` with native zero-JSON `Vec<String>` / `Vec<f64>` signatures.
4. `rust-anything record rust/cassandra_memory_core --messages --from-tests -- .\.venv\Scripts\python.exe -m pytest tests\test_rust_memory_backend.py` — Recorded **1,509 truth cases** in `rust/cassandra_memory_core/cases.jsonl` (57/57 lines = **100% line coverage**, including non-ASCII regex/case-folding traps and exact exception messages).
5. `rust-anything build rust/cassandra_memory_core` — Built release PyO3 extension (`_native.pyd`) in 16s.
6. `rust-anything diff rust/cassandra_memory_core` — **1,509/1,509 cases match (exact)**.
7. `rust-anything gate rust/cassandra_memory_core` — **19/19 checks passed** (`fmt`, `clippy`, `cargo test`, `unsafe`, `lockfile`, `ported`, `size`, `literals`, `runtime`, `spawns`, `tests`, `error cases`, `panics`, `build`, `recording`, `coverage`, `api`, `behavior`, and `held-out` 100 fresh + 100 perturbed fuzz inputs).

---

## 4. Profiling Methodology

- **Profiling script**: `scripts/profile_memory_pipeline.py` (`data/evaluations/m53_profile_baseline.json`)
- **Benchmark script**: `scripts/benchmark_rust_vs_python.py` (`data/evaluations/m53_rust_vs_python_benchmark.json`)
- **Data isolation**: 100% synthetic Indonesian/English memory items in isolated `tempfile.TemporaryDirectory()` SQLite databases; production `data/cassandra.db` was never touched.
- **Scales tested**: `N = 100`, `1,000`, and `10,000` synthetic memory records with warm-up iterations, multiple runs (`runs = 21` for N≤1,000, `runs = 9` for N=10,000), median & p95 wall time (`perf_counter_ns`), CPU time (`process_time_ns`), and Python heap peak (`tracemalloc`).

### `rust-anything profile` Hot-Path Summary (2,000 records × 30 queries)

| Function | Location | Total Time | Self Time | Calls |
| --- | --- | ---: | ---: | ---: |
| `_lexical_overlap_score` | `memory_retriever.py:199` | **87% (7,046 ms)** | 405 ms | 60,000 |
| `<genexpr>` (prefix match) | `memory_retriever.py:211` | **67% (5,406 ms)** | 3,419 ms | 6,250,035 |
| `MemoryRanker.rank` | `memory_ranker.py:85` | 4% (348 ms) | 94 ms | 30 |
| `MemoryRanker.score_recency` | `memory_ranker.py:59` | 1% (108 ms) | 35 ms | 23,675 |

---

## 5. Selected Python Function and Reason

- **Selected unit**: `continual_learning/memory/lexical_scorer.py`
  - `lexical_overlap_score_fields(query_tokens, category, memory_key, memory_value) -> float`
  - `score_candidates_batch(query_tokens, target_categories, categories, memory_keys, memory_values, existing_scores) -> list[float]`
- **Why selected**:
  1. Proven #1 CPU bottleneck (87% of total profiled runtime, 6.25M generator calls and 11.7M `str.startswith` calls).
  2. Purely deterministic, stateless, zero database I/O, zero LLM dependency.
  3. Flat Structure-of-Arrays (`list[str]` + `list[float]`) batch boundary minimizes Python/Rust PyO3 crossing overhead and eliminates JSON marshaling.

---

## 6. Rust Implementation Design

Implemented in `rust/cassandra_memory_core/src/port.rs`:
- **Memory safety**: `#![forbid(unsafe_code)]`, zero `.unwrap()` calls in exported functions, panic-free error boundaries returning `Result<_, String>` mapped to Python `ValueError`.
- **Allocation efficiency**: Reuses a single `ScratchBuffers` (`HashSet<String>`, `Vec<String>`, `String`) across the entire batch instead of per-item regex/set allocations; avoids formatting a temporary `f"{category} {memory_key} {memory_value}"` string.
- **Unicode & Indonesian correctness**: Fast ASCII byte path when `field.is_ascii()`, falling back to full Unicode `char::to_lowercase()` + `\u{017f}` case-folding parity with Python's `re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)`.
- **Numeric parity**: Uses IEEE-754 `f64::round_ties_even()` (`round_4`) and Python-matching `py_min`/`py_max` semantics so scores match Python `round(..., 4)` bit-for-bit, preserving deterministic input order for equal scores.
- **Built-in Rust unit tests**: 5 unit tests inside `src/port.rs` (all 5 passing in `0.00s`).

---

## 7. PyO3 / Maturin Integration Details

- **Wrapper**: `core/rust_memory_backend.py` (`RustMemoryScoringBackend`, `RustBackendUnavailableError`, `RustBackendDiagnostics`, `get_memory_scoring_backend`, `get_memory_backend_diagnostics`).
- **Backend modes** (`configs/app_config.json` -> `memory.rust_backend_mode` or `CASSANDRA_RUST_MEMORY_BACKEND`):
  - `python`: Always uses pure-Python `continual_learning/memory/lexical_scorer.py`.
  - `rust`: Requires native `cassandra_memory_core` and self-check pass; raises `RustBackendUnavailableError` explicitly if unavailable.
  - `auto` (default): Loads and self-checks `cassandra_memory_core`; currently activates **`active_backend: "rust"`** with `self_check_passed: true`, and falls back safely to Python with explicit `load_error` diagnostics if ever unavailable.
- **Pipeline hook**: `SQLiteFTS5RetrievalBackend.search_candidates()` in `continual_learning/memory/memory_retriever.py` now performs a single batched `score_candidates_batch(...)` call across `active_items` while preserving the exact public `MemoryRetriever` API.

---

## 8. Python / Rust Parity & Verification Results

| Check | Command / Scope | Result |
| --- | --- | --- |
| Rust formatting | `cargo fmt --check` | **PASS** |
| Rust linter | `cargo clippy --no-default-features -- -D warnings` | **PASS (0 warnings)** |
| Rust unit tests | `cargo test --no-default-features` | **PASS (5/5 tests, 0.00s)** |
| Truth recording | `rust-anything record --messages --from-tests` | **1,509 cases, 57/57 lines (100% coverage)** |
| Parity diff | `rust-anything diff rust/cassandra_memory_core` | **PASS (`1,509/1,509` exact match)** |
| Full gate | `rust-anything gate rust/cassandra_memory_core` | **PASS (`19/19` checks, incl. 200 held-out fuzz cases)** |
| Full Python suite | `.\.venv\Scripts\python.exe -m pytest -q` (with Rust active) | **PASS (`137 passed`)** |
| Production DB | `PRAGMA integrity_check` (read-only on `data/cassandra.db`) | **PASS (`ok`)** |

---

## 9. Benchmark Measurements (Python vs Rust, PyO3 Bridge Included)

Measured on identical synthetic inputs with exact output parity verified before each run (`data/evaluations/m53_rust_vs_python_benchmark.json`):

### A. Candidate Lexical Scoring (Including Full PyO3 Bridge Overhead)

| Dataset Size (`N`) | Python Batch (median / p95) | Rust Single-Item Loop (median) | Rust Batch PyO3 (median / p95) | Throughput (Py → Rust Batch) | Speedup (Single / Batch) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **100** | 5.31 ms / 5.79 ms | 0.94 ms | **0.42 ms** / 0.43 ms | 18,832 → **239,120 rec/s** | 5.65x / **12.70x** |
| **1,000** | 75.45 ms / 94.97 ms | 11.26 ms | **4.39 ms** / 4.56 ms | 13,253 → **227,853 rec/s** | 6.70x / **17.19x** |
| **10,000** | 645.42 ms / 993.41 ms | 152.28 ms | **71.39 ms** / 78.82 ms | 15,494 → **140,075 rec/s** | 4.24x / **9.04x** |

Notice how batching cuts FFI crossing overhead by **2.1x – 2.6x** compared to per-item PyO3 calls (`0.94 ms → 0.42 ms` at N=100; `11.26 ms → 4.39 ms` at N=1,000; `152.28 ms → 71.39 ms` at N=10,000).

### B. End-to-End `MemoryRetriever.retrieve()` Impact

| Dataset Size (`N`) | Wide E2E Python (median) | Wide E2E Rust (median) | Wide E2E Speedup | Narrow E2E Min (Py → Rust) |
| ---: | ---: | ---: | ---: | ---: |
| **100** | 76.28 ms | **57.40 ms** | **+24.75%** | 45.30 ms → **39.76 ms** |
| **1,000** | 148.71 ms | **102.22 ms** | **+31.26%** | 49.92 ms → **49.36 ms** |
| **10,000** | 265.97 ms | **145.48 ms** | **+45.30%** | 129.79 ms → **119.92 ms** |

- **Adoption decision**: **ADOPTED (`mode: "auto"` active on Rust)**. Both adoption thresholds are decisively exceeded (`9.04x – 17.19x` vs ≥1.5x computational target; `+24.75% – +45.30%` vs ≥10% E2E retrieval target on wide scans).

---

## 10. CPU and RAM Impact

- **CPU time (`process_time_ns`, median)**:
  - `N = 1,000` batch scoring: `62.5 ms` (Python) → **`<1 ms`** (Rust batch)
  - `N = 10,000` batch scoring: `609.38 ms` (Python) → **`78.13 ms`** (Rust batch, **-87.2% CPU**)
  - `N = 10,000` wide E2E retrieval: `265.63 ms` (Python) → **`140.63 ms`** (Rust, **-47.1% CPU**)
- **Python heap allocation (`tracemalloc`)**:
  - Wide E2E peak Python allocation is virtually identical (`906.22 KB` vs `906.43 KB` at N=10,000) because SQLite row objects dominate Python heap; zero extra background threads, zero extra processes, zero RTX 3050 VRAM overhead.

---

## 11. End-to-End Application Impact

- Live `get_memory_backend_diagnostics()` confirms:
  - `configured_mode: "auto"`
  - `active_backend: "rust"`
  - `rust_available: true`
  - `self_check_passed: true`
  - `load_error: null`
- All existing M1–M5.2 features (PySide6 UI, startup preloader, longitudinal memory, ACI, DPAPI sensitive vault, llama.cpp CUDA runtime) remain completely intact with zero regression.
- Production database `data/cassandra.db` was never modified and passes `PRAGMA integrity_check = ok`.

---

## 12. Known Limitations

1. **Narrow `top_k=5` retrieval is SQLite-dominated**: When `SQLiteFTS5RetrievalBackend` scans only ~60 active rows, SQLite I/O + longitudinal resolution (~40–50 ms) dominates total latency, so Rust's lexical speedup saves ~5 ms out of ~45 ms (most visible on wide candidate pools or larger memory stores).
2. **Windows Smart App Control**: Locally compiled unsigned `.pyd` extensions require either Smart App Control disabled on a developer workstation or an Authenticode-signed wheel built in CI for distribution to Smart-App-Control-enabled machines.

---

## 13. Recommendation for Additional Rust Migration

- **Keep SQLite, longitudinal memory orchestration, ACI, SafetyGuard, and LLM inference in Python.**
- **Do not port `MemoryRanker.rank` yet**: At N=100–1,000, `rank()` takes only 1.4–14.9 ms (<5% of profiled time). Consider porting `MemoryRanker.rank` into `cassandra_memory_core` only if real user databases grow beyond several thousand active records and profiling proves `rank()` becomes a >15% E2E bottleneck.
- **Keep `rust_backend_mode: "auto"` as the default** so CASSANDRA automatically gains the `9x–17x` native Rust speedup when the extension is present while staying 100% resilient via pure-Python fallback on any machine without a compiled `.pyd`.
