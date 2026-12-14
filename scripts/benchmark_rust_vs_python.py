"""Benchmark Python vs Rust (PyO3) memory candidate scoring & E2E retrieval (M5.3).

Measures:
1. Pure Python batch (`mode='python'`)
2. Rust single-item PyO3 calls (measures per-item FFI crossing overhead)
3. Rust batch PyO3 (`mode='rust'`, single FFI crossing)
4. End-to-end `MemoryRetriever.retrieve()` (`mode='python'` vs `mode='rust'`)

Uses ONLY synthetic memory data in isolated temporary SQLite databases.
Never touches production `data/cassandra.db`.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_ranker import MemoryRanker
from continual_learning.memory.memory_retriever import (
    MemoryRetriever,
    SQLiteFTS5RetrievalBackend,
    detect_relevant_categories,
    extract_query_tokens,
)
from core.rust_memory_backend import RustMemoryScoringBackend
from scripts.profile_memory_pipeline import _SYNTHETIC_QUERIES, generate_synthetic_items


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _measure(fn, *, warmup: int = 3, runs: int = 21) -> dict[str, float]:
    for _ in range(warmup):
        out = fn()

    wall_ms: list[float] = []
    cpu_ms: list[float] = []
    tracemalloc.start()
    tracemalloc.reset_peak()

    for _ in range(runs):
        t0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        out = fn()
        c1 = time.process_time_ns()
        t1 = time.perf_counter_ns()
        wall_ms.append((t1 - t0) / 1e6)
        cpu_ms.append((c1 - c0) / 1e6)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "median_ms": round(statistics.median(wall_ms), 4),
        "p95_ms": round(_percentile(wall_ms, 95), 4),
        "min_ms": round(min(wall_ms), 4),
        "cpu_median_ms": round(statistics.median(cpu_ms), 4),
        "peak_alloc_kb": round(peak_bytes / 1024.0, 2),
        "_last_len": len(out) if hasattr(out, "__len__") else 0,
    }


def benchmark_size(
    n_records: int,
    py_backend: RustMemoryScoringBackend,
    rs_backend: RustMemoryScoringBackend,
    *,
    runs: int = 21,
) -> dict[str, Any]:
    now_dt = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
    items = generate_synthetic_items(n_records)
    query = _SYNTHETIC_QUERIES[0]
    q_tokens = extract_query_tokens(query)
    q_cats = detect_relevant_categories(query)

    item_cats = [it.category for it in items]
    item_keys = [it.memory_key for it in items]
    item_vals = [it.memory_value for it in items]
    existing_scores = [0.75 if i % 25 == 0 else -1.0 for i in range(n_records)]

    # Verify exact parity before benchmarking
    py_out = py_backend.score_candidates_batch(
        q_tokens, q_cats, item_cats, item_keys, item_vals, existing_scores
    )
    rs_out = rs_backend.score_candidates_batch(
        q_tokens, q_cats, item_cats, item_keys, item_vals, existing_scores
    )
    assert py_out == rs_out, f"Parity mismatch at N={n_records}!"

    # 1. Pure Python batch
    py_batch_stats = _measure(
        lambda: py_backend.score_candidates_batch(
            q_tokens, q_cats, item_cats, item_keys, item_vals, existing_scores
        ),
        warmup=3,
        runs=runs,
    )
    py_batch_stats["records_per_sec"] = round(
        n_records / max(py_batch_stats["median_ms"] / 1000.0, 1e-9), 1
    )

    # 2. Rust single-item PyO3 loop (includes per-item FFI crossing overhead)
    rs_single_stats = _measure(
        lambda: [
            rs_backend.lexical_overlap_score_fields(q_tokens, item_cats[i], item_keys[i], item_vals[i])
            for i in range(n_records)
        ],
        warmup=2,
        runs=max(7, runs // 2),
    )
    rs_single_stats["records_per_sec"] = round(
        n_records / max(rs_single_stats["median_ms"] / 1000.0, 1e-9), 1
    )

    # 3. Rust batch PyO3 (single FFI crossing, includes PyO3 Vec extraction & return)
    rs_batch_stats = _measure(
        lambda: rs_backend.score_candidates_batch(
            q_tokens, q_cats, item_cats, item_keys, item_vals, existing_scores
        ),
        warmup=3,
        runs=runs,
    )
    rs_batch_stats["records_per_sec"] = round(
        n_records / max(rs_batch_stats["median_ms"] / 1000.0, 1e-9), 1
    )

    # 4. End-to-end MemoryRetriever.retrieve() (Python vs Rust) on isolated SQLite DB
    with tempfile.TemporaryDirectory(prefix="cassandra_m53_bench_") as tmpdir:
        db_path = Path(tmpdir) / "bench.db"
        mgr = MemoryManager(db_path=db_path)
        with mgr._transaction() as conn:
            conn.executemany(
                """
                INSERT INTO memory_items (
                    profile_id, memory_id, category, memory_key, memory_value, content_hash, source_request_id,
                    confidence, importance, created_at, updated_at, last_accessed_at,
                    expires_at, status, extraction_method, privacy_class
                ) VALUES (active_profile(), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        it.memory_id,
                        it.category,
                        it.memory_key,
                        it.memory_value,
                        hashlib.sha256(
                            f"{it.category}|{it.memory_key}|{it.memory_value}".encode("utf-8")
                        ).hexdigest(),
                        it.source_request_id,
                        it.confidence,
                        it.importance,
                        it.created_at,
                        it.updated_at,
                        it.last_accessed_at,
                        it.expires_at,
                        it.status,
                        it.extraction_method,
                        it.privacy_class,
                    )
                    for it in items
                ],
            )
            if mgr.fts5_available:
                conn.executemany(
                    """
                    INSERT INTO memory_items_fts (memory_id, category, memory_key, memory_value)
                    VALUES (?, ?, ?, ?)
                    """,
                    [(it.memory_id, it.category, it.memory_key, it.memory_value) for it in items],
                )

        ranker = MemoryRanker()
        r_py = MemoryRetriever(
            mgr, backend=SQLiteFTS5RetrievalBackend(mgr, scoring_backend=py_backend), ranker=ranker
        )
        r_rs = MemoryRetriever(
            mgr, backend=SQLiteFTS5RetrievalBackend(mgr, scoring_backend=rs_backend), ranker=ranker
        )

        # Verify E2E parity
        res_py = r_py.retrieve(query, top_k=5, now_utc=now_dt, record_access=False)
        res_rs = r_rs.retrieve(query, top_k=5, now_utc=now_dt, record_access=False)
        assert res_py.memory_ids == res_rs.memory_ids
        assert res_py.context_block == res_rs.context_block

        e2e_py = _measure(
            lambda: r_py.retrieve(query, top_k=5, now_utc=now_dt, record_access=False),
            warmup=2,
            runs=runs,
        )
        e2e_rs = _measure(
            lambda: r_rs.retrieve(query, top_k=5, now_utc=now_dt, record_access=False),
            warmup=2,
            runs=runs,
        )

        # Also test non-FTS5 / large-scan retrieval (limit=n_records) to measure full-pool scaling
        e2e_scan_py = _measure(
            lambda: r_py.retrieve(
                query,
                top_k=max(5, min(50, n_records // 10)),
                now_utc=now_dt,
                record_access=False,
            ),
            warmup=2,
            runs=max(7, runs // 2),
        )
        e2e_scan_rs = _measure(
            lambda: r_rs.retrieve(
                query,
                top_k=max(5, min(50, n_records // 10)),
                now_utc=now_dt,
                record_access=False,
            ),
            warmup=2,
            runs=max(7, runs // 2),
        )

    batch_speedup = round(py_batch_stats["median_ms"] / max(rs_batch_stats["median_ms"], 1e-6), 2)
    single_speedup = round(py_batch_stats["median_ms"] / max(rs_single_stats["median_ms"], 1e-6), 2)
    e2e_delta_pct = round(
        ((e2e_py["median_ms"] - e2e_rs["median_ms"]) / max(e2e_py["median_ms"], 1e-6)) * 100.0,
        2,
    )
    e2e_scan_delta_pct = round(
        ((e2e_scan_py["median_ms"] - e2e_scan_rs["median_ms"]) / max(e2e_scan_py["median_ms"], 1e-6))
        * 100.0,
        2,
    )

    return {
        "n_records": n_records,
        "parity_exact": True,
        "python_batch": py_batch_stats,
        "rust_single_loop": rs_single_stats,
        "rust_batch": rs_batch_stats,
        "speedup_rust_batch_vs_python": batch_speedup,
        "speedup_rust_single_vs_python": single_speedup,
        "e2e_retrieve_python": e2e_py,
        "e2e_retrieve_rust": e2e_rs,
        "e2e_improvement_pct": e2e_delta_pct,
        "e2e_wide_retrieve_python": e2e_scan_py,
        "e2e_wide_retrieve_rust": e2e_scan_rs,
        "e2e_wide_improvement_pct": e2e_scan_delta_pct,
    }


def main() -> int:
    py_backend = RustMemoryScoringBackend(mode="python")
    rs_backend = RustMemoryScoringBackend(mode="rust")
    print("Rust backend diagnostics:", json.dumps(rs_backend.get_diagnostics().to_dict(), indent=2))

    results = []
    for n in (100, 1000, 10000):
        runs = 21 if n <= 1000 else 9
        print(f"Benchmarking Python vs Rust at N={n} (runs={runs})...")
        results.append(benchmark_size(n, py_backend, rs_backend, runs=runs))

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "rust_diagnostics": rs_backend.get_diagnostics().to_dict(),
        "results": results,
    }
    out_path = PROJECT_ROOT / "data" / "evaluations" / "m53_rust_vs_python_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Saved benchmark results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
