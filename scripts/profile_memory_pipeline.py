"""Synthetic profiling workload for CASSANDRA M5.3 Selective Rust Core Integration.

Uses ONLY synthetic memory records in an isolated temporary SQLite database.
Never reads, modifies, or touches production ``data/cassandra.db``.

Usage:
    python scripts/profile_memory_pipeline.py --mode full
    python scripts/profile_memory_pipeline.py --mode rust-anything
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import io
import json
import pstats
import random
import statistics
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryItem, MemoryManager
from continual_learning.memory.memory_policy import MemoryCategory, MemoryPolicy, MemoryStatus
from continual_learning.memory.memory_ranker import MemoryRanker
from continual_learning.memory.memory_retriever import (
    MemoryRetriever,
    SQLiteFTS5RetrievalBackend,
    _lexical_overlap_score,
    detect_relevant_categories,
    extract_query_tokens,
)

_SYNTHETIC_CATEGORIES = [
    MemoryCategory.PROFILE.value,
    MemoryCategory.EDUCATION.value,
    MemoryCategory.WORK.value,
    MemoryCategory.PROJECT.value,
    MemoryCategory.GOAL.value,
    MemoryCategory.PREFERENCE.value,
    MemoryCategory.ROUTINE.value,
    MemoryCategory.TEMPORARY_CONTEXT.value,
]

_SYNTHETIC_TOPICS = [
    ("project", "project.alpha", "Membangun aplikasi analitik lokal berbasis Python dan SQLite untuk riset"),
    ("education", "education.thesis", "Menyusun skripsi tentang sistem rekomendasi adaptif di kampus"),
    ("work", "work.sprint", "Menyiapkan presentasi progres proyek backend bersama tim teknik"),
    ("goal", "goal.q4", "Menyelesaikan prototipe performa tinggi sebelum akhir semester"),
    ("routine", "routine.morning", "Belajar algoritma dan membaca jurnal setiap pagi pukul tujuh"),
    ("preference", "preference.style", "Menyukai jawaban ringkas, langsung ke inti, dan tetap hangat"),
    ("profile", "profile.hobby", "Gemar fotografi jalanan, membaca buku sains, dan menulis catatan harian"),
    ("temporary_context", "temp.deadline", "Ada rapat evaluasi presentasi proyek penting besok sore"),
    ("project", "project.rust_eval", "Mengevaluasi modul native Rust PyO3 untuk akselerasi ranking memori"),
    ("education", "education.course", "Mengambil mata kuliah pemrograman sistem dan basis data terdistribusi"),
]

_SYNTHETIC_QUERIES = [
    "Gimana progres proyek aplikasi analitik dan skripsi kampusku?",
    "Besok ada deadline rapat presentasi penting buat tim teknik",
    "Aku suka jawaban ringkas soal rutinitas belajar pagi dan target semester",
    "Tolong bantu evaluasi performa sistem rekomendasi dan basis data",
    "Ceritain lagi soal hobi fotografi dan catatan harian yang pernah kusimpan",
    "Apa saja rencana proyek riset Rust dan Python yang sedang kukerjakan?",
]


def generate_synthetic_items(count: int, *, seed: int = 20260503) -> list[MemoryItem]:
    """Generate deterministic synthetic MemoryItem records (zero real user data)."""
    rng = random.Random(seed)
    base_now = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
    items: list[MemoryItem] = []

    for i in range(count):
        cat, key_prefix, template_val = _SYNTHETIC_TOPICS[i % len(_SYNTHETIC_TOPICS)]
        age_days = rng.uniform(0.0, 120.0)
        created_dt = base_now - timedelta(days=age_days + rng.uniform(0.0, 5.0))
        updated_dt = base_now - timedelta(days=age_days)

        expires_at: str | None = None
        if cat == MemoryCategory.TEMPORARY_CONTEXT.value:
            # Mix of expired, soon-expiring (<48h), and future-expiring items
            mod = i % 5
            if mod == 0:
                expires_at = (base_now - timedelta(hours=rng.uniform(1.0, 72.0))).isoformat()
            elif mod == 1:
                expires_at = (base_now + timedelta(hours=rng.uniform(2.0, 36.0))).isoformat()
            else:
                expires_at = (base_now + timedelta(days=rng.uniform(3.0, 14.0))).isoformat()

        status = MemoryStatus.ACTIVE.value if (i % 19 != 0) else MemoryStatus.ARCHIVED.value
        items.append(
            MemoryItem(
                memory_id=f"syn_mem_{i:06d}",
                category=cat,
                memory_key=f"{key_prefix}_{i % 97}",
                memory_value=f"{template_val} (varian sintetik #{i}, topik {cat}, indeks {i % 31})",
                source_request_id=f"syn_req_{i:06d}",
                confidence=round(rng.uniform(0.65, 0.99), 4),
                importance=round(rng.uniform(0.30, 0.98), 4),
                created_at=created_dt.isoformat(),
                updated_at=updated_dt.isoformat(),
                last_accessed_at=updated_dt.isoformat(),
                expires_at=expires_at,
                status=status,
                extraction_method="synthetic_benchmark",
                privacy_class="personal_local",
            )
        )
    return items


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def bench_callable(fn, *, warmup: int = 3, runs: int = 15) -> dict[str, float]:
    for _ in range(warmup):
        fn()

    wall_ms: list[float] = []
    cpu_ms: list[float] = []
    tracemalloc.start()
    tracemalloc.reset_peak()

    for _ in range(runs):
        t0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        fn()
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
    }


def profile_size(n_records: int, *, runs: int = 15) -> dict[str, Any]:
    now_dt = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
    items = generate_synthetic_items(n_records)
    ranker = MemoryRanker()
    policy = MemoryPolicy()
    query = _SYNTHETIC_QUERIES[0]
    q_tokens = extract_query_tokens(query)
    q_cats = set(detect_relevant_categories(query))

    # 1. Batch lexical scoring loop (core hot path of candidate scoring)
    def run_lexical_batch():
        scored = []
        for item in items:
            lex = _lexical_overlap_score(q_tokens, item)
            cat_score = 0.52 if item.category in q_cats else 0.0
            combined = max(lex, cat_score)
            if lex > 0 and cat_score > 0:
                combined = min(1.0, lex + 0.20)
            if combined > 0.0:
                scored.append((item, round(combined, 4)))
        return scored

    candidates = run_lexical_batch()
    lex_stats = bench_callable(run_lexical_batch, warmup=2, runs=runs)
    lex_stats["records_per_sec"] = round(n_records / max(lex_stats["median_ms"] / 1000.0, 1e-9), 1)

    # 2. Multi-factor MemoryRanker.rank() over all scored candidates
    rank_stats = bench_callable(
        lambda: ranker.rank(candidates, top_k=10, now_utc=now_dt),
        warmup=2,
        runs=runs,
    )
    rank_stats["candidate_count"] = len(candidates)
    rank_stats["records_per_sec"] = round(
        len(candidates) / max(rank_stats["median_ms"] / 1000.0, 1e-9), 1
    )

    # 3. Combined score + rank pipeline (represents full CPU scoring/ranking stage)
    def run_score_and_rank():
        cands = run_lexical_batch()
        return ranker.rank(cands, top_k=10, now_utc=now_dt)

    combined_stats = bench_callable(run_score_and_rank, warmup=2, runs=runs)
    combined_stats["records_per_sec"] = round(
        n_records / max(combined_stats["median_ms"] / 1000.0, 1e-9), 1
    )

    # 4. Policy evaluation over batch
    sample_policy_items = items[: min(n_records, 500)]
    policy_stats = bench_callable(
        lambda: [
            policy.evaluate(
                category=it.category,
                memory_key=it.memory_key,
                memory_value=it.memory_value,
                confidence=it.confidence,
            )
            for it in sample_policy_items
        ],
        warmup=2,
        runs=max(5, runs // 2),
    )
    policy_stats["evaluated_count"] = len(sample_policy_items)

    # 5. End-to-end MemoryRetriever.retrieve() on isolated temp SQLite DB
    e2e_stats: dict[str, Any] = {}
    if n_records <= 10_000:
        with tempfile.TemporaryDirectory(prefix="cassandra_m53_prof_") as tmpdir:
            db_path = Path(tmpdir) / "synthetic_bench.db"
            mgr = MemoryManager(db_path=db_path)
            # Bulk insert synthetic active memories directly for reproducible setup speed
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
                        [
                            (it.memory_id, it.category, it.memory_key, it.memory_value)
                            for it in items
                        ],
                    )

            retriever = MemoryRetriever(
                mgr,
                backend=SQLiteFTS5RetrievalBackend(mgr),
                ranker=ranker,
                top_k=5,
            )
            e2e_stats = bench_callable(
                lambda: retriever.retrieve(
                    query,
                    top_k=5,
                    now_utc=now_dt,
                    record_access=False,
                ),
                warmup=2,
                runs=runs,
            )
            e2e_stats["queries_per_sec"] = round(
                1000.0 / max(e2e_stats["median_ms"], 1e-6), 1
            )

    return {
        "n_records": n_records,
        "lexical_scoring": lex_stats,
        "ranker_rank": rank_stats,
        "combined_score_and_rank": combined_stats,
        "policy_evaluate_sample": policy_stats,
        "e2e_retrieve": e2e_stats,
    }


def run_rust_anything_workload() -> None:
    """Representative workload designed for `rust-anything profile`."""
    now_dt = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
    items = generate_synthetic_items(2000)
    ranker = MemoryRanker()
    policy = MemoryPolicy()

    for _ in range(5):
        for query in _SYNTHETIC_QUERIES:
            q_tokens = extract_query_tokens(query)
            q_cats = set(detect_relevant_categories(query))
            cands = []
            for item in items:
                lex = _lexical_overlap_score(q_tokens, item)
                cat_score = 0.52 if item.category in q_cats else 0.0
                combined = max(lex, cat_score)
                if lex > 0 and cat_score > 0:
                    combined = min(1.0, lex + 0.20)
                if combined > 0.0:
                    cands.append((item, round(combined, 4)))
            _ = ranker.rank(cands, top_k=8, now_utc=now_dt)

    for it in items[:200]:
        policy.evaluate(
            category=it.category,
            memory_key=it.memory_key,
            memory_value=it.memory_value,
            confidence=it.confidence,
        )
    with tempfile.TemporaryDirectory(prefix="cassandra_m53_ext_") as tmpdir:
        mgr = MemoryManager(db_path=Path(tmpdir) / "ext.db")
        extractor = MemoryExtractor(mgr)
        extractor.extract_candidates(
            "Nama panggilanku Aris, aku sedang mengerjakan proyek analitik Python."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile CASSANDRA memory pipeline (synthetic data only).")
    parser.add_argument(
        "--mode",
        choices=("full", "rust-anything"),
        default="full",
        help="full = 100/1000/10000 scaling report + cProfile; rust-anything = profiler workload",
    )
    parser.add_argument("--out", type=str, default="", help="Optional JSON output path")
    args = parser.parse_args()

    if args.mode == "rust-anything":
        run_rust_anything_workload()
        return 0

    results = []
    for n in (100, 1000, 10000):
        runs = 15 if n <= 1000 else 7
        print(f"Profiling synthetic dataset size N={n} (runs={runs})...")
        results.append(profile_size(n, runs=runs))

    # Capture cProfile breakdown on representative 2000-record workload
    pr = cProfile.Profile()
    pr.enable()
    run_rust_anything_workload()
    pr.disable()
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("tottime")
    ps.print_stats(15)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "dataset_results": results,
        "cprofile_top15_tottime": s.getvalue(),
    }

    print(json.dumps({"dataset_results": results}, indent=2))
    print("\n--- cProfile top 15 by tottime ---")
    print(s.getvalue())

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved profile report to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
