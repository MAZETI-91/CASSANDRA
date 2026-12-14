"""Benchmark A — Text Retrieval: EmbeddingGemma 2 (270M & 740M) vs M6.1 Baseline (EmbeddingGemma-300M Q8_0).

Strict scientific comparability:
- Imports the EXACT UNMODIFIED 40-query M6.1 dataset (25 synthetic personal memories,
  8 synthetic TXT/MD/PDF/DOCX documents -> 14 chunks, 20 personal + 20 document queries)
  directly from `scripts/benchmark_m61_embeddings.py`.
- Runs each model configuration in a clean isolated child subprocess so Peak RSS RAM and
  GPU VRAM measurements have zero cross-contamination.
- Evaluates 768d native + MRL 512d and 256d truncation.
- Stores derived vectors into isolated `experiments/embeddinggemma2/benchmark_index.db`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import psutil

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EXP_DIR))

from benchmark_index import BenchmarkVectorIndex
from rag.knowledge_ingestor import LocalKnowledgeIngestor
from rag.vector_store import RagIndexStore
from scripts.benchmark_m61_embeddings import (
    DOCUMENT_QUERIES,
    PERSONAL_QUERIES,
    SYNTHETIC_MEMORIES,
    _build_synthetic_knowledge_dir,
    _compute_ir_metrics,
)

MODEL_MANIFEST_PATH = EXP_DIR / "model_manifest.json"
M61_BASELINE_JSON = PROJECT_ROOT / "data" / "evaluations" / "m61_embedding_benchmark_results.json"
BENCH_DB_PATH = EXP_DIR / "benchmark_index.db"
OUT_DIR = EXP_DIR / "outputs"
OUT_JSON = OUT_DIR / "benchmark_a_text_results.json"

CONFIG_SPECS: dict[str, dict[str, Any]] = {
    "eg2_text_270m_cpu_fp32": {
        "label": "EmbeddingGemma 2 Text-Only 270M (CPU FP32)",
        "device": "cpu",
        "dtype": "float32",
        "config_kwargs": {"vision_config": None, "audio_config": None},
    },
    "eg2_text_270m_cpu_bf16": {
        "label": "EmbeddingGemma 2 Text-Only 270M (CPU BF16)",
        "device": "cpu",
        "dtype": "bfloat16",
        "config_kwargs": {"vision_config": None, "audio_config": None},
    },
    "eg2_text_270m_cuda_bf16": {
        "label": "EmbeddingGemma 2 Text-Only 270M (CUDA BF16)",
        "device": "cuda",
        "dtype": "bfloat16",
        "config_kwargs": {"vision_config": None, "audio_config": None},
    },
    "eg2_full_740m_cpu_bf16": {
        "label": "EmbeddingGemma 2 Full 740M Text-Path (CPU BF16)",
        "device": "cpu",
        "dtype": "bfloat16",
        "config_kwargs": {},
    },
    "eg2_full_740m_cuda_bf16": {
        "label": "EmbeddingGemma 2 Full 740M Text-Path (CUDA BF16)",
        "device": "cuda",
        "dtype": "bfloat16",
        "config_kwargs": {},
    },
}


def _vram_used_mb() -> float:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            return round(float(r.stdout.strip().splitlines()[0]), 2)
    except Exception:
        pass
    return -1.0


def _truncate_and_normalize(mat: np.ndarray, dim: int) -> np.ndarray:
    sub = mat[:, :dim].astype(np.float32, copy=True)
    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    norms = np.where(norms <= 1e-12, 1.0, norms)
    return sub / norms


def _evaluate_matrix(
    *,
    mem_embs: np.ndarray,
    doc_embs: np.ndarray,
    doc_filenames: Sequence[str],
    pq_embs: np.ndarray,
    dq_embs: np.ndarray,
    dims: int,
) -> dict[str, Any]:
    m_mat = _truncate_and_normalize(mem_embs, dims)
    d_mat = _truncate_and_normalize(doc_embs, dims)
    pq_mat = _truncate_and_normalize(pq_embs, dims)
    dq_mat = _truncate_and_normalize(dq_embs, dims)

    p_ranks: list[int | None] = []
    d_ranks: list[int | None] = []
    margins: list[float] = []
    by_kind: dict[str, list[int | None]] = {
        "paraphrase": [],
        "colloquial_id": [],
        "hard_negative": [],
        "mixed_iden": [],
        "exact": [],
    }
    p_misses: list[dict[str, Any]] = []
    d_misses: list[dict[str, Any]] = []

    p_sims = pq_mat @ m_mat.T
    for idx, item in enumerate(PERSONAL_QUERIES):
        order = np.argsort(-p_sims[idx])
        top5_ids = [SYNTHETIC_MEMORIES[int(i)]["id"] for i in order[:5]]
        top3 = [(SYNTHETIC_MEMORIES[int(i)]["id"], round(float(p_sims[idx, int(i)]), 4)) for i in order[:3]]
        rank = (top5_ids.index(item["expected"]) + 1) if item["expected"] in top5_ids else None
        p_ranks.append(rank)
        by_kind[item["kind"]].append(rank)
        if rank == 1 and len(order) >= 2:
            margins.append(float(p_sims[idx, int(order[0])] - p_sims[idx, int(order[1])]))
        if rank != 1:
            p_misses.append({"query": item["q"], "kind": item["kind"], "expected": item["expected"], "rank": rank, "top3": top3})

    d_sims = dq_mat @ d_mat.T
    for idx, item in enumerate(DOCUMENT_QUERIES):
        order = np.argsort(-d_sims[idx])
        seen_files: list[str] = []
        seen_sims: list[float] = []
        for i in order:
            fn = doc_filenames[int(i)]
            if fn not in seen_files:
                seen_files.append(fn)
                seen_sims.append(float(d_sims[idx, int(i)]))
            if len(seen_files) >= 5:
                break
        rank = (seen_files.index(item["expected_file"]) + 1) if item["expected_file"] in seen_files else None
        d_ranks.append(rank)
        by_kind[item["kind"]].append(rank)
        if rank == 1 and len(seen_sims) >= 2:
            margins.append(seen_sims[0] - seen_sims[1])
        if rank != 1:
            d_misses.append({
                "query": item["q"],
                "kind": item["kind"],
                "expected_file": item["expected_file"],
                "rank": rank,
                "top3": list(zip(seen_files[:3], [round(s, 4) for s in seen_sims[:3]])),
            })

    return {
        "dims": dims,
        "avg_top1_top2_margin": round(statistics.mean(margins), 4) if margins else 0.0,
        "metrics_overall": _compute_ir_metrics([*p_ranks, *d_ranks]),
        "metrics_personal": _compute_ir_metrics(p_ranks),
        "metrics_documents": _compute_ir_metrics(d_ranks),
        "metrics_by_query_kind": {k: _compute_ir_metrics(v) for k, v in by_kind.items()},
        "personal_misses": p_misses,
        "document_misses": d_misses,
    }


def _extract_exact_m61_chunks() -> list[dict[str, str]]:
    """Produce the exact same 14 document chunks as scripts/benchmark_m61_embeddings.py."""
    with tempfile.TemporaryDirectory(prefix="eg2_m61_docs_") as td:
        tmp = Path(td)
        know_dir = tmp / "knowledge"
        _build_synthetic_knowledge_dir(know_dir)
        store = RagIndexStore(tmp / "tmp_rag.db", backend_mode="numpy_fallback")
        ingestor = LocalKnowledgeIngestor(
            store, embedding_backend=None, knowledge_root=know_dir, enforce_root_boundary=True
        )
        ingestor.ingest_directory(know_dir, profile_id="bench_owner")
        with store._transaction() as conn:
            rows = conn.execute(
                """
                SELECT c.chunk_id, d.title, d.source_path, c.heading, c.text
                FROM rag_document_chunks c
                JOIN rag_documents d ON d.doc_id = c.doc_id
                ORDER BY d.source_path ASC, c.chunk_index ASC
                """
            ).fetchall()
        out = []
        for r in rows:
            title = f"{r['title']} — {r['heading']}" if r["heading"] else str(r["title"])
            out.append(
                {
                    "chunk_id": str(r["chunk_id"]),
                    "filename": Path(str(r["source_path"])).name,
                    "title": title,
                    "text": str(r["text"]),
                }
            )
        return out


def _run_single_config(config_key: str, out_file: Path) -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    spec = CONFIG_SPECS[config_key]
    manifest = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
    model_dir = manifest["local_dir"]
    model_rev = manifest["revision"]

    proc = psutil.Process()
    rss_before = round(proc.memory_info().rss / (1024 * 1024), 2)
    sys_ram_before = round(psutil.virtual_memory().available / (1024 * 1024), 2)
    vram_before = _vram_used_mb()

    dt = torch.bfloat16 if spec["dtype"] == "bfloat16" else torch.float32
    device = spec["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")

    t_load0 = time.perf_counter()
    load_kwargs: dict[str, Any] = {
        "device": device,
        "local_files_only": True,
        "model_kwargs": {"dtype": dt},
    }
    if spec["config_kwargs"]:
        load_kwargs["config_kwargs"] = spec["config_kwargs"]
    model = SentenceTransformer(model_dir, **load_kwargs)
    if device == "cuda":
        torch.cuda.synchronize()
    load_time_s = round(time.perf_counter() - t_load0, 3)

    param_count = int(sum(p.numel() for p in model.parameters()))
    rss_idle = round(proc.memory_info().rss / (1024 * 1024), 2)
    peak_rss = rss_idle
    vram_idle = _vram_used_mb()

    def _sync() -> None:
        if device == "cuda":
            torch.cuda.synchronize()

    def _track_rss() -> None:
        nonlocal peak_rss
        peak_rss = max(peak_rss, round(proc.memory_info().rss / (1024 * 1024), 2))

    # 1. Cold-start single query
    t0 = time.perf_counter()
    warm_vec = model.encode(
        ["uji koneksi embedding lokal"], prompt_name="SearchQuery", normalize_embeddings=True
    )
    _sync()
    cold_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    _track_rss()
    l2_norm = round(float(np.linalg.norm(warm_vec[0].astype(np.float32))), 6)

    # 2. Format documents using EmbeddingGemma 2's native title/text format
    mem_texts = [f"title: {m['title']} | text: {m['text']}" for m in SYNTHETIC_MEMORIES]
    t_mem = time.perf_counter()
    mem_embs = np.asarray(
        model.encode(mem_texts, batch_size=8, normalize_embeddings=True), dtype=np.float32
    )
    _sync()
    mem_batch_ms = round((time.perf_counter() - t_mem) * 1000.0, 2)
    _track_rss()

    chunks = _extract_exact_m61_chunks()
    doc_texts = [f"title: {c['title']} | text: {c['text']}" for c in chunks]
    t_doc = time.perf_counter()
    doc_embs = np.asarray(
        model.encode(doc_texts, batch_size=8, normalize_embeddings=True), dtype=np.float32
    )
    _sync()
    doc_batch_ms = round((time.perf_counter() - t_doc) * 1000.0, 2)
    _track_rss()

    # 3. Single-query latency benchmark across all 40 queries
    q_latencies: list[float] = []
    pq_list: list[np.ndarray] = []
    for item in PERSONAL_QUERIES:
        tq = time.perf_counter()
        v = model.encode([item["q"]], prompt_name="SearchQuery", normalize_embeddings=True)
        _sync()
        q_latencies.append((time.perf_counter() - tq) * 1000.0)
        pq_list.append(np.asarray(v[0], dtype=np.float32))
    _track_rss()

    dq_list: list[np.ndarray] = []
    for item in DOCUMENT_QUERIES:
        tq = time.perf_counter()
        v = model.encode([item["q"]], prompt_name="SearchQuery", normalize_embeddings=True)
        _sync()
        q_latencies.append((time.perf_counter() - tq) * 1000.0)
        dq_list.append(np.asarray(v[0], dtype=np.float32))
    _track_rss()

    pq_embs = np.vstack(pq_list)
    dq_embs = np.vstack(dq_list)
    vram_peak = _vram_used_mb()
    torch_vram_peak = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if device == "cuda" else 0.0
    )
    sys_ram_during = round(psutil.virtual_memory().available / (1024 * 1024), 2)

    # 4. Store 768d vectors into isolated benchmark_index.db and verify sqlite-vec query match!
    bench_idx = BenchmarkVectorIndex(BENCH_DB_PATH)
    for m, vec in zip(SYNTHETIC_MEMORIES, mem_embs):
        bench_idx.upsert(
            namespace="bench_a_personal",
            model_id=config_key,
            model_revision=model_rev,
            modality="text",
            source_id=m["id"],
            content_hash=hashlib.sha256(m["text"].encode("utf-8")).hexdigest(),
            vector=vec.tolist(),
            metadata={"title": m["title"]},
        )
    for c, vec in zip(chunks, doc_embs):
        bench_idx.upsert(
            namespace="bench_a_documents",
            model_id=config_key,
            model_revision=model_rev,
            modality="text",
            source_id=c["chunk_id"],
            content_hash=hashlib.sha256(c["text"].encode("utf-8")).hexdigest(),
            vector=vec.tolist(),
            metadata={"filename": c["filename"], "title": c["title"]},
        )

    # Quick parity verification via sqlite-vec on first 5 personal queries
    vec_hits_ok = 0
    for i in range(5):
        hits = bench_idx.search(
            namespace="bench_a_personal",
            model_id=config_key,
            modality="text",
            query_vector=pq_embs[i].tolist(),
            top_k=3,
        )
        if hits and hits[0]["source_id"] == PERSONAL_QUERIES[i]["expected"]:
            vec_hits_ok += 1

    # 5. Evaluate native 768d + MRL 512d + MRL 256d
    doc_filenames = [c["filename"] for c in chunks]
    eval_768 = _evaluate_matrix(
        mem_embs=mem_embs, doc_embs=doc_embs, doc_filenames=doc_filenames,
        pq_embs=pq_embs, dq_embs=dq_embs, dims=768,
    )
    eval_512 = _evaluate_matrix(
        mem_embs=mem_embs, doc_embs=doc_embs, doc_filenames=doc_filenames,
        pq_embs=pq_embs, dq_embs=dq_embs, dims=512,
    )
    eval_256 = _evaluate_matrix(
        mem_embs=mem_embs, doc_embs=doc_embs, doc_filenames=doc_filenames,
        pq_embs=pq_embs, dq_embs=dq_embs, dims=256,
    )

    sorted_lat = sorted(q_latencies)
    p50 = round(statistics.median(sorted_lat), 2)
    p95 = round(sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))], 2)

    result = {
        "config_key": config_key,
        "label": spec["label"],
        "model_id": manifest["repo_id"],
        "model_revision": model_rev,
        "device": device,
        "dtype": spec["dtype"],
        "parameters_total": param_count,
        "parameters_millions": round(param_count / 1e6, 2),
        "observed_dims": int(warm_vec.shape[1]),
        "l2_norm_check": l2_norm,
        "load_time_s": load_time_s,
        "cold_start_query_ms": cold_ms,
        "query_latency_p50_ms": p50,
        "query_latency_p95_ms": p95,
        "mem_batch_25_ms": mem_batch_ms,
        "mem_batch_throughput_docs_per_s": round(len(SYNTHETIC_MEMORIES) / max(0.001, mem_batch_ms / 1000.0), 2),
        "doc_batch_14_ms": doc_batch_ms,
        "rss_before_mb": rss_before,
        "rss_idle_mb": rss_idle,
        "rss_peak_mb": peak_rss,
        "sys_ram_before_avail_mb": sys_ram_before,
        "sys_ram_during_avail_mb": sys_ram_during,
        "vram_before_mb": vram_before,
        "vram_idle_mb": vram_idle,
        "vram_peak_mb": vram_peak,
        "vram_delta_mb": round(vram_peak - vram_before, 2) if vram_before >= 0 and vram_peak >= 0 else None,
        "torch_vram_max_alloc_mb": torch_vram_peak,
        "sqlite_vec_smoke_top1_of_5": vec_hits_ok,
        "eval_768d": eval_768,
        "eval_512d_mrl": eval_512,
        "eval_256d_mrl": eval_256,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    m768 = eval_768["metrics_overall"]
    print(
        f"  DONE {config_key}: params={result['parameters_millions']}M load={load_time_s}s "
        f"RSS_peak={peak_rss}MiB VRAM_delta={result['vram_delta_mb']}MiB "
        f"P50={p50}ms P95={p95}ms margin={eval_768['avg_top1_top2_margin']:.4f} "
        f"R@1={m768['recall_at_1']:.3f} R@3={m768['recall_at_3']:.3f} MRR={m768['mrr']:.4f} "
        f"MRL512_R@1={eval_512['metrics_overall']['recall_at_1']:.3f} "
        f"MRL256_R@1={eval_256['metrics_overall']['recall_at_1']:.3f}",
        flush=True,
    )

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=list(CONFIG_SPECS.keys()), default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.config:
        _run_single_config(args.config, Path(args.out))
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Load M6.1 baseline (EmbeddingGemma-300M Q8_0) for direct apples-to-apples comparison
    m61 = json.loads(M61_BASELINE_JSON.read_text(encoding="utf-8"))
    eg1_baseline = next(m for m in m61["models"] if m["model_key"] == "embeddinggemma-300m")

    configs_to_run = [
        "eg2_text_270m_cpu_fp32",
        "eg2_text_270m_cpu_bf16",
        "eg2_text_270m_cuda_bf16",
        "eg2_full_740m_cpu_bf16",
        "eg2_full_740m_cuda_bf16",
    ]
    results = []
    for key in configs_to_run:
        print(f"\n=== Running Benchmark A subprocess: {key} ===", flush=True)
        sub_out = OUT_DIR / f"_tmp_{key}.json"
        res = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--config", key, "--out", str(sub_out)],
            check=False,
        )
        if res.returncode != 0 or not sub_out.is_file():
            raise RuntimeError(f"Benchmark A failed for {key} (rc={res.returncode})")
        results.append(json.loads(sub_out.read_text(encoding="utf-8")))
        sub_out.unlink(missing_ok=True)

    summary = {
        "benchmark": "M6.1.1-Benchmark-A-Text-Retrieval",
        "dataset_source": "Exact unmodified M6.1 dataset (scripts/benchmark_m61_embeddings.py, 40 queries: 25 memories + 8 docs/14 chunks)",
        "baseline_m61_embeddinggemma_300m_q8_0": {
            "model_key": eg1_baseline["model_key"],
            "filename": eg1_baseline["filename"],
            "runtime": "llama.cpp CPU (--device none -ngl 0)",
            "size_mb": eg1_baseline["size_mb"],
            "rss_peak_mb": eg1_baseline["worker_rss_peak_mb"],
            "vram_delta_mb": eg1_baseline["vram_delta_mb"],
            "query_latency_p50_ms": eg1_baseline["query_latency_p50_ms"],
            "query_latency_p95_ms": eg1_baseline["query_latency_p95_ms"],
            "avg_top1_top2_margin": eg1_baseline["avg_top1_top2_margin"],
            "metrics_overall": eg1_baseline["metrics_overall"],
            "metrics_personal": eg1_baseline["metrics_personal"],
            "metrics_documents": eg1_baseline["metrics_documents"],
            "metrics_by_query_kind": eg1_baseline["metrics_by_query_kind"],
            "mrl_512_eval": eg1_baseline["mrl_512_eval"],
        },
        "embeddinggemma2_configs": results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBENCHMARK_A_SAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
