"""Benchmark B — Native Multimodal & Cross-Modal Retrieval for google/embeddinggemma-2 (M6.1.1).

Zero captioning, zero speech-to-text! Encodes raw images, raw 16 kHz audio WAVs,
and raw video frames (decoded via PyAV at 1 fps) natively into EmbeddingGemma 2's
unified 768-dimensional embedding space (plus MRL 512d and 256d truncation).

Tests:
- B1: Text -> Image (16 queries: 8 ID + 8 EN/Mixed over 8 real images)
- B2: Text -> Audio (12 queries: 6 ID + 6 EN/Mixed over 6 real 16 kHz WAV recordings)
- B3: Text -> Video (12 queries: 6 ID + 6 EN/Mixed over 6 real MP4 videos)
- B4: Cross-Modal Retrieval:
  - B4a: Image query -> Text document (8 raw images -> 16 text documents)
  - B4b: Audio query -> Text document (6 raw audio -> 16 text documents)
  - B4c: Video query -> Text document (6 raw videos -> 16 text documents)
  - B4d: Unified Pool Text -> All 20 media items (images + audio + video in one vector index!)
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import av
import numpy as np
import psutil
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from benchmark_index import BenchmarkVectorIndex

MODEL_MANIFEST_PATH = EXP_DIR / "model_manifest.json"
DATASET_MANIFEST_PATH = EXP_DIR / "datasets" / "dataset_manifest.json"
BENCH_DB_PATH = EXP_DIR / "benchmark_index.db"
OUT_JSON = EXP_DIR / "outputs" / "benchmark_b_multimodal_results.json"

# ---------------------------------------------------------------------------
# Ground-Truth Queries for B1, B2, B3, B4
# ---------------------------------------------------------------------------

B1_IMAGE_QUERIES: list[dict[str, str]] = [
    # Indonesian (includes exact M6.1.1 prompt queries)
    {"q": "Foto seseorang sedang mengetik di laptop.", "expected": "img_laptop_typing", "lang": "id"},
    {"q": "Diagram arsitektur neural network.", "expected": "img_neural_net_diagram", "lang": "id"},
    {"q": "Gambar gedung universitas.", "expected": "img_university_building", "lang": "id"},
    {"q": "Seseorang sedang bermain sepak bola.", "expected": "img_soccer_match", "lang": "id"},
    {"q": "Foto menyeduh kopi pour-over V60 menggunakan teko.", "expected": "img_coffee_pour_over", "lang": "id"},
    {"q": "Foto seseorang sedang memasak tumis sayuran dalam wajan di dapur.", "expected": "img_cooking_wok", "lang": "id"},
    {"q": "Foto lengan robot dan prototipe robot di meja laboratorium teknik.", "expected": "img_robot_lab", "lang": "id"},
    {"q": "Diagram blok arsitektur Local Hybrid RAG dengan SQLite FTS5 dan vector index.", "expected": "img_rag_architecture", "lang": "id"},
    # English / Mixed ID-EN
    {"q": "Hands typing software code on a laptop keyboard at a wooden desk", "expected": "img_laptop_typing", "lang": "en"},
    {"q": "Multi-layer perceptron neural network architecture diagram with hidden layers", "expected": "img_neural_net_diagram", "lang": "en"},
    {"q": "Modern university campus building exterior with trees and students", "expected": "img_university_building", "lang": "en"},
    {"q": "Action shot of people playing football soccer match on green grass", "expected": "img_soccer_match", "lang": "en"},
    {"q": "Pouring hot water from gooseneck kettle into V60 coffee dripper", "expected": "img_coffee_pour_over", "lang": "en"},
    {"q": "Person cooking stir-fry vegetables in a hot wok over gas stove", "expected": "img_cooking_wok", "lang": "en"},
    {"q": "Robotic arm and autonomous wheeled robot prototype on electronics lab workbench", "expected": "img_robot_lab", "lang": "en"},
    {"q": "Hybrid RAG pipeline flowchart showing FTS5, sqlite-vec, RRF fusion, and Qwen LLM", "expected": "img_rag_architecture", "lang": "en"},
]

B2_AUDIO_QUERIES: list[dict[str, str]] = [
    # Indonesian (includes exact M6.1.1 prompt queries)
    {"q": "Rekaman seseorang sedang berbicara dalam bahasa Indonesia.", "expected": "aud_indonesian_speech", "lang": "id"},
    {"q": "Rekaman seseorang berbicara narasi dalam bahasa Inggris.", "expected": "aud_english_speech", "lang": "id"},
    {"q": "Suara hujan deras.", "expected": "aud_heavy_rain", "lang": "id"},
    {"q": "Suara keyboard sedang diketik.", "expected": "aud_keyboard_typing", "lang": "id"},
    {"q": "Suara alunan musik piano klasik solo.", "expected": "aud_piano_music", "lang": "id"},
    {"q": "Suara gonggongan anjing.", "expected": "aud_dog_barking", "lang": "id"},
    # English / Mixed ID-EN
    {"q": "Audio recording of a person speaking in Indonesian language", "expected": "aud_indonesian_speech", "lang": "en"},
    {"q": "Spoken English voice reading an educational passage about political philosophy", "expected": "aud_english_speech", "lang": "en"},
    {"q": "Sound of heavy rainfall pouring outside continuously", "expected": "aud_heavy_rain", "lang": "en"},
    {"q": "Mechanical computer keyboard typing clicks sound", "expected": "aud_keyboard_typing", "lang": "en"},
    {"q": "Fast classical solo piano music etude playing", "expected": "aud_piano_music", "lang": "en"},
    {"q": "Sound of a dog barking loudly outdoors", "expected": "aud_dog_barking", "lang": "en"},
]

B3_VIDEO_QUERIES: list[dict[str, str]] = [
    # Indonesian (includes exact M6.1.1 prompt queries)
    {"q": "Video seseorang sedang memasak.", "expected": "vid_cooking", "lang": "id"},
    {"q": "Video demonstrasi robot.", "expected": "vid_robot_demo", "lang": "id"},
    {"q": "Video seseorang sedang berlari.", "expected": "vid_running", "lang": "id"},
    {"q": "Video deburan ombak laut di pantai.", "expected": "vid_ocean_waves", "lang": "id"},
    {"q": "Video lalu lintas mobil di persimpangan jalan kota.", "expected": "vid_city_traffic", "lang": "id"},
    {"q": "Video tangan mengetik cepat pada keyboard komputer.", "expected": "vid_keyboard_typing", "lang": "id"},
    # English / Mixed ID-EN
    {"q": "Video clip of cooking food in a pot on a gas stove", "expected": "vid_cooking", "lang": "en"},
    {"q": "Automated robot handling and moving packages demonstration video", "expected": "vid_robot_demo", "lang": "en"},
    {"q": "Person jogging and running along a riverside path", "expected": "vid_running", "lang": "en"},
    {"q": "Ocean waves crashing onto a sandy beach shoreline", "expected": "vid_ocean_waves", "lang": "en"},
    {"q": "City street intersection traffic with cars turning left", "expected": "vid_city_traffic", "lang": "en"},
    {"q": "Close-up video of hands typing rapidly on a computer keyboard", "expected": "vid_keyboard_typing", "lang": "en"},
]

# Shared text document bank (16 documents) for B4a/B4b/B4c Media -> Text Cross-Modal Retrieval
B4_TEXT_DOCUMENTS: list[dict[str, str]] = [
    {"id": "doc_laptop_coding", "title": "Pemrograman Laptop", "text": "Mahasiswa sedang mengetik baris kode perangkat lunak menggunakan keyboard laptop di meja kayu."},
    {"id": "doc_neural_net", "title": "Arsitektur Neural Network", "text": "Diagram jaringan saraf tiruan feedforward yang menunjukkan input layer, dua hidden layer, dan output layer."},
    {"id": "doc_university", "title": "Gedung Kampus Universitas", "text": "Pemandangan luar gedung perkuliahan universitas modern dengan pepohonan hijau dan mahasiswa berjalan."},
    {"id": "doc_soccer", "title": "Pertandingan Sepak Bola", "text": "Pemain muda bermain sepak bola di lapangan rumput hijau dan menendang bola ke arah gawang."},
    {"id": "doc_coffee", "title": "Seduh Kopi V60", "text": "Proses menyeduh kopi manual pour-over V60 dengan menuangkan air panas dari teko leher angsa."},
    {"id": "doc_cooking", "title": "Memasak di Dapur", "text": "Aktivitas memasak makanan dan sayuran panas di atas kompor gas di dalam dapur."},
    {"id": "doc_robot", "title": "Robotika & Otomasi", "text": "Demonstrasi lengan robot mekanis dan robot otomatis yang memindahkan paket di laboratorium atau gudang."},
    {"id": "doc_rag", "title": "Arsitektur Hybrid RAG", "text": "Skema sistem Local Hybrid RAG menggabungkan SQLite FTS5, sqlite-vec vector search, RRF fusion, dan Qwen LLM."},
    {"id": "doc_indo_speech", "title": "Ucapan Bahasa Indonesia", "text": "Rekaman suara penutur manusia yang berbicara dalam bahasa Indonesia untuk menyapa pembaca Wikipedia."},
    {"id": "doc_eng_speech", "title": "Narasi Bahasa Inggris", "text": "Rekaman suara manusia berbahasa Inggris yang membacakan pengantar filsafat politik."},
    {"id": "doc_rain", "title": "Hujan Deras", "text": "Suara rintik dan gemuruh hujan deras yang turun terus-menerus di luar ruangan."},
    {"id": "doc_keyboard_sound", "title": "Mengetik Keyboard", "text": "Aktivitas dan bunyi ketukan tombol keyboard mekanikal komputer saat diketik dengan cepat."},
    {"id": "doc_piano", "title": "Musik Piano Klasik", "text": "Permainan instrumen piano solo klasik dengan nada cepat seperti etude latihan."},
    {"id": "doc_dog", "title": "Gonggongan Anjing", "text": "Rekaman suara seekor anjing yang menggonggong keras di area luar ruangan."},
    {"id": "doc_running", "title": "Olahraga Lari Jogging", "text": "Seseorang sedang berlari jogging santai menyusuri jalur pejalan kaki di tepi sungai."},
    {"id": "doc_ocean_traffic_ocean", "title": "Ombak Pantai Laut", "text": "Pemandangan gelombang ombak air laut yang memecah di tepi pantai berpasir."},
    {"id": "doc_city_traffic", "title": "Lalu Lintas Jalan Kota", "text": "Kendaraan dan mobil berbelok melintasi persimpangan jalan raya perkotaan yang ramai."},
]

B4_IMAGE_TO_TEXT_GT = {
    "img_laptop_typing": "doc_laptop_coding",
    "img_neural_net_diagram": "doc_neural_net",
    "img_university_building": "doc_university",
    "img_soccer_match": "doc_soccer",
    "img_coffee_pour_over": "doc_coffee",
    "img_cooking_wok": "doc_cooking",
    "img_robot_lab": "doc_robot",
    "img_rag_architecture": "doc_rag",
}

B4_AUDIO_TO_TEXT_GT = {
    "aud_indonesian_speech": "doc_indo_speech",
    "aud_english_speech": "doc_eng_speech",
    "aud_heavy_rain": "doc_rain",
    "aud_keyboard_typing": "doc_keyboard_sound",
    "aud_piano_music": "doc_piano",
    "aud_dog_barking": "doc_dog",
}

B4_VIDEO_TO_TEXT_GT = {
    "vid_cooking": "doc_cooking",
    "vid_robot_demo": "doc_robot",
    "vid_running": "doc_running",
    "vid_ocean_waves": "doc_ocean_traffic_ocean",
    "vid_city_traffic": "doc_city_traffic",
    "vid_keyboard_typing": "doc_keyboard_sound",
}


def _vram_used_mb() -> float:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5.0, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            return round(float(r.stdout.strip().splitlines()[0]), 2)
    except Exception:
        pass
    return -1.0


def _decode_video_frames_pyav(path: Path, fps_sample: float = 1.0, max_frames: int = 8) -> tuple[list[Image.Image], dict[str, Any]]:
    """Decode video frames cleanly via PyAV at ~1 fps (bypasses missing torchcodec on Windows/Py3.13)."""
    frames: list[Image.Image] = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        src_fps = float(stream.average_rate or 12.0)
        step = max(1, int(round(src_fps / fps_sample)))
        total_decoded = 0
        for idx, frame in enumerate(container.decode(video=0)):
            total_decoded += 1
            if idx % step == 0:
                frames.append(frame.to_image().convert("RGB"))
                if len(frames) >= max_frames:
                    break
    return frames, {"src_fps": round(src_fps, 2), "sampled_fps": fps_sample, "sampled_frames": len(frames), "total_frames_scanned": total_decoded}


def _truncate_norm(mat: np.ndarray, dims: int) -> np.ndarray:
    sub = mat[:, :dims].astype(np.float32, copy=True)
    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    norms = np.where(norms <= 1e-12, 1.0, norms)
    return sub / norms


def _metrics_from_ranks(ranks: Sequence[int | None]) -> dict[str, Any]:
    n = max(1, len(ranks))
    return {
        "count": len(ranks),
        "recall_at_1": round(sum(1 for r in ranks if r is not None and r <= 1) / n, 4),
        "recall_at_3": round(sum(1 for r in ranks if r is not None and r <= 3) / n, 4),
        "recall_at_5": round(sum(1 for r in ranks if r is not None and r <= 5) / n, 4),
        "mrr": round(sum((1.0 / r) for r in ranks if r is not None) / n, 4),
        "ndcg_at_5": round(sum((1.0 / math.log2(r + 1)) for r in ranks if r is not None and r <= 5) / n, 4),
    }


def _eval_retrieval(
    q_embs: np.ndarray,
    c_embs: np.ndarray,
    c_ids: Sequence[str],
    queries: Sequence[dict[str, str]],
    dims: int,
) -> dict[str, Any]:
    qm = _truncate_norm(q_embs, dims)
    cm = _truncate_norm(c_embs, dims)
    sims = qm @ cm.T
    ranks: list[int | None] = []
    margins: list[float] = []
    details: list[dict[str, Any]] = []
    by_lang: dict[str, list[int | None]] = {}

    for i, item in enumerate(queries):
        order = np.argsort(-sims[i])
        top5 = [c_ids[int(j)] for j in order[:5]]
        top3 = [(c_ids[int(j)], round(float(sims[i, int(j)]), 4)) for j in order[:3]]
        rank = (top5.index(item["expected"]) + 1) if item["expected"] in top5 else None
        ranks.append(rank)
        lang = item.get("lang", "all")
        by_lang.setdefault(lang, []).append(rank)
        if rank == 1 and len(order) >= 2:
            margins.append(float(sims[i, int(order[0])] - sims[i, int(order[1])]))
        details.append({
            "query": item["q"],
            "lang": lang,
            "expected": item["expected"],
            "rank": rank,
            "top3": top3,
        })

    return {
        "dims": dims,
        "metrics": _metrics_from_ranks(ranks),
        "by_lang": {k: _metrics_from_ranks(v) for k, v in by_lang.items()},
        "avg_top1_top2_margin": round(statistics.mean(margins), 4) if margins else 0.0,
        "misses": [d for d in details if d["rank"] != 1],
        "details": details,
    }


def main() -> None:
    model_manifest = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
    ds_manifest = json.loads(DATASET_MANIFEST_PATH.read_text(encoding="utf-8"))
    model_dir = model_manifest["local_dir"]
    model_rev = model_manifest["revision"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16
    proc = psutil.Process()
    vram_before = _vram_used_mb()
    t_load0 = time.perf_counter()
    model = SentenceTransformer(
        model_dir,
        device=device,
        local_files_only=True,
        model_kwargs={"dtype": dtype},
    )
    if device == "cuda":
        torch.cuda.synchronize()
    load_s = round(time.perf_counter() - t_load0, 3)
    print(f"Loaded Full 740M on {device} (BF16) in {load_s}s | RSS={proc.memory_info().rss/1048576:.1f}MiB | VRAM={_vram_used_mb()}MiB", flush=True)

    def _sync() -> None:
        if device == "cuda":
            torch.cuda.synchronize()

    # Warmup
    _ = model.encode(["warmup"], prompt_name="SearchQuery", normalize_embeddings=True)
    _sync()

    # 1. Encode B1 Images (raw images — zero captioning!)
    img_ids: list[str] = []
    img_vecs: list[np.ndarray] = []
    img_lat_ms: list[float] = []
    for item in ds_manifest["images"]:
        p = EXP_DIR / item["path"]
        t0 = time.perf_counter()
        v = model.encode([{"image": str(p)}], normalize_embeddings=True)
        _sync()
        img_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        img_ids.append(item["id"])
        img_vecs.append(np.asarray(v[0], dtype=np.float32))
    img_mat = np.vstack(img_vecs)
    print(f"Encoded {len(img_ids)} raw images | P50={statistics.median(img_lat_ms):.1f}ms", flush=True)

    # 2. Encode B2 Audio (raw 16 kHz WAV — zero STT!)
    aud_ids: list[str] = []
    aud_vecs: list[np.ndarray] = []
    aud_lat_ms: list[float] = []
    for item in ds_manifest["audio"]:
        p = EXP_DIR / item["path"]
        t0 = time.perf_counter()
        v = model.encode([{"audio": str(p)}], normalize_embeddings=True)
        _sync()
        aud_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        aud_ids.append(item["id"])
        aud_vecs.append(np.asarray(v[0], dtype=np.float32))
    aud_mat = np.vstack(aud_vecs)
    print(f"Encoded {len(aud_ids)} raw audio clips | P50={statistics.median(aud_lat_ms):.1f}ms", flush=True)

    # 3. Encode B3 Video (raw frames decoded via PyAV at 1 fps — zero captioning!)
    vid_ids: list[str] = []
    vid_vecs: list[np.ndarray] = []
    vid_lat_ms: list[float] = []
    vid_sampling_info: dict[str, Any] = {}
    for item in ds_manifest["video"]:
        p = EXP_DIR / item["path"]
        t0 = time.perf_counter()
        frames, sinfo = _decode_video_frames_pyav(p, fps_sample=1.0, max_frames=8)
        v = model.encode([{"video": frames}], normalize_embeddings=True)
        _sync()
        vid_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        vid_ids.append(item["id"])
        vid_vecs.append(np.asarray(v[0], dtype=np.float32))
        vid_sampling_info[item["id"]] = sinfo
    vid_mat = np.vstack(vid_vecs)
    print(f"Encoded {len(vid_ids)} raw videos (PyAV 1fps) | P50={statistics.median(vid_lat_ms):.1f}ms", flush=True)

    # 4. Encode Text Queries for B1, B2, B3 and Text Document Bank for B4
    q_img_embs = np.asarray(
        model.encode([q["q"] for q in B1_IMAGE_QUERIES], prompt_name="SearchQuery", normalize_embeddings=True),
        dtype=np.float32,
    )
    q_aud_embs = np.asarray(
        model.encode([q["q"] for q in B2_AUDIO_QUERIES], prompt_name="SearchQuery", normalize_embeddings=True),
        dtype=np.float32,
    )
    q_vid_embs = np.asarray(
        model.encode([q["q"] for q in B3_VIDEO_QUERIES], prompt_name="SearchQuery", normalize_embeddings=True),
        dtype=np.float32,
    )
    b4_doc_ids = [d["id"] for d in B4_TEXT_DOCUMENTS]
    b4_doc_texts = [f"title: {d['title']} | text: {d['text']}" for d in B4_TEXT_DOCUMENTS]
    b4_doc_embs = np.asarray(
        model.encode(b4_doc_texts, normalize_embeddings=True),
        dtype=np.float32,
    )
    _sync()

    # 5. Store ALL multimodal embeddings into isolated benchmark_index.db with full metadata
    bench_idx = BenchmarkVectorIndex(BENCH_DB_PATH)
    for mod, items, mat in [
        ("image", ds_manifest["images"], img_mat),
        ("audio", ds_manifest["audio"], aud_mat),
        ("video", ds_manifest["video"], vid_mat),
    ]:
        for item, vec in zip(items, mat):
            bench_idx.upsert(
                namespace="bench_b_multimodal",
                model_id="google/embeddinggemma-2-full-740m",
                model_revision=model_rev,
                modality=mod,
                source_id=item["id"],
                content_hash=item["sha256"],
                vector=vec.tolist(),
                metadata={"path": item["path"], "license": item["license"]},
            )
            # Also store in unified_media partition for B4d cross-modality retrieval
            bench_idx.upsert(
                namespace="bench_b_unified",
                model_id="google/embeddinggemma-2-full-740m",
                model_revision=model_rev,
                modality="unified_media",
                source_id=item["id"],
                content_hash=item["sha256"],
                vector=vec.tolist(),
                metadata={"orig_modality": mod, "path": item["path"]},
            )
    for doc, vec in zip(B4_TEXT_DOCUMENTS, b4_doc_embs):
        bench_idx.upsert(
            namespace="bench_b_text_docs",
            model_id="google/embeddinggemma-2-full-740m",
            model_revision=model_rev,
            modality="text",
            source_id=doc["id"],
            content_hash=hashlib.sha256(doc["text"].encode("utf-8")).hexdigest(),
            vector=vec.tolist(),
            metadata={"title": doc["title"]},
        )

    # 6. Evaluate B1, B2, B3, B4a, B4b, B4c, B4d at 768d, 512d, and 256d
    b4a_queries = [{"q": f"[IMAGE] {iid}", "expected": B4_IMAGE_TO_TEXT_GT[iid], "lang": "image"} for iid in img_ids]
    b4b_queries = [{"q": f"[AUDIO] {aid}", "expected": B4_AUDIO_TO_TEXT_GT[aid], "lang": "audio"} for aid in aud_ids]
    b4c_queries = [{"q": f"[VIDEO] {vid}", "expected": B4_VIDEO_TO_TEXT_GT[vid], "lang": "video"} for vid in vid_ids]

    # Unified pool: ALL 20 media items (8 images + 6 audio + 6 video) searched by Indonesian queries!
    unified_ids = [*img_ids, *aud_ids, *vid_ids]
    unified_mat = np.vstack([img_mat, aud_mat, vid_mat])
    id_only_queries = [
        *[q for q in B1_IMAGE_QUERIES if q["lang"] == "id"],
        *[q for q in B2_AUDIO_QUERIES if q["lang"] == "id"],
        *[q for q in B3_VIDEO_QUERIES if q["lang"] == "id"],
    ]
    id_only_q_embs = np.vstack([
        q_img_embs[:8],
        q_aud_embs[:6],
        q_vid_embs[:6],
    ])

    def _eval_all_dims(q_m: np.ndarray, c_m: np.ndarray, c_ids_s: Sequence[str], qs: Sequence[dict[str, str]]) -> dict[str, Any]:
        return {
            "768d": _eval_retrieval(q_m, c_m, c_ids_s, qs, 768),
            "512d": _eval_retrieval(q_m, c_m, c_ids_s, qs, 512),
            "256d": _eval_retrieval(q_m, c_m, c_ids_s, qs, 256),
        }

    b1 = _eval_all_dims(q_img_embs, img_mat, img_ids, B1_IMAGE_QUERIES)
    b2 = _eval_all_dims(q_aud_embs, aud_mat, aud_ids, B2_AUDIO_QUERIES)
    b3 = _eval_all_dims(q_vid_embs, vid_mat, vid_ids, B3_VIDEO_QUERIES)
    b4a = _eval_all_dims(img_mat, b4_doc_embs, b4_doc_ids, b4a_queries)
    b4b = _eval_all_dims(aud_mat, b4_doc_embs, b4_doc_ids, b4b_queries)
    b4c = _eval_all_dims(vid_mat, b4_doc_embs, b4_doc_ids, b4c_queries)
    b4d = _eval_all_dims(id_only_q_embs, unified_mat, unified_ids, id_only_queries)

    # Verify sqlite-vec unified search live on benchmark_index.db!
    sqlite_vec_unified_top1 = 0
    for i, q in enumerate(id_only_queries):
        hits = bench_idx.search(
            namespace="bench_b_unified",
            model_id="google/embeddinggemma-2-full-740m",
            modality="unified_media",
            query_vector=id_only_q_embs[i].tolist(),
            top_k=3,
        )
        if hits and hits[0]["source_id"] == q["expected"]:
            sqlite_vec_unified_top1 += 1

    # Helper to strip verbose details from 512/256 while keeping full details on 768d
    def _compact(block: dict[str, Any]) -> dict[str, Any]:
        return {
            "768d": block["768d"],
            "512d_summary": {k: v for k, v in block["512d"].items() if k != "details"},
            "256d_summary": {k: v for k, v in block["256d"].items() if k != "details"},
        }

    result = {
        "benchmark": "M6.1.1-Benchmark-B-Native-Multimodal-Retrieval",
        "model_id": model_manifest["repo_id"],
        "model_revision": model_rev,
        "device": device,
        "dtype": "bfloat16",
        "load_time_s": load_s,
        "vram_before_mb": vram_before,
        "vram_peak_mb": _vram_used_mb(),
        "torch_vram_max_alloc_mb": round(torch.cuda.max_memory_allocated() / 1048576, 2) if device == "cuda" else 0.0,
        "rss_peak_mb": round(proc.memory_info().rss / 1048576, 2),
        "video_decoding_note": (
            "sentence-transformers default file-path video decoding failed on Windows/Py3.13 because "
            "torchvision 0.26 removed read_video and torchcodec is not bundled. Decoded frames cleanly "
            "via PyAV (av 19.1.0, bundled FFmpeg) at 1.0 fps (max 8 frames) passed as list[PIL.Image]."
        ),
        "media_encoding_latency_ms": {
            "image_p50_ms": round(statistics.median(img_lat_ms), 2),
            "image_max_ms": round(max(img_lat_ms), 2),
            "audio_p50_ms": round(statistics.median(aud_lat_ms), 2),
            "audio_max_ms": round(max(aud_lat_ms), 2),
            "video_p50_ms": round(statistics.median(vid_lat_ms), 2),
            "video_max_ms": round(max(vid_lat_ms), 2),
        },
        "video_sampling_info": vid_sampling_info,
        "sqlite_vec_unified_20q_top1": f"{sqlite_vec_unified_top1}/{len(id_only_queries)}",
        "benchmark_index_summary": bench_idx.summary(),
        "B1_text_to_image": _compact(b1),
        "B2_text_to_audio": _compact(b2),
        "B3_text_to_video": _compact(b3),
        "B4a_image_to_text": _compact(b4a),
        "B4b_audio_to_text": _compact(b4b),
        "B4c_video_to_text": _compact(b4c),
        "B4d_unified_text_to_all_media": _compact(b4d),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== BENCHMARK B SUMMARY (768d / 512d / 256d Recall@1 & MRR) ===", flush=True)
    for name, blk in [
        ("B1 Text->Image (16q)", b1),
        ("B2 Text->Audio (12q)", b2),
        ("B3 Text->Video (12q)", b3),
        ("B4a Image->Text (8q)", b4a),
        ("B4b Audio->Text (6q)", b4b),
        ("B4c Video->Text (6q)", b4c),
        ("B4d Unified Text->20Media (20q ID)", b4d),
    ]:
        m7 = blk["768d"]["metrics"]
        m5 = blk["512d"]["metrics"]
        m2 = blk["256d"]["metrics"]
        print(
            f"  {name:34s} | 768d R@1={m7['recall_at_1']:.3f} MRR={m7['mrr']:.3f} margin={blk['768d']['avg_top1_top2_margin']:.3f} "
            f"| 512d R@1={m5['recall_at_1']:.3f} | 256d R@1={m2['recall_at_1']:.3f}",
            flush=True,
        )
    print(f"SQLite-vec unified top1: {result['sqlite_vec_unified_20q_top1']}", flush=True)
    print(f"BENCHMARK_B_SAVED: {OUT_JSON}", flush=True)

    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
