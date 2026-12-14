# CASSANDRA M6.1.1 — EmbeddingGemma 2 (`google/embeddinggemma-2`) Isolated Experiment

Direktori ini berisi eksperimen terisolasi untuk mengevaluasi kelayakan `google/embeddinggemma-2` (Text-Only 270M & Full Multimodal 740M) sebagai kandidat embedding engine multimodal CASSANDRA tanpa menyentuh environment produksi, `data/cassandra.db`, `data/rag_index.db`, maupun model percakapan `Qwen3.5-4B Q4_K_M`.

## Struktur Direktori

- `download_model.py` — mengunduh revisi pinned `f9972ac22e696a105c482202646979e33e4b5a1e` ke luar repositori Git (`D:\Experiment Area\cache\huggingface\cassandra_m611_embeddinggemma2`) dan memverifikasi SHA256 LFS.
- `model_manifest.json` — inventaris file model, ukuran, dan hash SHA256 terverifikasi.
- `runtime_config.json` — versi library, spesifikasi hardware, dan konfigurasi runtime terisolasi.
- `generate_diagrams.py` & `prepare_multimodal_dataset.py` — menyiapkan dataset multimodal nyata (`datasets/images/`, `datasets/audio/`, `datasets/video/`) beserta `datasets/dataset_manifest.json`.
- `benchmark_index.py` — isolated SQLite + `sqlite-vec` index (`benchmark_index.db`) dengan metadata lengkap (`model_id`, `model_revision`, `modality`, `embedding_dimension`, `normalization`, `source_id`, `content_hash`, `created_at`).
- `benchmark_a_text.py` — **Benchmark A (Text Retrieval)** pada dataset M6.1 40-query yang identik (membandingkan M6.1 `EmbeddingGemma-300M Q8_0` vs `EmbeddingGemma 2` 270M & 740M + MRL 768/512/256d).
- `benchmark_b_multimodal.py` — **Benchmark B (Native Multimodal & Cross-Modal)** tanpa captioning & tanpa STT (B1 Text→Image, B2 Text→Audio, B3 Text→Video, B4 Cross-Modal + Unified 20-Media Pool + MRL 768/512/256d).
- `benchmark_c_memory_coresidency.py` — **Benchmark C (Memory, Latency & Live Co-Residency bersama `Qwen3.5-4B Q4_K_M`)** mencakup Stage 1 CPU-only, Stage 2 GPU CUDA BF16, dan Stage 3 Co-Residency berpenjaga RAM/VRAM.
- `benchmark_d_exa_compatibility.py` — **Benchmark D (Exa Search Multimodal Compatibility)** simulasi offline dengan `QuerySanitizer` + proteksi SSRF, skema HTTPS, domain allowlist, MIME + magic-bytes, dan batas ukuran file.
- `outputs/` — hasil mentah JSON seluruh benchmark (`benchmark_a_text_results.json`, `benchmark_b_multimodal_results.json`, `benchmark_c_memory_results.json`, `benchmark_d_exa_results.json`).

## Cara Menjalankan Ulang (Windows PowerShell)

### 1. Siapkan Isolated Virtual Environment (Python 3.13.17)
```powershell
& "D:\Experiment Area\sdks\Python\Python313\python.exe" -m venv "experiments\embeddinggemma2\.venv"
& "experiments\embeddinggemma2\.venv\Scripts\python.exe" -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128" "transformers>=5.24.1" "sentence-transformers[image,audio,video]>=6.1.0" sqlite-vec psutil pypdf python-docx accelerate safetensors
```

### 2. Unduh & Verifikasi Checkpoint `google/embeddinggemma-2`
```powershell
& "experiments\embeddinggemma2\.venv\Scripts\python.exe" "experiments\embeddinggemma2\download_model.py"
```

### 3. Siapkan Dataset Multimodal
```powershell
& "experiments\embeddinggemma2\.venv\Scripts\python.exe" "experiments\embeddinggemma2\generate_diagrams.py"
& "experiments\embeddinggemma2\.venv\Scripts\python.exe" "experiments\embeddinggemma2\prepare_multimodal_dataset.py"
```

### 4. Jalankan Seluruh Benchmark (Offline, 100% Lokal)
```powershell
& "experiments\embeddinggemma2\.venv\Scripts\python.exe" "experiments\embeddinggemma2\benchmark_a_text.py"
& "experiments\embeddinggemma2\.venv\Scripts\python.exe" "experiments\embeddinggemma2\benchmark_b_multimodal.py"
& "experiments\embeddinggemma2\.venv\Scripts\python.exe" "experiments\embeddinggemma2\benchmark_c_memory_coresidency.py"
& "experiments\embeddinggemma2\.venv\Scripts\python.exe" "experiments\embeddinggemma2\benchmark_d_exa_compatibility.py"
```

Catatan penting Windows + Python 3.13: decoding video berbasis path default di `sentence-transformers` gagal karena `torchvision 0.26` menghapus `read_video` dan `torchcodec` belum tersedia secara default. Seluruh skrip di atas men-decode frame video pada `1.0 fps` secara langsung menggunakan PyAV (`av 19.1.0`) yang sudah membundel FFmpeg.
