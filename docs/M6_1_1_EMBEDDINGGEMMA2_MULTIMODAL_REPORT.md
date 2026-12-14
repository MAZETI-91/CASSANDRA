# CASSANDRA M6.1.1 — EmbeddingGemma 2 (`google/embeddinggemma-2`) Multimodal Feasibility & Benchmark Report

**Role:** Lead ML Engineer (CASSANDRA)  
**Branch:** `RAG`  
**Project Root:** `D:\Experiment Area\Project\CASSANDRA`  
**Isolated Experiment Dir:** `experiments/embeddinggemma2/`  
**Hardware:** Windows 11, Intel 14-core / 20-thread CPU, `11.71 GB` usable RAM, NVIDIA GeForce RTX 3050 6 GB Laptop GPU (`6,144 MiB` VRAM, BF16 Tensor Core supported)  
**Production Chat Model (Unchanged):** `Qwen3.5-4B Q4_K_M` (`llama-server.exe -c 4096 -ngl 99`)  
**M6.1 Text Baseline (Unchanged):** `EmbeddingGemma-300M Q8_0` (`llama.cpp` CPU `--device none -ngl 0`)

---

## 1. Executive Summary & Final Decision (Section 11)

### Keputusan Akhir: **B. CONDITIONAL**

`google/embeddinggemma-2` (lisensi **Apache-2.0**, `744.4M` parameter, `768d` unified space + MRL `512d`/`256d`, konteks 8,192 token) **terbukti secara empiris bekerja di Windows 11 + Python 3.13.17 pada seluruh 4 modalitas (teks, gambar, audio, video) tanpa captioning maupun speech-to-text**, dengan kualitas retrieval lintas-modalitas yang sangat kuat (**Text→Image `1.000`**, **Text→Video `1.000`**, **Text→Audio `0.917`**, **Image→Text `1.000`**, **Exa multimodal simulasi `5/5`**) dan **0.0% penurunan akurasi** saat dipangkas ke MRL `512d` maupun `256d`.

Namun, **model ini BELUM layak menggantikan `EmbeddingGemma-300M Q8_0 (llama.cpp)` untuk hot-path text retrieval harian CASSANDRA di M6.2** karena empat kendala empiris aktual pada hardware 12 GB RAM / 6 GB VRAM:

1. **Hot-path text retrieval lebih lemah & jauh lebih berat di PyTorch dibanding baseline M6.1 `llama.cpp`:**
   - Pada dataset M6.1 yang persis sama (40 query), baseline `EmbeddingGemma-300M Q8_0` (`llama.cpp` CPU) mencapai **`R@1 = 0.975 (39/40)`**, `MRR = 0.9875`, margin `0.2919`, **RSS hanya `353.6 MiB`**, **`0.0 MiB` VRAM**, dan **`P50 = 65.4 ms`**.
   - Sebaliknya, `EmbeddingGemma 2` Text-Only 270M di PyTorch mencapai **`R@1 = 0.950 (38/40)`**, `MRR = 0.9750`, margin `0.1260`, memakan **`2,080.7 MiB` RSS (5.9× lebih boros RAM)** pada CPU FP32 (`P50 = 117.8 ms`) atau **`1,862 MiB` RSS + `883 MiB` VRAM** pada CUDA BF16 (`P50 = 424.9 ms`).
2. **CPU-only Full 740M tidak layak untuk media interaktif:** walaupun seluruh 4 modalitas sukses dengan `0.0 MiB` VRAM, latensi CPU BF16 mencapai **`83.2 detik` / gambar**, **`48.9 detik` / audio 8s**, dan **`159.4 detik` / video 4-frame**, dengan peak RSS **`2,398.6 MiB`** (diblokir RAM guard saat co-residency bersama `Qwen3.5-4B`).
3. **Co-residency GPU bersama `Qwen3.5-4B` berhasil namun ruang napasnya sempit:** Full 740M CUDA BF16 + `Qwen3.5-4B Q4_K_M` (`-c 4096`) berhasil berjalan serentak (`qwen_ok = True`), tetapi mencapai **`VRAM_peak = 4,931 MiB` (sisa hanya `1,072 MiB` VRAM)** dan **`RAM_min_avail = 1,010 MiB`**, dengan waktu cold-load **`10.8–18.8 detik`**, serta PyTorch menahan **`~209 MiB` konteks CUDA** hingga proses benar-benar keluar.
4. **Kendala kompatibilitas video Windows/Python 3.13:** path decoding video default di `sentence-transformers 6.3.0` gagal (`torchvision 0.26` menghapus `read_video` dan `torchcodec` tidak terpasang). Solusi terverifikasi: dekode frame video via **PyAV (`av 19.1.0`) pada `1.0 fps`** lalu kirim sebagai `list[PIL.Image]`.

**Rekomendasi Arsitektur Kondisional (Dual-Tier):**
- **Tier 1 — M6.2 Personal Memory & Local Text RAG (Default Harian):** tetap gunakan **`EmbeddingGemma-300M Q8_0` (`llama.cpp` CPU `--device none -ngl 0`)** untuk kecepatan (`65 ms`), hemat RAM (`354 MiB`), `0 MiB` VRAM, dan akurasi teks `0.975`.
- **Tier 2 — M6.3+ / M6.4+ Multimodal Media & External Exa Multimodal RAG (On-Demand Worker):** adopsi **`google/embeddinggemma-2` (740M CUDA BF16, Apache-2.0)** dalam **isolated on-demand subprocess worker** (hanya hidup saat meng-index atau mencari gambar/audio/video/visual-PDF, memakai PyAV decoder, disimpan pada partisi ruang vektor terpisah `model_id = google/embeddinggemma-2`, dan **di-terminate penuh saat idle** agar 100% VRAM & RAM kembali ke OS). Apabila di masa depan `llama.cpp` atau ONNX Runtime mendukung kuantisasi Q8/INT4 native untuk `embedding_gemma2`, migrasi menyeluruh dapat dievaluasi ulang.

---

## 2. Reproducibility, Environment & Model Provenance

Seluruh eksperimen dijalankan di virtual environment terisolasi **`experiments/embeddinggemma2/.venv`** tanpa menyentuh `.venv` produksi, `data/cassandra.db`, `data/rag_index.db`, maupun konfigurasi produksi.

| Komponen | Nilai Terverifikasi |
|---|---|
| Model Checkpoint | `google/embeddinggemma-2` (`gated: false`, `license: apache-2.0`) |
| Pinned Revision SHA | `f9972ac22e696a105c482202646979e33e4b5a1e` |
| Lokasi Checkpoint (di luar Git) | `D:\Experiment Area\cache\huggingface\cassandra_m611_embeddinggemma2` |
| Total Unduhan / `model.safetensors` | `1,455.13 MB` / `1,419.94 MB` (`BF16`) |
| `model.safetensors` SHA256 (Verified vs LFS) | `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79` |
| `tokenizer.json` SHA256 (Verified vs LFS) | `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4` |
| Parameter Terukur | Text-only: `271,002,624` (`271.0M`, 413 tensors) · Full: `744,370,000` (`744.4M`, 1,376 tensors) |
| Runtime Library (Isolated Venv) | Python `3.13.17`, `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, `torchaudio 2.11.1`, `transformers 5.27.1`, `sentence-transformers 6.3.0`, `av 19.1.0`, `soundfile 0.14.0`, `Pillow 13.0.0`, `sqlite-vec 0.1.9` |
| Isolated Vector Index | `experiments/embeddinggemma2/benchmark_index.db` (`PRAGMA integrity_check = ok`) |
| Production DB Safety Check | `data/cassandra.db` `PRAGMA integrity_check = ok`, 0 perubahan baris; `data/rag_index.db` belum dibuat/diubah |

---

## 3. Benchmark A — Text Retrieval vs M6.1 Baseline (Dataset Identik 40 Query)

Benchmark A mengimpor **persis 40 query, 25 memori sintetis, dan 8 dokumen lokal (TXT/MD/PDF/DOCX → 14 chunk)** dari `scripts/benchmark_m61_embeddings.py` tanpa mengubah satu kata pun. Setiap konfigurasi dijalankan di subprocess terpisah untuk pengukuran RSS & VRAM murni.

### 3.1 Tabel Perbandingan Utama (768d Native + MRL 512d & 256d)

| Model & Konfigurasi | Params | Load (s) | Peak RSS (MiB) | VRAM Δ (MiB) | Cold (ms) | P50 / P95 (ms) | Batch 25 (docs/s) | **R@1 (40q)** | **R@3 / @5** | **MRR** | **NDCG@5** | Margin (T1−T2) | MRL 512d R@1 | MRL 256d R@1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline M6.1:** `EmbeddingGemma-300M Q8_0` (`llama.cpp` CPU) | ~300M | **1.60** | **353.6** | **0.0** | **1,603\*** | **65.4 / 76.9** | **13.02** | **0.975** | **1.000 / 1.000** | **0.9875** | **0.9908** | **0.2919** | **0.975** | — |
| `EG2 Text-Only 270M` (PyTorch CPU FP32) | 271.0M | 4.68 | 2,080.7 | 0.0 | 293.2 | 117.8 / 152.8 | 9.57 | 0.950 | 1.000 / 1.000 | 0.9750 | 0.9815 | 0.1260 | 0.950 | 0.950 |
| `EG2 Text-Only 270M` (PyTorch CPU BF16) | 271.0M | 4.40 | 1,690.8 | 0.0 | 1,355† | 1,191.7 / 1,740.7 | ~1.4 | 0.950 | 1.000 / 1.000 | 0.9750 | 0.9815 | 0.1258 | 0.950 | 0.950 |
| `EG2 Text-Only 270M` (PyTorch CUDA BF16) | 271.0M | 12.21 | 1,862.0 | +883.0 | ~1,100 | 424.9 / 528.9 | — | 0.950 | 1.000 / 1.000 | 0.9750 | 0.9815 | 0.1258 | 0.950 | 0.950 |
| `EG2 Full 740M` Text-Path (PyTorch CPU BF16) | 744.4M | 16.65 | 2,471.8 | +1.0 | ~1,400 | 976.5 / 1,189.7 | — | 0.950 | 1.000 / 1.000 | 0.9750 | 0.9815 | 0.1258 | 0.950 | 0.950 |
| `EG2 Full 740M` Text-Path (PyTorch CUDA BF16) | 744.4M | 18.27 | 1,866.3 | +1,802.0 | ~1,100 | 432.5 / 473.0 | — | 0.950 | 1.000 / 1.000 | 0.9750 | 0.9815 | 0.1258 | 0.950 | 0.950 |

*\*Baseline M6.1 cold mencakup startup server + query pertama (`1,603 ms`). †CPU Intel Raptor Lake tidak memiliki akselerasi hardware AVX-512 BF16 sehingga BF16 CPU diemulasikan software dan 10× lebih lambat dari FP32 CPU.*

### 3.2 Breakdown Recall@1 per Kategori Query (768d)

| Kategori Query | Jumlah | Baseline `EG1-300M Q8_0` | `EG2 270M` | `EG2 740M` (Text) |
|---|---:|---:|---:|---:|
| Personal Memory (Total) | 20 | **0.950 (19/20)** | 0.900 (18/20) | 0.900 (18/20) |
| Local Documents (Total) | 20 | **1.000 (20/20)** | **1.000 (20/20)** | **1.000 (20/20)** |
| `paraphrase` (Parafrase Formal ID) | 8 | 0.875 | 0.875 | 0.875 |
| `colloquial_id` (Slang/Santai ID) | 8 | **1.000** | 0.875 | 0.875 |
| `hard_negative` (Disambiguasi Ketat) | 10 | **1.000** | **1.000** | **1.000** |
| `mixed_iden` (Campuran ID-EN) | 8 | **1.000** | **1.000** | **1.000** |
| `exact` (Istilah/Nama Persis) | 6 | **1.000** | **1.000** | **1.000** |

**Temuan Kunci Benchmark A:**
- **Kompatibilitas Ruang Vektor Modular Terbukti:** `EG2 Text-Only 270M` dan `EG2 Full 740M` menghasilkan skor teks identik (`R@1 = 0.950`, `MRR = 0.9750`, `margin = 0.1258`) — mematikan encoder vision & audio (`config_kwargs={"vision_config": None, "audio_config": None}`) menjaga 100% kompatibilitas ruang vektor dengan model 740M!
- **Analisis 2 Miss pada `EG2`:** (1) *"Kegiatan di luar jadwal perkuliahan reguler yang dilakukan pengguna di lingkungan kampus?"* (`mem_sport_futsal` 0.7648 vs `mem_owner_intern` 0.7099 — miss yang sama dengan EG1), dan (2) slang Indonesia *"Minuman andalan pas begadang ngoding biar melek apa ya?"* (`mem_drink_matcha` 0.7001 vs `mem_hobby_coffee` 0.6625 — di mana EG1 menang tepat di Rank #1).
- **MRL Sangat Kuat:** Truncation `768d → 512d → 256d` mempertahankan `R@1 = 0.950` (**0.0% degradasi** bahkan pada 256 dimensi, hemat 67% ukuran indeks).
- **Anomali Latensi CUDA pada Batch=1 Text:** Query teks tunggal di CUDA BF16 (`425–433 ms`) lebih lambat daripada CPU FP32 (`118 ms`) karena arsitektur 24-layer Per-Layer Input `EmbeddingGemma 2` memicu ratusan kernel launch PyTorch eager kecil di driver Windows WDDM saat `batch_size=1`. Sebaliknya, pada batch 32 dokumen di GPU, throughput naik ke `17.2 docs/s` (`58 ms/dok`).

---

## 4. Benchmark B — Native Multimodal & Cross-Modal Retrieval (Zero Captioning, Zero STT)

Dataset multimodal nyata disimpan di `experiments/embeddinggemma2/datasets/` dengan manifest & SHA256 lengkap (`dataset_manifest.json`):
- **8 Gambar (B1):** 6 foto realistis (`img_laptop_typing`, `img_university_building`, `img_soccer_match`, `img_coffee_pour_over`, `img_cooking_wok`, `img_robot_lab`) + 2 diagram teknis (`img_neural_net_diagram`, `img_rag_architecture`).
- **6 Audio Mentah 16 kHz Mono WAV (B2, sumber Wikimedia Commons CC0/PD/CC-BY):** rekaman suara Bahasa Indonesia (`aud_indonesian_speech`), narasi Bahasa Inggris (`aud_english_speech`), hujan deras (`aud_heavy_rain`), ketikan keyboard mekanikal IBM Model M (`aud_keyboard_typing`), musik piano solo (`aud_piano_music`), gonggongan anjing (`aud_dog_barking`).
- **6 Video MP4 Pendek 480p (B3, sumber Wikimedia Commons CC-BY/CC-BY-SA, 4.9–7.0s, dekode PyAV 1.0 fps):** memasak di kompor (`vid_cooking`), robot memindahkan paket (`vid_robot_demo`), jogging tepi sungai (`vid_running`), ombak pantai (`vid_ocean_waves`), lalu lintas mobil kota (`vid_city_traffic`), mengetik cepat di keyboard (`vid_keyboard_typing`).

### 4.1 Hasil Akurasi Multimodal & Cross-Modal (`768d`, `512d`, `256d`)

| Sub-Benchmark | Query | **768d R@1** | **768d R@3** | **768d MRR** | **768d NDCG@5** | Margin (T1−T2) | **MRL 512d R@1** | **MRL 256d R@1** | Breakdown Bahasa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **B1. Text → Image** | 16 | **1.000 (16/16)** | 1.000 | **1.000** | **1.000** | 0.1754 | **1.000** | **1.000** | ID: `8/8 (1.000)` · EN: `8/8 (1.000)` |
| **B2. Text → Audio** | 12 | **0.917 (11/12)** | 0.917 | **0.917** | **0.917** | 0.0709 | **0.917** | **0.917** | ID: `5/6 (0.833)` · EN: `6/6 (1.000)` |
| **B3. Text → Video** | 12 | **1.000 (12/12)** | 1.000 | **1.000** | **1.000** | 0.1161 | **1.000** | **1.000** | ID: `6/6 (1.000)` · EN: `6/6 (1.000)` |
| **B4a. Image → Text** | 8 | **1.000 (8/8)** | 1.000 | **1.000** | **1.000** | 0.1314 | **1.000** | **1.000** | 8 gambar → 17 dok ID |
| **B4b. Audio → Text** | 6 | **0.833 (5/6)** | 1.000 | **0.889** | **0.917** | 0.0535 | **0.833** | **0.833** | 6 WAV → 17 dok ID |
| **B4c. Video → Text** | 6 | **0.833 (5/6)** | 1.000 | **0.917** | **0.939** | 0.0515 | **0.833** | **0.833** | 6 MP4 → 17 dok ID |
| **B4d. Unified Text → 20 Media Campur** | 20 (ID) | **0.800 (16/20)** | 0.950 | **0.875** | **0.895** | 0.0765 | **0.800** | **0.800** | `sqlite-vec` top-1: **`16/20`** |

### 4.2 Bukti Kuat Ruang Vektor Terpadu & Analisis Miss

1. **Bukti Nyata Alignment Lintas-Modalitas:** Pada **B4d** saat 8 gambar, 6 audio, dan 6 video dicampur dalam satu partisi `sqlite-vec`:
   - Query `"Foto seseorang sedang mengetik di laptop."` mengembalikan **Top-1 `vid_keyboard_typing` (0.7196)**, **Top-2 `img_laptop_typing` (0.6672)**, dan **Top-3 `aud_keyboard_typing` (0.6524)** — ketiga modalitas berbeda tentang *mengetik keyboard* berkumpul berurutan di Top-3!
   - Query `"Video seseorang sedang memasak."` mengembalikan Top-1 `img_cooking_wok` (0.6697) dan Top-2 `vid_cooking` (0.6569).
   - Query `"Video demonstrasi robot."` mengembalikan Top-1 `img_robot_lab` (0.6596) dan Top-2 `vid_robot_demo` (0.6506).
   - **Implikasi Arsitektur Penting:** Model benar-benar menyatukan makna lintas-modalitas, namun kata modalitas (*"Foto..."* vs *"Video..."*) tidak selalu mengalahkan kesamaan semantik konten. Karena itu, **filter metadata `modality` (`partition key`) pada `sqlite-vec` wajib digunakan** saat pengguna secara eksplisit meminta jenis media tertentu!
2. **Kelemahan Halus Audio Lintas-Bahasa (B2 & B4b):**
   - Pada B2, seluruh query Bahasa Indonesia (`"Rekaman seseorang sedang berbicara dalam bahasa Indonesia."`, `"Suara hujan deras."`, `"Suara keyboard sedang diketik."`, piano, anjing) tepat **Rank #1**, namun query *"Rekaman seseorang berbicara narasi dalam bahasa Inggris."* justru memilih `aud_indonesian_speech` (`0.6150`) karena adanya bias kesamaan bahasa teks query (Indonesia) dengan audio berbahasa Indonesia; saat query berbahasa Inggris dipakai, `aud_english_speech` tepat di Rank #1 (`6/6 = 1.000`).
   - Pada B4b (`Audio → Text`), 5 dari 6 klip audio tepat Rank #1, hanya `aud_piano_music` turun ke Rank #3 (`0.5456`).
3. **MRL Multimodal Luar Biasa:** Truncation `768d → 512d → 256d` menghasilkan **0.0% penurunan Recall@1** di seluruh 7 sub-benchmark multimodal (`B1–B4d`).

---

## 5. Benchmark C — Memory, Latency & Live Co-Residency bersama `Qwen3.5-4B Q4_K_M`

### 5.1 Stage 1 (CPU-Only) vs Stage 2 (GPU CUDA BF16) — Full 740M

| Metrik | Stage 1: Full 740M CPU BF16 | Stage 2: Full 740M CUDA BF16 (RTX 3050) | Percepatan GPU |
|---|---:|---:|---:|
| Seluruh 4 Modalitas Berhasil? | **Ya (4/4)** | **Ya (4/4)** | — |
| Model Load Time | `16.06 s` | `18.84 s` | — |
| Idle / Peak Worker RSS RAM | `2,380.0 / 2,398.6 MiB` | `1,057.2 / 2,117.8 MiB` | -281 MiB RSS |
| Idle / Peak GPU VRAM | `77.0 / 77.0 MiB` (**Δ `0.0 MiB`**) | `1,595.0 / 2,039.0 MiB` (`torch max: 1,689.2 MiB`) | +1,962 MiB VRAM |
| VRAM Setelah `del model + empty_cache()` | `77.0 MiB` | `209.0 MiB` (**+132 MiB konteks CUDA tertahan**) | Harus exit proses |
| Text Cold / Warm P50 | `1,114.9 / 700.0 ms` | `2,615.8 / 440.1 ms` (P95 `598.3 ms`) | 1.6× |
| **Image (1024×1024) Single** | **`83,171.5 ms` (83.2 dtk)** | **`759.9 ms` (0.76 dtk)** | **109× lebih cepat** |
| **Audio (8s 16 kHz WAV) Single** | **`48,897.4 ms` (48.9 dtk)** | **`795.8 ms` (0.80 dtk)** | **61× lebih cepat** |
| **Video (PyAV 1 fps) Single** | **`159,359.5 ms` (159.4 dtk, 4 fr)** | **`1,209.6 ms` (1.21 dtk, 7 fr)** | **132× lebih cepat** |
| Batch 32 Teks Throughput | — | `1,860.8 ms` (**17.2 docs/s**) | — |
| CPU Utilization (rata-rata proses) | `614.8%` (~6+ core penuh) | Rendah | — |

### 5.2 Stage 3 — Live Co-Residency Test bersama Produksi `Qwen3.5-4B Q4_K_M` (`-c 4096 -ngl 99`)

Baseline `Qwen3.5-4B` sendiri saat berjalan di `llama-server.exe`: **`VRAM = 3,265 MiB`** (`free = 2,738 MiB`), `qwen_rss = 3,466 MiB`, `RAM_avail = 1,079 MiB`, respons Bahasa Indonesia live `559 ms` (`warm_ok = True`).

| Kombinasi Co-Residency (+ Qwen3.5-4B GPU) | Status | Load (s) | Embed Op (ms) | VRAM Peak / Min Free (MiB) | RAM Min Avail (MiB) | Qwen Concurrent Chat | Penilaian Stabilitas |
|---|---|---:|---:|---:|---:|---|---|
| `EG2 270M CPU BF16` | **Aborted (RAM Guard)** | — | — | `3,265 / 2,738` | `900.1` (< guard `1,000`) | — | Tidak aman di 12 GB RAM saat Qwen aktif |
| `EG2 270M CUDA BF16` | **Passed** | 6.90 | 1,749.8 (1 txt) | `3,915 / 2,088` | **`654.1`** (sangat ketat!) | **OK (`1,128 ms`)** | Jalan, tapi sisa RAM host < 700 MiB rawan swap |
| `EG2 740M CUDA BF16` | **Passed** | 10.81 | 2,262.4 (txt+img) | **`4,931 / 1,072`** | **`1,009.8`** (ketat!) | **OK (`804 ms`)** | **Layak secara kondisional HANYA on-demand + exit proses saat idle** |
| `EG2 740M CPU BF16` | **Aborted (RAM Guard)** | — | — | `3,265 / 2,738` | `2,221.4` (< guard `2,400`) | — | Tidak aman di 12 GB RAM & terlalu lambat |

**Kesimpulan Acceptance Gate Hardware:**
- **CPU-only Full 740M** gagal acceptance gate (83–159 detik/media + 2.4 GB RAM).
- **Always-on Resident PyTorch 740M** berisiko pada laptop 12 GB RAM / 6 GB VRAM (menyisakan hanya ~1 GB VRAM & ~1 GB RAM ketika Qwen3.5-4B + PySide6 + aplikasi pengguna lain berjalan bersamaan).
- **On-Demand Subprocess Worker (GPU CUDA BF16)** **LOLOS acceptance gate secara kondisional**: ketika pengguna meminta indexing atau pencarian media/Exa multimodal, subprocess worker di-spawn on-demand, melakukan batch embedding (`0.76–1.21 s/media`), lalu **terminasi penuh** untuk mengembalikan 100% VRAM (`1.6–2.0 GB`, termasuk `~209 MiB` konteks CUDA) dan 100% RAM (`~1.9 GB`) sebelum sesi kembali ke mode chat biasa.

---

## 6. Benchmark D — Kompatibilitas External Web RAG (Exa Search)

Simulasi offline penuh (`live_exa_calls_made = 0`, tanpa API key Exa, tanpa transmisi memori personal) dijalankan melalui `experiments/embeddinggemma2/benchmark_d_exa_compatibility.py`.

### 6.1 Pemetaan Konten Exa ke Pipeline Multimodal CASSANDRA

| Jenis Konten dari Exa | Cara Perolehan | Jalur Pemrosesan Lokal | Input ke `EmbeddingGemma 2` |
|---|---|---|---|
| **Webpage Text / Highlights** | Langsung dari Exa Search / Contents API (`text`, `highlights`) | Sanitasi HTML/Markdown → chunk 300–400 token | `title: <title> \| text: <chunk>` |
| **Image URL** (termasuk `image` metadata Exa) | Fetch lokal bervalidasi via `SafeExternalMediaPolicy` | Validasi HTTPS + DNS public IP + MIME + magic bytes + batas `8 MB` | `{"image": local_temp_path}` |
| **Audio URL** (podcast/rekaman yang dirujuk Exa) | Fetch lokal bervalidasi | Validasi + batas `12 MB` + transkode PyAV ke 16 kHz mono WAV (potong durasi maks) | `{"audio": local_wav_path}` |
| **Video URL** (klip pendek yang dirujuk Exa) | Fetch lokal bervalidasi | Validasi + batas `25 MB` + sampling PyAV `1.0 fps` (maks 8–16 frame) | `{"video": list[PIL.Image]}` |
| **PDF / Visual Document URL** | Fetch lokal bervalidasi (atau teks langsung bila Exa sudah mengekstraknya) | Batas `15 MB`, magic `%PDF-` → ekstrak teks (`pypdf`) dan/atau render halaman visual (diagram/tabel) | Teks (`title/text`) dan/atau gambar halaman (`{"image": page_img}`) |

### 6.2 Hasil Pengujian Keamanan & Retrieval Simulasi Exa

- **Privacy Boundary (`QuerySanitizer`):** query mengandung email (`aris@example.com`), alamat jalan (`Jl. Pandanaran No 45`), dan nama personal (`Nadira Putri`) berhasil dibersihkan (`email_stripped=True`, `address_stripped=True`, `personal_name_stripped=True`, `removed_elements=["email", "street_address", "personal_memory_value"]`).
- **Adversarial Security Gate (`SafeExternalMediaPolicy`):** **9/9 serangan terblokir** (`ssrf_loopback` 127.0.0.1, `ssrf_aws_imds` 169.254.169.254, `ssrf_rfc1918` 192.168.1.10, `scheme_file`, `scheme_http`, `domain_unapproved`, `forged_exe_as_jpg` via magic bytes `MZ`, `forbidden_mime`, dan `oversized_image` > 8 MB).
- **Unified Multimodal Retrieval + Citation Provenance:** 5 konten simulasi Exa (webpage text, diagram PNG, audio WAV, video MP4, PDF paper) yang disimpan di `benchmark_index.db` mencapai **`5/5 Top-1`** pada query Bahasa Indonesia, lengkap dengan metadata sitasi (`exa_id`, `source_url`, `domain`, `title`, `published_date`, `fetched_at_utc`, `orig_modality`, `retrieval_mode`, `content_sha256`, `trust_tier = external_web_untrusted_quote_only`).

---

## 7. Jawaban Langsung 10 Pertanyaan Wajib Evaluasi (Section 10)

1. **Apakah model berhasil dijalankan di environment CASSANDRA?**  
   **Ya.** `google/embeddinggemma-2` (revisi `f9972ac2`) berjalan sukses pada Windows 11 + Python `3.13.17` + RTX 3050 menggunakan isolated venv (`sentence-transformers 6.3.0`, `transformers 5.27.1`, `torch 2.11.0+cu128`, `av 19.1.0`), baik konfigurasi Text-Only `271.0M` maupun Full `744.4M`.
2. **Apakah seluruh modalitas berhasil di-embed?**  
   **Ya (4/4: text, image, audio, video)** di CPU maupun GPU, menghasilkan vektor 768d unit L2-norm (`1.000000`) tanpa NaN/Inf. Khusus video di Windows/Py3.13 memerlukan PyAV frame decoding.
3. **Apakah text query berhasil mencari gambar, audio, dan video?**  
   **Ya, sangat akurat tanpa captioning & tanpa STT:** Text→Image **`1.000` (16/16)**, Text→Video **`1.000` (12/12)**, Text→Audio **`0.917` (11/12)**, Image→Text **`1.000`**, Audio→Text **`0.833`**, Video→Text **`0.833`**, dan Unified 20-Media Pool **`0.800` (16/20)** via `sqlite-vec`.
4. **Seberapa baik akurasinya dibanding baseline?**  
   Untuk **teks (Benchmark A, 40 query M6.1)**, `EmbeddingGemma 2` (`R@1 = 0.950`, `MRR = 0.9750`, margin `0.126`) sedikit di bawah baseline M6.1 `EmbeddingGemma-300M Q8_0` (`R@1 = 0.975`, `MRR = 0.9875`, margin `0.292`) pada satu query slang Indonesia (*"begadang biar melek"*). Namun untuk **multimodal native**, baseline M6.1 tidak memiliki kemampuan image/audio/video sama sekali (0%), sementara `EmbeddingGemma 2` mencapai `0.917–1.000` dengan 0% kehilangan akurasi hingga MRL `256d`.
5. **Apakah full multimodal model cukup ringan untuk hardware CASSANDRA?**  
   **Tidak untuk mode always-on / CPU-only**, tetapi **cukup layak untuk mode GPU on-demand subprocess**. Full 740M GPU BF16 memakai `1.60–2.04 GB` VRAM & `1.91–2.12 GB` RAM; bersama `Qwen3.5-4B` (`3.27 GB` VRAM) puncak VRAM mencapai `4.93 GB / 6.14 GB` (sisa `1.07 GB` VRAM dan `1.01 GB` RAM).
6. **Runtime mana yang paling layak?**  
   - Untuk **text-only harian (M6.2):** **`llama.cpp` CPU (`EmbeddingGemma-300M Q8_0`)** jauh paling unggul (`354 MiB` RAM, `0 MiB` VRAM, `65 ms` P50).  
   - Untuk **multimodal `EmbeddingGemma 2` saat ini:** **Isolated PyTorch CUDA BF16 subprocess (`sentence-transformers >= 6.1.0` + `transformers >= 5.24` + `av` PyAV)** yang otomatis mati (process exit) setelah idle. `llama.cpp` belum mendukung encoder vision+audio `embedding_gemma2`.
7. **Apakah cocok digunakan untuk External Web RAG dengan Exa?**  
   **Sangat cocok (secara kondisional)** — khususnya untuk meranking dan mengindeks halaman web, diagram/gambar, PDF visual, audio, dan klip video pendek yang ditemukan Exa ke dalam satu ruang vektor 768d/512d tunggal, dengan syarat wajib melewati `QuerySanitizer` dan `SafeExternalMediaPolicy` (SSRF, HTTPS, domain allowlist, MIME + magic bytes, size limit, timeout).
8. **Apakah ada kendala Windows/Python 3.13?**  
   **Ya, ditemukan 3 kendala nyata:**
   1. `sentence-transformers[video]` gagal mendekode path file video default karena `torchvision 0.26` menghapus `read_video` dan `torchcodec` tidak tersedia di Windows tanpa DLL FFmpeg → **terselesaikan 100% via PyAV (`av 19.1.0`)**.
   2. CPU Intel Raptor Lake tidak punya AVX-512 BF16 sehingga `bfloat16` di CPU 10× lebih lambat dari `float32` (`1,192 ms` vs `118 ms` untuk teks; `83–159 dtk` untuk media).
   3. PyTorch CUDA menahan `~209 MiB` VRAM driver context sesudah `del model` + `empty_cache()` → hanya bersih 100% jika dijalankan sebagai subprocess terpisah yang di-terminate saat idle.
9. **Apakah perlu mengubah desain `EmbeddingProvider`?**  
   **Ya, perlu perluasan backward-compatible (bukan rewrite):** pertahankan `EmbeddingBackend` text-only M6.1 untuk jalur teks, dan tambahkan interface `MultimodalEmbeddingBackend` / `MediaInput(modality, text, path_or_frames)` + partisi `model_id` & `modality` eksplisit di `rag_index.db` agar vektor `EmbeddingGemma-300M` (text hot-path) dan `EmbeddingGemma 2` (multimodal space) tidak pernah tercampur.
10. **Apakah layak dijadikan production embedding engine?**  
    **Kondisional (Dual-Tier):**
    - **Jangan** langsung menggantikan `EmbeddingGemma-300M Q8_0 (llama.cpp)` untuk M6.2 Personal Memory & Local Text RAG (karena 5.9× lebih berat di RAM dan sedikit lebih lambat/rendah pada slang teks).
    - **Layak** diadopsi secara bertahap pada **M6.3+ / M6.4+** sebagai **on-demand GPU multimodal engine** (isolated subprocess + PyAV + MRL 512d + auto-terminate idle) untuk dokumen visual, foto/audio/video lokal, dan External Web RAG Exa.

---

## 8. Deliverables & Verification Status

### Implemented & Verified (100% Terisolasi di `experiments/embeddinggemma2/`)
- [download_model.py](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/download_model.py) & [model_manifest.json](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/model_manifest.json) — SHA256 LFS terverifikasi.
- [runtime_config.json](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/runtime_config.json) & [README.md](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/README.md).
- [generate_diagrams.py](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/generate_diagrams.py), [prepare_multimodal_dataset.py](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/prepare_multimodal_dataset.py), & [dataset_manifest.json](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/datasets/dataset_manifest.json) (8 gambar, 6 audio 16 kHz WAV, 6 video MP4).
- [benchmark_index.py](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/benchmark_index.py) → `benchmark_index.db` (`PRAGMA integrity_check = ok`).
- [benchmark_a_text.py](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/benchmark_a_text.py) → [benchmark_a_text_results.json](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/outputs/benchmark_a_text_results.json).
- [benchmark_b_multimodal.py](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/benchmark_b_multimodal.py) → [benchmark_b_multimodal_results.json](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/outputs/benchmark_b_multimodal_results.json).
- [benchmark_c_memory_coresidency.py](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/benchmark_c_memory_coresidency.py) → [benchmark_c_memory_results.json](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/outputs/benchmark_c_memory_results.json).
- [benchmark_d_exa_compatibility.py](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/benchmark_d_exa_compatibility.py) → [benchmark_d_exa_results.json](file:///d:/Experiment Area/Project/CASSANDRA/experiments/embeddinggemma2/outputs/benchmark_d_exa_results.json).

### Production Safety Verification
- `data/cassandra.db`: `PRAGMA integrity_check = ok`, 0 perubahan data.
- `data/rag_index.db`: tidak disentuh.
- Production `.venv`, `configs/app_config.json`, model `Qwen3.5-4B Q4_K_M`, dan `models/gguf/embeddings/`: 100% tidak diubah.
- Git: tetap pada branch `RAG`, belum ada `commit` maupun `push`.
