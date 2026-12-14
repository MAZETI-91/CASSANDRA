# CASSANDRA M6.3 — Local Multimodal Knowledge RAG Report

**Project:** CASSANDRA  
**Branch:** `RAG`  
**Status:** Implemented & Verified  
**Knowledge Root:** `data/knowledge/` (owner-selected files/folders only)  
**Index Store:** `data/rag_index.db` (Schema v2 — non-destructive extension)  
**Vision Engine:** `Qwen3.5-4B Q4_K_M` + `mmproj-Qwen3.5-4B-Q8_0.gguf` (single production llama.cpp CUDA server, serialized via `PriorityGpuGate`)  
**Text Embedding Provider:** `EmbeddingGemma-300M Q8_0` (CPU-only `--device none -ngl 0`, 0.0 MiB GPU VRAM)

---

## 1. Supported Modalities & Processing Pipelines

| Modality | Extensions | Extraction & Indexing Pipeline | Visual Re-Inspection Support |
|---|---|---|---|
| **Plain Text / Markdown (C1)** | `.txt`, `.md`, `.markdown` | Heading-aware section parsing → overlapping chunks (~350 tok) → `rag_document_chunks` + FTS5 + EmbeddingGemma-300M (`sqlite-vec`) | N/A |
| **PDF + Visual Pages (C1 + C3)** | `.pdf` | `pypdf` page-aware text chunks (primary source) + selective `pypdfium2` visual page rendering (pages with embedded images, sparse text `<120` chars, or diagram captions; capped at 8 pages/doc, max 1024 px) → `Qwen3.5-4B Vision` grounded description → `rag_visual_assets` + FTS5 + EmbeddingGemma-300M | Cached page JPEG (`data/rag_assets/<doc_id>/pdf_page_NNN.jpg`) passed directly to Qwen3.5-4B Vision for fine-grained inspection (e.g. page 5 diagram) |
| **DOCX + Embedded Images (C1 + C3)** | `.docx` | `python-docx` heading/paragraph/table chunks + embedded `image/*` part extraction (capped at 8/doc) → `Qwen3.5-4B Vision` → `rag_visual_assets` + FTS5 + EmbeddingGemma-300M | Cached embedded image JPEG path retained |
| **Standalone Images (C2)** | `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp` | `Pillow` validation/EXIF-transpose/safe resize → `Qwen3.5-4B Vision` (strict grounded non-speculative prompt) → `rag_visual_assets` + FTS5 + EmbeddingGemma-300M | Original image file path retained for direct Qwen3.5-4B Vision inspection at answer time |
| **Local Video (C4 — Visual Only)** | `.mp4`, `.mkv`, `.webm`, `.mov`, `.avi` | **PyAV (`av`, bundled FFmpeg)** adaptive scene-change (L1 grayscale thumbnail delta) + temporal coverage sampling (capped at 8 frames, max 768 px) → `Qwen3.5-4B Vision` frame descriptions → `rag_visual_assets` + FTS5 + EmbeddingGemma-300M with exact `timestamp_sec` and `MM:SS` | Cached frame JPEG path + timestamp (`MM:SS`) returned; **strictly visual-only** (`audio_analyzed: false, visual_only: true` — Voice Gate enforced) |

## 2. Files Added & Updated

| File | Role |
|---|---|
| `core/llama_server_manager.py` | Backward-compatible `mmproj` configuration (`-mm`, `--mmproj-offload`/`--no-mmproj-offload`, `--image-max-tokens`, SHA-256 verification, safe fallback to `--no-mmproj`) |
| `core/backends/llama_cpp_backend.py` | Adaptive VRAM OOM fallback (`mmproj_offload=False` before reducing `-ngl`) |
| `core/vision_client.py` | `QwenVisionService`, `PriorityGpuGate` (interactive chat preempts background indexing), safe Pillow `encode_image_to_data_url`, and strict grounded non-speculative vision prompts |
| `rag/vector_store.py` | Non-destructive schema v2 (`rag_visual_assets`, `rag_visual_assets_fts`), direct page lookup (`page_number=N`), and `search_local_knowledge_hybrid()` fusing FTS5 + `sqlite-vec` via RRF (`k=60`) |
| `rag/multimodal_ingestor.py` | `MultimodalKnowledgeIngestor`, `render_pdf_visual_pages` (`pypdfium2`), `extract_docx_embedded_images`, `extract_video_frames_adaptive` (`av` visual-only), SHA-256 change detection, boundary enforcement, and full cascade deletion |
| `tests/test_m63_local_multimodal_rag.py` | Automated tests covering 5-page PDF + page-5 topology diagram, DOCX + table + embedded image, standalone PNG, real `.mp4` video adaptive frame extraction + timestamp retrieval, change detection, boundary enforcement, and cascade deletion |

## 3. Live Qwen3.5-4B Vision Hardware Verification (RTX 3050 6 GB)

Verified live against `tools/llama.cpp/llama-server.exe` + `Qwen3.5-4B-Q4_K_M.gguf` + `mmproj-Qwen3.5-4B-Q8_0.gguf` (`349.90 MB`, SHA-256 `5a5ba634d46f9888599963bfc52194eadf099e1efdbee46d71957d911cf62654`):

- **Startup + Load Time:** `11.58 s` (`vision_enabled=True`, GPU offload active)
- **VRAM After Load:** `3,665 MiB` used / `2,338 MiB` free (out of `6,144 MiB`)
- **Peak VRAM During Vision Inference:** **`3,697 MiB`** (`+32 MiB` over idle loaded server — ~`2.3 GiB` VRAM headroom preserved!)
- **Vision Inference Latency:** `2.29 s` – `3.19 s` per image (`768px` max edge, `543–595` prompt tokens, `69–92` generated tokens)
- **Visual Accuracy (zero filename leaked to prompt):**
  - `img_neural_net_diagram.png`: accurately read all four layers (`Input Layer x1-x4`, `Hidden Layer 1 h1,1-h1,6`, `Hidden Layer 2 h2,1-h2,5`, `Output Layer y1-y3`) and left-to-right data flow.
  - `img_laptop_typing.jpg`: accurately identified hands typing code on a silver laptop on a wooden desk alongside coffee cup, phone, spiral notebook, and pen, explicitly stating no legible text labels were present.
- **Unload Cleanup:** VRAM returned cleanly to `24 MiB` (`5,979 MiB` free), system RAM recovered cleanly to `4,654.7 MiB` available.

## 4. Automated Test Verification

- `tests/test_m63_local_multimodal_rag.py` + `tests/test_m62_hybrid_personal_rag.py` + `tests/test_m61_embedding_vector_index.py`: **`14 passed, 0 failed`**.
- Voice Gate check: verified `audio_analyzed=False` and `visual_only=True` on every extracted video frame; zero audio decoding/STT present.
