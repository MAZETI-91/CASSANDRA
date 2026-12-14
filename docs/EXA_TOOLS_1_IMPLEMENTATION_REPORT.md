# CASSANDRA — EXA-TOOLS-1 Implementation & Live Validation Report

**Milestone:** `EXA-TOOLS-1` (Exa Tool Layer Implementation)  
**Branch:** `RAG` (belum di-commit/push, menunggu review Owner)  
**Model Utama:** `Qwen3.5-4B Q4_K_M` (`llama.cpp` CUDA, RTX 3050 6 GB Laptop GPU, RAM 12 GB)  
**External Search Default:** **OFF** (`configs/app_config.json` -> `hybrid_rag.external_search_enabled: false`)  
**Voice Gate:** **Terjaga 100%** (tidak ada fitur voice/audio yang disentuh)

---

## 1. Audit Komponen Eksisting (M6.4 – M6.6)

Sebelum menambah kode baru, seluruh infrastruktur RAG & tool calling yang sudah ada diaudit agar tidak terjadi duplikasi klien HTTP, vault rahasia, atau kebijakan keamanan:

| Komponen Eksisting | File | Status Audit | Tindakan EXA-TOOLS-1 |
|---|---|---|---|
| `ExaSearchProvider` | `rag/exa_provider.py` | Sudah punya `ExaConfig`, budget sesi, retry/backoff, dan `search_with_privacy_guard()` untuk `/search` dasar. Belum punya `/contents`, `test_connection()`, normalisasi payload tool, atau pelacakan `costDollars.total` & `search`/`contents` terpisah. | **Diperluas in-place** (kompatibilitas M6.4 tetap penuh). |
| `ExaApiKeyVault` | `rag/exa_security.py` | Sudah menggunakan enkripsi Windows DPAPI (`windows_dpapi_v1`) di `data/rag_secrets.json` (gitignored) dengan fingerprint ter-mask. | **Dipakai langsung tanpa duplikasi.** |
| `QuerySanitizer` | `rag/query_sanitizer.py` | Sudah membersihkan nama/fakta personal & judul dokumen lokal sebelum keluar ke internet. | **Ditegakkan di batas provider** dengan `private_terms_supplier` segar di setiap pemanggilan tool. |
| `SafeExternalMediaFetcher` | `rag/exa_security.py` | Sudah memvalidasi URL HTTPS dan memblokir SSRF (loopback, IP privat, link-local). | **Dipakai langsung untuk validasi URL di `exa_get_contents`.** |
| `ToolOrchestrator` & `ToolPolicy` | `core/tool_orchestrator.py` | Sudah memvalidasi allowlist, tipe JSON dasar, `additionalProperties`, dan `max_rounds <= 3`. Belum memvalidasi `enum`, `minimum`/`maximum`, `minItems`/`maxItems`, `items.type`, dan turn-reset hook. | **Diperluas backward-compatible.** |
| `AgenticRagOrchestrator` | `rag/agentic_orchestrator.py` | Sudah memiliki routing Tier 0/1/2, RRF, dan integrasi `ExaSearchProvider`. | **Diperluas** dengan tool `exa_search` + `exa_get_contents`, disiplin highlights-first, deteksi URL eksplisit, dan provenance penuh. |
| `KnowledgeRagDialog` & `ChatPanel` | `desktop/ui/knowledge_dialog.py`, `desktop/ui/chat_panel.py` | Sudah memiliki tab `Web Eksternal / Exa` dan badge `Web Exa: AKTIF`. Belum memiliki tombol `Test Exa Connection`, rincian panggilan `search`/`contents`, serta estimasi biaya sesi dari Exa. | **Diperluas in-place.** |

---

## 2. Daftar File yang Dimodifikasi & Dibuat

### File Dimodifikasi
- `core/tool_orchestrator.py` — Penambahan validasi schema `ToolPolicy` (`enum`, `minimum`, `maximum`, `minItems`, `maxItems`, `items.type`) dan `ToolOrchestrator.add_turn_reset_hook()`.
- `rag/exa_provider.py` — Implementasi penuh `exa_search()` (`POST /search`), `exa_get_contents()` (`POST /contents`), `test_connection()` (lightweight probe), klasifikasi error terstruktur (`ExaApiHttpError`), normalisasi output tanpa fabrikasi metadata, serta tracking `session_search_calls`, `session_contents_calls`, dan `session_estimated_cost_usd` dari `costDollars.total`.
- `rag/agentic_orchestrator.py` — Registrasi `exa_search` & `exa_get_contents`, routing otomatis untuk URL eksplisit (`exa_get_contents`) dan riset/freshness (`exa_search`), disiplin highlights-first (tidak memanggil `/contents` ulang bila `/search` sudah membawa highlights memadai), dan formatting provenance penuh.
- `desktop/ui/knowledge_dialog.py` — Penambahan tombol asinkron `Test Exa Connection` + label status klasifikasi (`Connected | Invalid API key | Rate limited | Network failure | Service unavailable`), rincian `search`/`contents`, serta estimasi biaya sesi aktual dari Exa.
- `desktop/main.py` — Registrasi `exa_search` dan `exa_get_contents` ke `ToolOrchestrator` dengan allowlist `ToolPolicy` (`get_local_datetime`, `exa_search`, `exa_get_contents`) dan hook reset `ExaTurnBudget` tiap turn.

### File Baru
- `rag/exa_tools.py` — Definisi schema JSON ketat (`EXA_SEARCH_PARAMETERS_SCHEMA`, `EXA_GET_CONTENTS_PARAMETERS_SCHEMA`), `ExaTurnBudget` thread-safe (`max_search_calls=2`, `max_contents_calls=1`, `max_total_calls=3`), dan builder `build_exa_tool_definitions()`.
- `tests/test_exa_tools_1.py` — 7 unit & integration test terotomatisasi untuk schema, SSRF, `ToolPolicy`, per-turn budget, error handling, highlights-first, dan UI `KnowledgeRagDialog`.
- `docs/EXA_TOOLS_1_IMPLEMENTATION_REPORT.md` — Laporan implementasi dan hasil validasi live ini.

### Invarian Produksi yang Tidak Diubah
- `configs/app_config.json`: `hybrid_rag.external_search_enabled` tetap `false` (default OFF).
- `data/cassandra.db`: Tidak dimodifikasi (`PRAGMA integrity_check = ok`).
- Phase 2 `exa_code_context` (`POST /context`) dan Exa Agent API **tidak** diimplementasikan pada milestone ini sesuai ruang lingkup.

---

## 3. Skema Tool & Batas Per-Turn (`rag/exa_tools.py`)

Kedua tool menggunakan `additionalProperties: false` dan **tidak pernah** mengekspos parameter API key kepada LLM.

### 3.1 Tool 1 — `exa_search` (`POST https://api.exa.ai/search`)
- **Parameter diizinkan:**
  - `query` (`string`, required) — dibersihkan lagi oleh `QuerySanitizer` di batas provider.
  - `search_type` (`enum`: `"auto" | "fast" | "deep-lite" | "deep"`, default `"auto"`; `"deep-reasoning"` sengaja dinonaktifkan).
  - `num_results` (`integer`, `1..10`, default `5`).
  - `category` (`enum`: `"research paper" | "news" | "company" | "personal site" | "financial report" | "pdf" | "people" | "tweet"`, juga menerima varian hyphen seperti `"research-paper"` lalu dinormalisasi).
  - `include_domains` (`array[string]`, maks `10`, opsional).
  - `exclude_domains` (`array[string]`, maks `10`, opsional).
  - `freshness_hours` (`integer`, `-1..720`, opsional; dipetakan ke `contents.maxAgeHours`, dipisahkan dari tanggal publikasi artikel).
  - `include_highlights` (`boolean`, default `true`).
- **Normalized output:**
  ```json
  {
    "status": "success",
    "query": "<sanitized_query>",
    "results": [
      {
        "title": "...",
        "url": "...",
        "published_date": "... atau null",
        "author": "... atau null",
        "highlights": ["..."],
        "score": null,
        "source_type": "web",
        "crawl_freshness_hours": 72,
        "retrieved_at": "2026-12-14T12:41:39.175320+00:00",
        "exa_result_id": "..."
      }
    ],
    "request_id": "...",
    "cost": 0.007
  }
  ```

### 3.2 Tool 2 — `exa_get_contents` (`POST https://api.exa.ai/contents`)
- **Parameter diizinkan:**
  - `urls` (`array[string]`, `minItems: 1`, `maxItems: 5`, required; setiap URL divalidasi HTTPS + anti-SSRF).
  - `content_mode` (`enum`: `"highlights" | "text"`, default `"highlights"`).
  - `max_age_hours` (`integer`, `-1..720`, opsional; dipetakan ke `maxAgeHours` top-level).
  - `max_characters` (`integer`, `200..4000`, default `1200` highlights / `2800` text, hard cap `4000`).
- **Normalized output:**
  ```json
  {
    "status": "success",
    "pages": [
      {
        "title": "...",
        "url": "...",
        "published_date": "... atau null",
        "author": "... atau null",
        "content": "...",
        "content_mode": "highlights",
        "source_type": "web",
        "retrieved_at": "..."
      }
    ],
    "request_id": "...",
    "cost": 0.001
  }
  ```

### 3.3 Batas Eksekusi Per-Turn (`ExaTurnBudget`)
- Maksimum **`2`** panggilan `exa_search` per turn.
- Maksimum **`1`** panggilan `exa_get_contents` per turn.
- Maksimum **`3`** total panggilan tool eksternal Exa per turn.
- Budget di-reset otomatis di awal setiap `ToolOrchestrator.run()` melalui `add_turn_reset_hook(turn_budget.reset)`.

---

## 4. Verifikasi Request/Response REST API Exa

Diverifikasi terhadap dokumentasi resmi `https://exa.ai/docs` dan dikonfirmasi langsung melalui panggilan live ke `https://api.exa.ai`:

- **Base URL & Auth:** `https://api.exa.ai`, header `x-api-key: <DPAPI_decrypted_key>` dan `Content-Type: application/json`.
- **`POST /search` payload aktual:**
  ```json
  {
    "query": "...",
    "type": "auto",
    "numResults": 5,
    "category": "research paper",
    "includeDomains": ["arxiv.org"],
    "contents": {
      "highlights": true,
      "maxAgeHours": 72
    }
  }
  ```
- **`POST /contents` payload aktual (top-level):**
  - Mode `highlights`: `{"urls": ["..."], "highlights": {"maxCharacters": 900}, "maxAgeHours": 168}`
  - Mode `text`: `{"urls": ["..."], "text": {"maxCharacters": 1500}, "maxAgeHours": 168}`
- **Pemisahan metadata tanggal:** `published_date` (dari `publishedDate` Exa, bernilai `null` jika tidak tersedia — tidak pernah dikarang), `crawl_freshness_hours` (dari `maxAgeHours`), dan `retrieved_at` (UTC timestamp pengambilan aktual).
- **Biaya aktual:** Dibaca hanya dari `costDollars.total` pada respons JSON Exa (tetap `null` jika tidak dilaporkan).

---

## 5. Validasi Keamanan & Privasi

| Kontrol Keamanan | Status | Bukti Verifikasi |
|---|---|---|
| Penyimpanan API Key (Windows DPAPI) | **PASS** | Tersimpan di `data/rag_secrets.json` dengan `scheme: "windows_dpapi_v1"`, key `ciphertext_b64`, fingerprint `#1ceccdd002`. |
| `.gitignore` & Zero Plaintext Leak | **PASS** | `.gitignore:47` mengecualikan `data/rag_secrets.json`. Scan seluruh `core/`, `rag/`, `desktop/`, `tests/`, `configs/`, `docs/` menghasilkan `plaintext_leak_hits = 0`. |
| External Search Default OFF | **PASS** | `configs/app_config.json` -> `external_search_enabled: false`. Uji T8 membuktikan `search_external_called = False` dan `contents_external_called = False` (`error_code = "disabled"`). |
| QuerySanitizer Zero Personal Leak | **PASS** | Uji live T9: input `"Cari penelitian terbaru tentang RAG untuk proyek Aris di UDINUS Semarang bersama Cici dan Bengkel Koding"` disanitasi menjadi `"penelitian terbaru tentang RAG untuk proyek di bersama dan"` (`leaked_terms = []`, 4 nilai personal dihapus) sebelum dikirim ke `https://api.exa.ai/search`. |
| SSRF Protection pada `exa_get_contents` | **PASS** | URL `http://`, `localhost`, `127.0.0.1`, `192.168.x.x`, `169.254.x.x`, dan IPv6 privat ditolak sebelum melakukan HTTP request (`tests/test_exa_tools_1.py`). |
| Untrusted Data Framing & Anti-Prompt-Injection | **PASS** | Konteks web dibungkus sebagai data eksternal tidak tepercaya; T10a mencatat `injection_markers_detected = []` dan instruksi larangan fabrikasi sitasi aktif. |

---

## 6. Hasil Real Live Exa API Validation (`https://api.exa.ai`)

Seluruh 10 skenario validasi (plus sub-uji `ToolOrchestrator` dan `KnowledgeRagDialog`) dijalankan langsung terhadap endpoint produksi `https://api.exa.ai` menggunakan API key DPAPI terenkripsi milik Owner (`#1ceccdd002`) — **tanpa mock**:

| Uji | Skenario Live | Hasil | HTTP / Status | Latensi | Request ID Exa | Biaya Exa | Ringkasan Bukti Aktual |
|---|---|---|---|---:|---|---:|---|
| **T0** | `test_connection()` (ringan `fast`, 1 hasil, tanpa contents) | **PASS** | `200` / `Connected` | `717.4 ms` | `3c6b2d3eeec82bef4523a007573bd376` | `$0.007` | Verifikasi konektivitas & validitas key berhasil meski toggle aktif/nonaktif. |
| **T1** | General `exa_search` (`auto`, `num_results=3`, highlights) | **PASS** | `200` / `ok` | `1,529.5 ms` | `8873cf62078d84d8f90b184e9e870d95` | `$0.007` | 3 hasil valid (`docs.pinecone.io`, `docs.opensearch.org`, `elastic.co`), masing-masing dengan highlights non-kosong & `score=null`. |
| **T2** | Category `research paper` (`num_results=3`) | **PASS** | `200` / `ok` | `700.7 ms` | `ee496e02a37c7e97e90b67be54ced878` | `$0.007` | 3 paper DOI akademik (`arxiv.2607.24799`, `itmconf/20268403023`, `ijtel.2025.10069095`) dengan `published_date` terisi (2025–2026). |
| **T3** | Domain filter `include_domains=["arxiv.org"]` | **PASS** | `200` / `ok` | `2,728.4 ms` | `ec95965bfad6ad3e3e178193edc0fcac` | `$0.007` | 3/3 hasil ketat dari `arxiv.org` (`2412.15115`, `2505.09388`, `2407.10671v4`). |
| **T4** | Freshness constraint (`freshness_hours=72`, `fast`) | **PASS** | `200` / `ok` | `1,452.1 ms` | `b68bdf6f53d3afa2e3a6fb770b5bfb3a` | `$0.007` | 3 hasil `github.com/ggml-org/llama.cpp/releases`; `crawl_freshness_hours=72`, `published_date=null`, `retrieved_at` terpisah jelas. |
| **T5** | `exa_get_contents` (`https://arxiv.org/html/2412.15115`) — mode `highlights` & `text` | **PASS** | `200` / `ok` | `419.1 ms` (hl)<br>`405.1 ms` (txt) | `2132937d13e9df2ae0963e6f13ab806f`<br>`8b47caacee6b1cece724fa796a0a6ce1` | `$0.001`<br>`$0.001` | Kedua mode mengembalikan Qwen2.5 Technical Report; mode `text` terpotong rapi di `1,500` karakter sesuai `max_characters=1500`. |
| **T6** | Invalid API key handling (live ke `api.exa.ai`) | **PASS** | `401` / `Invalid API key` | — | — | `$0.000` | Baik `test_connection()` maupun `exa_search()` memetakan HTTP `401` ke `invalid_api_key` / `"Invalid API key"` secara bersih. |
| **T7** | Timeout handling (live socket timeout) | **PASS** | `timeout` | `20.7 ms` | — | `$0.000` | Mengembalikan `error_code="timeout"` dan pesan user-friendly tanpa crash/hang. |
| **T8** | Exa OFF => zero outbound request | **PASS** | `disabled` | `0 ms` | — | `$0.000` | Baik `exa_search` maupun `exa_get_contents` tidak melakukan outbound call apa pun. |
| **T9** | `QuerySanitizer` zero personal leakage (live call) | **PASS** | `200` / `ok` | — | `7bc2ebc2e489e8ebcd608e16af638e32` | `$0.007` | Query keluar bersih dari `Aris`, `UDINUS Semarang`, `Cici`, `Bengkel Koding` (`leaked_terms=[]`); 2 paper valid kembali. |
| **T10a** | **Full Desktop Agentic Invocation** (`FloatingWidget` + `ChatPanel` + `ChatSessionController` + `AgenticRagOrchestrator` + live `exa_search` + live `Qwen3.5-4B` CUDA) | **PASS** | `200` / `multi_step` | `17,906.3 ms` total (`971.5 ms` Exa, `15,888.7 ms` LLM) | 3 DOI real (`electronics15214962`, `jaic.v10i5.14174`, `jaic.v10i5.14131`) | `$0.007` | Badge `Web Exa: AKTIF` tampil; 1 iterasi highlights-first (tanpa panggilan `/contents` mubazir); `ui_ticks=285` (UI mulus); jawaban Bahasa Indonesia grounded dan jujur tanpa mengarang data privat di luar sumber. |
| **T10b** | **Direct `ToolOrchestrator`** -> `ToolPolicy` -> live `exa_get_contents` (`https://arxiv.org/html/2412.15115`) | **PASS** | `200` / `executed` | `512.3 ms` | `9097de3582c9dba0bd2aa2e39fbfcb8b` | `$0.001` | 1 tool round, schema valid, 1 halaman terambil, `turn_budget` tercatat akurat (`contents_calls=1, total_calls=1`). |
| **T10c** | **Desktop `KnowledgeRagDialog`** Tab Exa state verification | **PASS** | UI Verified | — | — | — | Tombol `Test Exa Connection` aktif, status key `[Terenkripsi DPAPI · Exa Key #1ceccdd002]`, hitungan sesi `2 / 10 (search: 1, contents: 1)`, estimasi biaya `$0.0080`. |

---

## 7. Perilaku UI Desktop

1. **`KnowledgeRagDialog` — Tab 2 (`Web Eksternal / Exa`):**
   - Toggle eksplisit **Aktifkan Pencarian Web Eksternal (Exa)** (default OFF) dan **Tanya konfirmasi sebelum setiap pencarian web**.
   - Input API key tersembunyi (`Password` echo mode), tombol **Simpan Key (DPAPI)** & **Hapus Key** dengan tampilan status ter-mask (`[Terenkripsi DPAPI · Exa Key #1ceccdd002]`).
   - Tombol asinkron **Test Exa Connection** berjalan di background thread (tidak memblokir UI PySide6) dan menampilkan status spesifik: `Connected`, `Invalid API key`, `Rate limited`, `Network failure`, atau `Service unavailable`.
   - Status penggunaan sesi menampilkan total request terhadap limit, rincian `search` vs `contents`, dan **Estimasi biaya sesi (dari Exa)** berdasarkan `costDollars.total` aktual.
2. **`ChatPanel`:**
   - Menampilkan badge **`Web Exa: AKTIF`** hanya saat External Search aktif dan API key valid terkonfigurasi; otomatis tersembunyi saat OFF.
   - Responsivitas UI selama turn live (T10a) terverifikasi dengan `285` event-loop ticks dalam `17.9 s` tanpa freeze.

---

## 8. Hasil Full Regression Suite & Desktop Smoke Test

- **Targeted EXA-TOOLS-1 & RAG/UI/Tool tests:**
  - `tests/test_exa_tools_1.py`: **7 passed, 0 failed**
  - `tests/test_exa_tools_1.py` + `test_m64_exa_external_rag.py` + `test_m65_agentic_rag.py` + `test_m6_desktop_rag_ui.py`: **16 passed, 0 failed**
  - `-k "tool"` suite: **10 passed, 0 failed**
- **Full CASSANDRA regression suite (`pytest -q tests`):**
  - **`1285 passed in 611.23s (0:10:11)` — 0 failed, 0 errors.**
- **Live Desktop Default-OFF Launch Smoke Test (`python -m desktop.main --no-tray --skip-preload --auto-close-ms 2500 --db-path <clone>`):**
  - Berhasil meluncurkan `FloatingWidget` (`active_model=qwen35-4b-q4-k-m`, `backend=llama.cpp`, `external_search_enabled=false`), mendaftarkan `exa_search` & `exa_get_contents` di `ToolOrchestrator`, tanpa outbound request ke Exa, dan keluar bersih dengan **exit code `0`**.

---

## 9. Observasi Biaya, Latensi & VRAM

- **Biaya Empiris Exa (`costDollars.total`):**
  - `POST /search` (`auto` atau `fast`, 1–3 hasil dengan highlights): **`$0.007` per permintaan**.
  - `POST /contents` (1 URL, mode `highlights` maupun `text`): **`$0.001` per permintaan**.
  - Total pemakaian seluruh rangkaian validasi live (T0–T10b): **~`$0.06` total** — sangat hemat berkat strategi *highlights-first* dan cap per turn (`<= 2` search, `<= 1` contents).
- **Latensi Empiris Exa:**
  - `POST /contents`: `405 – 512 ms`.
  - `POST /search`: `701 – 2,728 ms` (median ~`1.2 s`).
  - End-to-end Desktop Agentic turn (`exa_search` + `Qwen3.5-4B` lokal): `10.99 – 17.91 s`.
- **Observasi VRAM RTX 3050 6 GB:**
  - Saat aplikasi lain di host Windows memakai `~3.0 – 3.6 GiB` VRAM secara bersamaan, full offload (`n_gpu_layers=99` + `mmproj_offload=true`) menyisakan `242 – 244 MiB` VRAM bebas dan **InferenceEngine VRAM guard (`< 256 MiB`)** secara tepat menunda inferensi agar aplikasi tidak OOM/crash.
  - Saat dijalankan dengan offload parsial (`n_gpu_layers=10`, text-only) di T10a, tersisa `2,515 MiB` VRAM bebas (`peak_vram_mb = 3,502 MiB`) dan inferensi berjalan stabil penuh.

---

## 10. Batasan Tersisa & Langkah Berikutnya

1. **Phase 2 Ditunda Sesuai Ruang Lingkup:** `exa_code_context` (`POST /context`) dan Exa Agent API sengaja belum ditambahkan pada `EXA-TOOLS-1`; siap dibuka pada milestone berikutnya jika dibutuhkan untuk riset coding mendalam.
2. **Evaluasi `deep` / `deep-lite`:** Parameter sudah tersedia di schema dengan guard agar tidak otomatis dipilih pada query biasa, namun evaluasi biaya/latensi empiris mode `deep` belum dilakukan pada validasi ringan ini.
3. **Konfigurasi VRAM Adaptif saat Host GPU Sibuk:** Bila pengguna menjalankan aplikasi berat GPU lain bersamaan dengan CASSANDRA desktop (menyisakan `< 3.5 GiB` VRAM bebas), opsi auto-fallback `n_gpu_layers` atau menonaktifkan `mmproj_offload` sementara dapat dipertimbangkan sebagai peningkatan runtime terpisah.
4. **Status Git:** Semua perubahan berada lokal di branch `RAG` dan **belum di-commit atau di-push** menunggu review dan persetujuan Aris.
