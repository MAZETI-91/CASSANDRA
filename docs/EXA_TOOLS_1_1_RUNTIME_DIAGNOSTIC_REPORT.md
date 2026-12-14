# CASSANDRA — EXA-TOOLS-1.1 Actual Runtime Connectivity Investigation & Fix Report

**Milestone:** `EXA-TOOLS-1.1` (Actual Runtime Connectivity Investigation)  
**Branch:** `RAG` (HEAD `b98c527`, perubahan lokal belum di-commit/push)  
**Project Root:** `d:\Experiment Area\Project\CASSANDRA`  
**Python Runtime Desktop:** `D:\Experiment Area\Project\CASSANDRA\.venv\Scripts\python.exe` (`Python 3.13.17`)  
**Model Utama:** `Qwen3.5-4B Q4_K_M` (`llama.cpp` CUDA, 99/99 GPU layers + `mmproj` offload pada RTX 3050 6 GB)  
**Voice Gate & Personal Memory Integrity:** Terjaga 100% (`data/cassandra.db` tidak disentuh, `PRAGMA integrity_check = ok`).

---

## 1. Inspeksi Lingkungan Aktual & Perbandingan Runtime

| Parameter | Nilai Aktual Runtime Desktop | Perbandingan dengan Uji EXA-TOOLS-1 Sebelumnya |
|---|---|---|
| Project Root | `d:\Experiment Area\Project\CASSANDRA` | Sama |
| Git Branch & Commit | `RAG` (`b98c527`) | Sama |
| Python Interpreter | `.venv\Scripts\python.exe` (`3.13.17`) | Sama |
| Entry Point Desktop | `python -m desktop.main` (`desktop/main.py`) | Sama |
| Config Loaded | `configs/app_config.json` (diubah UI pada `2026-12-14 20:38:28 WIB`) | Sebelumnya `external_search_enabled: false`; Owner mengaktifkan via UI menjadi `external_search_enabled: true`, `provider: "exa"`, `ask_every_time: true` |
| Secrets Vault Path | `data/rag_secrets.json` (gitignored di `.gitignore:47`) | **BERUBAH pada `2026-12-14 20:40:02 WIB`!** |
| API Key Fingerprint (saat investigasi awal) | `#3439fb1a86` (`size_bytes = 13,575`, `decrypted_len = 9,738`) | Sebelumnya `#1ceccdd002` (`size_bytes = 603`, `decrypted_len = 36`) |
| DPAPI Decryption | Berhasil (`is_dpapi_available = True`, `dpapi_decrypt_ok = True`), **tetapi** isi hasil dekripsi berupa teks 9.738 karakter dengan newline & karakter non-ASCII `\u2014` (`—`) di indeks 12 | Valid 36-char UUID ASCII |

---

## 2. Reproduksi & Diagnostik Jaringan (Sebelum Perbaikan)

### 2.1 Diagnostik Jaringan Host (Python Runtime Desktop `.venv\Scripts\python.exe`)
Dijalankan langsung menggunakan Python runtime aplikasi desktop tanpa menonaktifkan verifikasi TLS:
- **Proxy Env:** `{}` (tidak ada proxy yang memblokir).
- **DNS Resolution (`api.exa.ai:443`):** **OK** dalam `70.7 ms` -> `['172.66.40.91', '172.66.43.165']`.
- **TLS Handshake & Certificate Verification:** **OK** dalam `185.8 ms` -> `TLSv1.3`, cipher `TLS_AES_256_GCM_SHA384`, penerbit `Google Trust Services (WE1)`, berlaku hingga `Feb 12 10:51:52 2027 GMT`.

### 2.2 Reproduksi Kegagalan pada Vault Aktual Saat Investigasi (`#3439fb1a86`)
Meski DNS dan TLS 1.3 ke `api.exa.ai` 100% sehat, menjalankan `ExaSearchProvider` dengan `data/rag_secrets.json` yang tersimpan pada `20:40:02 WIB` langsung mereproduksi gejala persis seperti yang dialami Owner:
- **`test_connection()`:**
  - Status aktual: `ok=False`, `status_code='network_failure'`, `status_label='Network failure'`
  - Pesan yang tampil di UI: `"Gagal menghubungi https://api.exa.ai. Periksa koneksi internet."`
  - HTTP status: `None` (tidak ada paket yang dikirim ke `api.exa.ai`)
  - Latensi: `12.22 ms`
  - Exception asli yang tersembunyi: `UnicodeEncodeError: 'latin-1' codec can't encode character '\u2014' in position 12: ordinal not in range(256)` di `http.client` saat menyusun header `x-api-key`.
- **`exa_search()`:**
  - Status aktual: `ok=False`, `error_code='network_failure'`, `reason='exa_api_error:network_failure:Kesalahan jaringan Exa API (UnicodeEncodeError).'` (`1,203.34 ms` karena sempat retry pada error lokal!).

---

## 3. Root Cause Analysis (Berdasarkan Kategori Kegagalan)

Investigasi menemukan **4 penyebab nyata** yang saling memperparah:

1. **Root Cause Utama — `invalid_api_key` salah diklasifikasikan sebagai `network_failure` ("Periksa koneksi internet"):**
   - Pada `20:40:02 WIB`, clipboard berisi teks panjang (`9,738` karakter, mengandung baris baru, spasi, tanda kutip, dan karakter em-dash `\u2014` di posisi ke-12) tidak sengaja tertempel ke kolom password API key di `KnowledgeRagDialog` lalu disimpan.
   - `ExaApiKeyVault.save_api_key()` di `rag/exa_security.py` sebelumnya hanya mengecek `len(clean) < 8` tanpa validasi panjang maksimum, spasi/newline, atau ASCII header-safe, sehingga menimpa API key DPAPI yang valid (`#1ceccdd002`) dengan payload rusak (`#3439fb1a86`).
   - Saat `urllib` mencoba mengirim header `x-api-key`, `http.client` melempar `UnicodeEncodeError` secara lokal dalam `12 ms`, lalu `_classify_transport_exception()` di `rag/exa_provider.py` menangkapnya di cabang umum dan melabelinya sebagai `network_failure` dengan pesan generik `"Periksa koneksi internet."` — membuat pengguna mengira CASSANDRA tidak punya akses internet.
2. **Root Cause #2 — `tool_not_called` akibat regex routing `_EXTERNAL_WEB_RE` terlalu sempit & tidak ada capability awareness:**
   - Pertanyaan web harian natural berbahasa Indonesia seperti `"Berita hari ini apa?"`, `"Siapa presiden Indonesia sekarang?"`, `"Cuaca Semarang hari ini gimana?"`, `"Harga emas hari ini berapa?"`, `"Cari info terbaru tentang Qwen3.5"`, dan `"Update terbaru llama.cpp apa?"` sebelumnya menghasilkan `route="none"` sehingga `exa_search` tidak dipanggil sama sekali.
   - Ketika pengguna bertanya `"Kamu sekarang bisa akses internet?"`, `Qwen3.5-4B` tidak menerima informasi status kapabilitas Exa (ON/OFF) sehingga cenderung menjawab dari prior dasar model bahwa ia offline.
3. **Root Cause #3 — `ask_every_time` belum terhubung ke dialog konfirmasi GUI dan ter-bypass di `rag/exa_tools.py`:**
   - Owner mengaktifkan `ask_every_time: true` di UI (`configs/app_config.json`), tetapi `rag/exa_tools.py` sebelumnya mem-hardcode `user_confirmed=True` tanpa callback konfirmasi GUI desktop.
4. **Root Cause #4 — `tool_calling_enabled: false` & absennya diagnostik per-turn terstruktur:**
   - OpenAI tool definitions (`exa_search`, `exa_get_contents`) sudah terdaftar di `ToolOrchestrator`, namun tidak pernah diaktifkan secara dinamis untuk pertanyaan open-world saat Exa aktif, dan belum ada log diagnostik 9-field terstruktur per turn.

---

## 4. Perbaikan Minimal & Terarah yang Diterapkan

Tidak ada rewrite `ExaSearchProvider`, tidak ada klien HTTP baru, tidak ada pelonggaran kontrol privasi/TLS/default-OFF, dan tidak ada perubahan skema SQLite maupun Voice.

| File Dimodifikasi | Perbaikan Spesifik |
|---|---|
| `rag/exa_security.py` | Menambahkan `validate_exa_api_key_format()` (strip spasi, kutip pembungkus, dan BOM/zero-width; menolak panjang `< 8` atau `> 256`, spasi/newline, kontrol/non-ASCII) pada `ExaApiKeyVault.save_api_key()` agar paste keliru tidak pernah menimpa key valid; menambahkan `inspect_key_health()`. |
| `rag/exa_provider.py` | Validasi format API key sebelum membangun header HTTP di `_post_exa()` (langsung `invalid_api_key` tanpa retry); memisahkan klasifikasi `UnicodeEncodeError`/`ValueError` -> `invalid_api_key`, `ssl.SSLCertVerificationError`/`ssl.SSLError`, `socket.gaierror`, dan `TimeoutError`; menghapus pesan generik yang menyesatkan pada `test_connection()`. |
| `rag/exa_tools.py` | Menghapus hardcode `user_confirmed=True` saat `ask_every_time=True`; menambahkan `confirmation_callback(tool_name, sanitized_preview) -> bool` yang hanya menampilkan query/URL yang sudah disanitasi. |
| `rag/agentic_orchestrator.py` | Memperluas `_EXTERNAL_WEB_RE` secara konservatif untuk pertanyaan berita/cuaca/harga/kurs/info/update terbaru/pejabat terkini (tetap 0 false positive untuk sapaan & memori personal); menambahkan `external_capability_note()` yang jujur (ON vs OFF), `confirmation_callback`, guidance spesifik per `error_code`, dan `last_turn_diagnostics`. |
| `core/inference.py` | Menyuntikkan 1-line `external_capability_note()` hanya saat pesan membahas akses internet/web; mengaktifkan pemaparan dinamis `ToolOrchestrator` (`exa_search`, `exa_get_contents`) hanya pada open-world turns saat Exa aktif; menambahkan footer `Sumber web (Exa):` deterministik dari URL terverifikasi bila model tidak menyalin URL penuh; memancarkan log diagnostik terstruktur `EXA_TURN_DIAGNOSTICS` (9 field, bebas data pribadi/API key). |
| `desktop/main.py` | Menambahkan `_ExaConfirmBridge` thread-safe (Qt `QueuedConnection` + `QMessageBox.question`) untuk mode `ask_every_time=True` dan menghubungkannya ke `AgenticRagOrchestrator` & `build_exa_tool_definitions`; meneruskan `rag_orchestrator` ke `KnowledgeRagDialog`. |
| `desktop/ui/knowledge_dialog.py` | Menangkap `ValueError` format key sebagai `QMessageBox.warning` tanpa menghapus key lama; menampilkan peringatan `inspect_key_health()` bila key rusak; menampilkan `Key Health` & `Last Turn Exa Diag` pada Tab `Diagnostik RAG`. |
| `tests/test_exa_tools_1.py` | Menambahkan 2 test suite regresi baru untuk validasi format key / anti-misclassification, routing web Indonesia diperluas, `ask_every_time` deny/approve, dan `external_capability_note()`. |

**Pemulihan Vault Lokal:** Key Exa valid milik Owner dipulihkan ke `data/rag_secrets.json` lewat `ExaApiKeyVault.save_api_key()` (`windows_dpapi_v1`, fingerprint `#1ceccdd002`, ukuran `603 bytes`, `inspect_key_health() == (True, 'ok')`, `plaintext_leak_hits = 0`).

---

## 5. Diagnostik Agentic Per-Turn (Sanitized — 9 Field)

Setiap turn chat kini mencatat event JSON terstruktur bebas PII/API key (`EXA_TURN_DIAGNOSTICS`), contoh aktual dari validasi live desktop:

- **External Search OFF (`AC6`):**
  ```json
  {
    "external_search_enabled": false,
    "permission_granted": false,
    "tool_definitions_registered": ["get_local_datetime", "exa_search", "exa_get_contents"],
    "tool_selected_by_llm": [],
    "tool_policy_result": "blocked_disabled",
    "provider_call_started": false,
    "provider_call_completed": false,
    "provider_error_code": "disabled",
    "evidence_count": 0
  }
  ```
- **Ask-Every-Time Ditolak Pemilik (`AC7a`):**
  ```json
  {
    "external_search_enabled": true,
    "permission_granted": false,
    "tool_definitions_registered": ["get_local_datetime", "exa_search", "exa_get_contents"],
    "tool_selected_by_llm": [],
    "tool_policy_result": "blocked_permission",
    "provider_call_started": false,
    "provider_call_completed": false,
    "provider_error_code": "awaiting_confirmation",
    "evidence_count": 0
  }
  ```
- **External Search ON & Disetujui (`AC2–AC4`):**
  ```json
  {
    "external_search_enabled": true,
    "permission_granted": true,
    "tool_definitions_registered": ["get_local_datetime", "exa_search", "exa_get_contents"],
    "tool_selected_by_llm": [],
    "tool_policy_result": "executed",
    "provider_call_started": true,
    "provider_call_completed": true,
    "provider_error_code": null,
    "evidence_count": 3
  }
  ```

---

## 6. Hasil Validasi Live Desktop Runtime (Acceptance Criteria 1–10)

Dijalankan pada runtime desktop aktual (`.venv\Scripts\python.exe`, `configs/app_config.json`, `data/rag_secrets.json` `#1ceccdd002`, full GPU offload `n_gpu_layers=99` + `mmproj_offload=True`, VRAM terpakai `3,641 MiB` / bebas `2,362 MiB`, `FloatingWidget` + `ChatPanel` + `KnowledgeRagDialog` + `ChatSessionController` + `Qwen3.5-4B` + real `https://api.exa.ai`):

| Kriteria | Uji Aktual Desktop Runtime | Hasil | Bukti Terukur |
|---|---|---|---|
| **AC1** | Klik tombol `Test Exa Connection` pada `KnowledgeRagDialog` | **PASS** | UI menampilkan `[Connected] Connected ke Exa REST API dalam 499 ms (estimasi biaya $0.0070).` · HTTP `200` · `requestId=36c217c06c6eaa992458e53cbce0e04b`. |
| **AC2 & AC3** | Pertanyaan web natural (`"Cari info terbaru tentang rilis llama.cpp dan Qwen3.5 untuk proyek Aris di UDINUS."`) memicu `exa_search` & mengembalikan hasil real | **PASS** | `rag_used_external_web=True`, `citation_count=3`, `wall=3,531.6 ms` (`model=2,465.1 ms`). |
| **AC4** | `Qwen3.5-4B` menghasilkan jawaban grounded beserta URL sumber asli | **PASS** | Jawaban menyertakan 3 URL nyata (`github.com/ggml-org/llama.cpp/releases/tag/v1.0.0`, `aitoolchain.io/tools/llama-cpp/releases/`, `github.com/ggml-org/llama.cpp/commit/3ba1ce0...`). |
| **AC5** | `exa_get_contents` pada URL hasil pencarian (`"Ringkas isi halaman ini secara singkat: https://github.com/ggml-org/llama.cpp/releases/tag/v1.0.0"`) | **PASS** | `wall=3,367.9 ms`, ringkasan akurat rilis `v1.0.0` (13 Nov 2026) + URL sumber terverifikasi. |
| **AC6** | External Search OFF -> 0 request keluar | **PASS** | `outbound_delta=0`, `provider_call_started=False`, `provider_error_code="disabled"`. |
| **AC7** | External Search ON + `ask_every_time`: ditolak -> 0 request; disetujui -> live Exa berjalan | **PASS** | Ditolak: `outbound_delta=0`, `provider_error_code="awaiting_confirmation"`. Disetujui: live search & contents sukses (`$0.0150` total sesi). |
| **AC8** | Responsivitas UI desktop | **PASS** | `56` & `53` Qt event-loop ticks selama turn live tanpa freeze; `python -m desktop.main --no-tray --skip-preload --auto-close-ms 2500` exit code `0`. |
| **AC9** | Zero kebocoran memori personal ke Exa | **PASS** | Preview & query tersanitasi yang dikirim: `"terbaru tentang rilis llama.cpp dan Qwen3.5 untuk proyek di"` (`leaked_personal_terms=[]`). |
| **AC10** | Full regression test suite | **PASS** | `pytest -q tests`: **`1,287 passed in 379.84s (0:06:19)` — 0 failed**. |
| **Bonus** | Pertanyaan `"CASSANDRA, kamu sekarang bisa akses internet?"` saat Exa aktif | **PASS** | Menjawab jujur: `"Aku bisa mencari info terbaru lewat Exa Search saat kamu minta, tapi aksesnya aktif hanya untuk pencarian spesifik, bukan browsing bebas."` |

---

## 7. Catatan Operasional untuk Pemilik

1. **API Key Vault Sudah Pulih:** `data/rag_secrets.json` kini kembali menyimpan Exa API key valid terenkripsi DPAPI (`#1ceccdd002`, `health=True: ok`). Jika suatu saat teks panjang/non-ASCII tidak sengaja tertempel di kolom key, UI kini langsung menolaknya dengan peringatan tanpa merusak key yang sudah tersimpan.
2. **Mode `ask_every_time` Saat Ini Aktif di Config Anda:** Di `configs/app_config.json` yang tersimpan dari sesi UI Anda pukul `20:38:28 WIB`, `external_search_enabled: true` dan `ask_every_time: true` sedang aktif — artinya CASSANDRA akan menampilkan pop-up konfirmasi (`Ya`/`Tidak`) dengan preview query tersanitasi sebelum setiap pencarian web Exa. Jika Anda ingin pencarian web otomatis tanpa pop-up tiap turn, cukup hilangkan centang **"Mode ketat: minta konfirmasi sebelum setiap pencarian web eksternal"** di Tab **Web Eksternal (Exa)**.
3. **Default Keamanan Repo Tetap OFF:** `DEFAULT_CONFIG` (`desktop/main.py`) dan `ExaConfig` (`rag/exa_provider.py`) tetap menetapkan `external_search_enabled = False` secara default. Perubahan lokal di branch `RAG` belum di-commit/push menunggu review Anda.
