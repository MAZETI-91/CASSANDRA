# CASSANDRA P0 — Live Gemma 4 E4B Full-VRAM Acceptance Report (Test Group F)

**Project:** CASSANDRA  
**Branch:** `feature/qwen35-runtime`  
**Date:** 2026-12-15 (`2026-12-15T08:24:12Z`)  
**Model Under Test:** `gemma4-e4b-q4-k-m-text-fullvram` (**Gemma 4 E4B Q4_K_M — Full VRAM Text**, D3 exact config)  
**Hardware:** Windows 11, 12 GB RAM (11,995.87 MiB usable), NVIDIA RTX 3050 Laptop GPU (6,144 MiB VRAM)  
**Runner Script:** `scripts/run_p0_live_gemma_acceptance.py`  
**Database Isolation:** Executed end-to-end through the real authenticated loopback HTTP/SSE API (`core/local_api_server.py`) against an **isolated temporary SQLite database** (production `data/cassandra.db` was NOT modified).

---

## 1. Runtime & Full-VRAM Residency Verification

| Metric | Session 1 (Write + Immediate Recall) | Session 2 (Cold Restart Verification) |
|---|---:|---:|
| Active Model ID | `gemma4-e4b-q4-k-m-text-fullvram` | `gemma4-e4b-q4-k-m-text-fullvram` |
| Residency Mode | `full_vram` (`full_vram_resident = true`) | `full_vram` (`full_vram_resident = true`) |
| `CUDA0` Model Buffer | **4,731.51 MiB** | **4,731.51 MiB** |
| `CPU_Mapped` Buffer | **0.0 MiB** | **0.0 MiB** |
| `CUDA_Host` Buffer | **0.0 MiB** | **0.0 MiB** |
| Graph Splits | **1** | **1** |
| GPU Layers Offloaded | **43 / 43** | **43 / 43** |
| Boot Time (to ready) | **14.45 s** | **14.08 s** |
| Dedicated VRAM Used / Free | 4,959 / 1,044 MiB (of 6,144 MiB) | 4,959 / 1,044 MiB (of 6,144 MiB) |
| System RAM Available | 3,608.10 MiB | 3,662.85 MiB |
| Orphan `llama-server.exe` Processes | **0** before, **0** between S1→S2 | **0** after S2 shutdown |

---

## 2. Live Gemma 4 E4B Acceptance Transcript & Telemetry (16 Live Turns)

### Session 1 — Automatic Storage, Immediate Recall & Live Q&A Persistence

| Step | User Prompt | Live CASSANDRA / Gemma Response | Write Op | DB Verified | Latency / Speed |
|---|---|---|---|---|---|
| **F1a** | `Nama lengkapku Muhamad Aris Setiawan. Panggil aku Aris.` | `Oke, Aris, mulai sekarang aku panggil kamu Aris ya.` | `PERSISTED` (3) | `true` | 1,742.9 ms · 31.27 tok/s |
| **F1b** | `Aku kuliah di UDINUS jurusan Teknik Informatika. Hobiku main gitar akustik.` | `Wah, keren banget kuliah di Teknik Informatika sambil hobi main gitar akustik. Musik dan teknologi, kombinasi yang menarik. Kamu suka genre musik apa waktu lagi main gitar?` | `PERSISTED` (3) | `true` | 1,765.6 ms · 32.22 tok/s |
| **F2a** | `Pacarku namanya Cinta Dina Puspita, aku biasa manggil dia Cici.` | `Oh, jadi pacar kamu itu Cinta Dina Puspita, dan kamu memanggilnya Cici ya. Aku catat ini, Aris.` | `PERSISTED` (1) | `true` | 1,785.3 ms · 31.81 tok/s |
| **F2b** | `Cici kuliah di UNNES dan mengambil Kesehatan Masyarakat.` | `Oke, aku ingat kalau Cici lagi kuliah di UNNES dengan jurusan Kesehatan Masyarakat. Ada hal lain soal Cici yang mau kamu ceritakan?` | `PERSISTED` (1) | `true` | 1,736.1 ms · 31.74 tok/s |
| **F3a** | `Siapa nama lengkapku?` | `Nama lengkapmu yang tersimpan adalah Muhamad Aris Setiawan.` | `NO_CANDIDATE` | `—` | 150.7 ms (direct SQLite) |
| **F3b** | `Tolong jelaskan nama lengkapku, kampusku, dan jurusanku secara singkat ya.` | `Kamu bernama Muhamad Aris Setiawan, kuliah di UDINUS, dan mengambil jurusan Teknik Informatika.` | `NO_CANDIDATE` | `—` | 1,365.6 ms · 31.99 tok/s |
| **F4a** | `Siapa nama lengkap Cici?` | `Nama lengkap Cici adalah Cinta Dina Puspita.` | `NO_CANDIDATE` | `—` | 1,217.9 ms · 31.48 tok/s |
| **F4b** | `Cici kuliah di mana?` | `Cici kuliah di UNNES.` | `NO_CANDIDATE` | `—` | 512.3 ms · 31.68 tok/s |
| **F4c** | `Apa jurusan Cici?` | `Jurusan Cici adalah Kesehatan Masyarakat.` | `NO_CANDIDATE` | `—` | 1,051.8 ms · 31.39 tok/s |
| **F5a** | `Aku tinggal di mana?` | `Aku belum menyimpan informasi tempat tinggalmu di memori lokal.` | `NO_CANDIDATE` | `—` | 96.5 ms (direct SQLite) |
| **F5b** | `Semarang` *(concise Q&A reply to missing fact)* | `Oke, aku catat kalau kamu tinggal di Semarang ya, Aris.` | `PERSISTED` (1) | `true` | 1,184.5 ms · 31.89 tok/s |
| **F5c** | `Aku tinggal di mana?` | `Berdasarkan memori lokal, kamu tinggal di Semarang.` | `NO_CANDIDATE` | `—` | 114.3 ms (direct SQLite) |

### Session 2 — Cold Restart Verification (Brand-New Process & `llama-server.exe`, Zero Chat History)

| Step | User Prompt | Live CASSANDRA / Gemma Response | Write Op | Latency / Speed |
|---|---|---|---|---|
| **F6a** | `Siapa nama lengkapku?` | `Nama lengkapmu yang tersimpan adalah Muhamad Aris Setiawan.` | `NO_CANDIDATE` | 118.9 ms (direct SQLite) |
| **F6b** | `Siapa nama lengkap Cici?` | `Nama lengkap Cici adalah Cinta Dina Puspita.` | `NO_CANDIDATE` | 1,700.5 ms · 31.66 tok/s |
| **F6c** | `Cici kuliah di mana dan jurusannya apa?` | `Cici kuliah di UNNES dengan program studi Kesehatan Masyarakat.` | `NO_CANDIDATE` | 1,251.1 ms · 31.03 tok/s |
| **F6d** | `Apa hobiku?` | `Hobi kamu itu main gitar akustik.` | `NO_CANDIDATE` | 975.7 ms · 31.74 tok/s |

---

## 3. Acceptance Gate Verdict

| Gate | Description | Result |
|---|---|---|
| **F0** | Actual Gemma 4 E4B Q4_K_M Full-VRAM Text active (`CUDA0=4731.51 MiB`, `CPU_Mapped=0.0 MiB`) | **PASS** |
| **F1** | Explicit owner facts stored & immediately visible in `GET /v1/memory/items` (`profile.full_name`, `education.institution`, `education.major`, `profile.hobbies`) | **PASS** |
| **F2** | Explicit Cici identity & structured facts stored & visible in `GET /v1/people` (`canonical_name=Cinta Dina Puspita`, `education.institution=UNNES`, `education.major=Kesehatan Masyarakat`) | **PASS** |
| **F3** | Owner full-name & education retrieved accurately on both direct and live Gemma LLM paths without false lookup-command writes | **PASS** |
| **F4** | Live Gemma accurately answers Cici full name, university, and major with **zero** cross-subject owner leakage | **PASS** |
| **F5** | Live Q&A follow-up (`Aku tinggal di mana?` → `Semarang`) automatically persisted (`profile.location`) and immediately recalled | **PASS** |
| **F6** | Full cold restart (`S1` shutdown → `S2` boot with zero session history) preserves and accurately recalls all owner & Cici facts via live Gemma | **PASS** |
| **F7** | Privacy-safe diagnostic traces (`GET /v1/diagnostics/memory_traces`, zero raw personal values) and clean shutdown (`0` orphan `llama-server.exe`) | **PASS** |

**Overall Live Group F Acceptance: 8 / 8 PASS (`ALL PASSED: True`)**

---

## 4. Bugs Caught Exclusively by Live Gemma Testing (Fixed Before Sign-Off)

Running real live inference caught two subtle multi-turn interactions that synthetic single-turn mocks missed:
1. **Multi-Sentence Assistant Reply Q&A Scoping:** On Turn F2a, a live model reply contained a declarative remark mentioning `"Nama lengkapnya..."` followed by a separate unrelated question (`"Kamu sering main gitar...?"`). Scoping `_extract_qa_followup()` strictly to asking/missing-info sentences AND skipping Q&A fallback whenever `PersonExtractor.read()` already parses a declarative statement eliminated the hazard completely.
2. **Comma-Separated Imperative Lookup Guard:** On Turn F3b (`"Tolong jelaskan nama lengkapku, kampusku, dan jurusanku secara singkat ya."`), comma-splitting previously separated `"dan jurusanku secara singkat ya"` from `"Tolong jelaskan"`. Moving lookup-command detection to the sentence level in `_split_clauses_with_question_flag()` ensured `F3b` cleanly reports `NO_CANDIDATE` with zero false overwrites.
