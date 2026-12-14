# CASSANDRA M6.4 — Exa External Web RAG Report

**Project:** CASSANDRA  
**Branch:** `RAG`  
**Status:** Implemented & Verified (Direct Exa REST API + Windows DPAPI + SSRF/Media Security)  
**Default Mode:** **OFF** (`external_search_enabled: false` — requires explicit owner opt-in)

---

## 1. Security & Privacy Architecture

M6.4 implements Approved Decisions D3 (Direct Exa REST API) and D5 (Default OFF, explicit owner opt-in, visible active indicator, optional ask-every-time mode) with defense-in-depth across every external boundary:

| Security Control | Implementation | Verification |
|---|---|---|
| **Default OFF & Explicit Opt-In** | `ExaConfig.enabled = False`; zero outbound HTTP requests until owner explicitly enables | Verified in `test_m64_default_off_and_zero_personal_memory_leakage` |
| **API Key Protection (Windows DPAPI)** | `ExaApiKeyVault` (`rag/exa_security.py`) reuses `LocalSensitiveVault` (`CryptProtectData`/`CryptUnprotectData`), stores ciphertext only in `data/rag_secrets.json`, fails closed if DPAPI unavailable, never writes plaintext to `app_config.json` or logs | Verified live on Windows 11 in `test_m64_dpapi_vault_encrypts_at_rest_and_fails_closed` |
| **Zero Personal / Local Doc Leakage** | `ExaSearchProvider.search_with_privacy_guard()` strips all `MemoryManager` active personal memory values, longitudinal private terms, and local document identifiers via `QuerySanitizer` BEFORE any outbound request | Verified zero leakage for `Aris`, `Cinta Dina Puspita`, `Cici`, `UDINUS Semarang`, `Bengkel Koding`, and local doc names |
| **Ask-Every-Time & Session Budget** | Optional `ask_every_time=True` blocks unconfirmed queries; `max_requests_per_session` caps outbound calls | Verified in `test_m64_ask_every_time_and_session_budget` |
| **SSRF, HTTPS-Only & Redirect Re-Validation** | `validate_external_url()` + `SafeExternalMediaFetcher` enforce HTTPS-only, block credentials in URL, block internal suffixes (`.local`, `.internal`, `.lan`), resolve DNS and reject loopback/RFC1918/link-local `169.254.0.0/16`/IPv6 private, and manually re-validate EVERY redirect hop (max 3 hops) | Verified in `test_m64_ssrf_https_redirect_magic_bytes_and_media_analysis` |
| **MIME, Magic Bytes, Size Cap & SHA-256 Cache** | Strict caps (`image 8 MiB`, `pdf 15 MiB`, `video 25 MiB`, `webpage 2 MiB`), `Content-Type` + header magic-byte check (`%PDF-`, PNG/JPG/WEBP/GIF/BMP, MP4 `ftyp`/WebM/AVI), SHA-256 deduplicated cache under `data/rag_external_cache/` | Verified forged HTML-as-PNG rejection + SHA-256 cache hit |
| **Prompt-Injection Defense** | `neutralize_untrusted_text()` strips chat control tokens (`<|im_start|>`, `[INST]`, `<<SYS>>`) and neutralizes instruction-override / exfiltration lines while retaining factual text and full provenance (`title`, `url`, `published_at`, `retrieved_at`, `domain`, `modality`) | Verified in `test_m64_neutralize_untrusted_text_strips_control_tokens` |

## 2. Multimodal Web RAG Capabilities

- **Webpages:** Direct `POST https://api.exa.ai/search` with `contents.text` & `contents.highlights`, citations preserved.
- **External PDF URLs:** SSRF-safe fetch → `pypdf` text extraction + optional `pypdfium2` visual page rendering → `Qwen3.5-4B Vision`.
- **External Image URLs:** SSRF-safe fetch → `Qwen3.5-4B Vision` grounded description + cached path.
- **Safe Video URLs:** SSRF-safe fetch → PyAV adaptive visual frames ONLY (`audio_analyzed=False, visual_only=True` — Voice Gate enforced) → `Qwen3.5-4B Vision`.

## 3. Live API Key Status Transparency

At the time of M6.4 verification, no live `EXA_API_KEY` is configured in `.env` or `data/rag_secrets.json` (`env_exists=False`). All Exa HTTP/DPAPI/SSRF/media/privacy paths were verified via automated tests (`5 passed, 0 failed` in `tests/test_m64_exa_external_rag.py`) using real Windows DPAPI + real Pillow/magic-byte verification + mocked Exa HTTP transport. Once the owner pastes an Exa API key into the Desktop Knowledge/RAG dialog and toggles External Search ON, direct `https://api.exa.ai/search` calls activate immediately with zero code changes.
