"""EXA-TOOLS-1 / M6.4 Direct Exa REST API External Web RAG Provider (Opt-In, Default OFF).

Architectural invariants (Approved Decisions D3, D5 & Milestone EXA-TOOLS-1):
- Direct Exa REST API (`https://api.exa.ai/search`, `https://api.exa.ai/contents`)
  using stdlib HTTP — zero third-party SDK bloat.
- External search is DEFAULT OFF (`enabled=False`) and requires explicit Owner opt-in.
- API key is stored & decrypted strictly via `ExaApiKeyVault` (Windows DPAPI) and NEVER
  logged, written to config/source code, or exposed as an LLM tool argument.
- Provider-boundary `QuerySanitizer` strips ALL personal memory values, private chat,
  and local document identifiers BEFORE any outbound `/search` request — impossible for
  LLM tool arguments to bypass.
- Supports structured normalized `exa_search` (`POST /search`), `exa_get_contents`
  (`POST /contents`), and lightweight `test_connection()`.
- Enforces session request budget, timeouts, retry caps, domain allow/block lists,
  SSRF-safe URL & multimodal media fetching, estimated cost tracking (`costDollars`),
  and prompt-injection neutralization on all retrieved external content.
- Strictly Voice Gate compliant: external video processing extracts visual frames ONLY.
"""

from __future__ import annotations

import json
import logging
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
from urllib.parse import urlparse

from core.vision_client import (
    DEFAULT_GROUNDED_IMAGE_PROMPT,
    DEFAULT_PDF_PAGE_PROMPT,
    DEFAULT_VIDEO_FRAME_PROMPT,
    QwenVisionService,
)
from rag.exa_security import (
    ExaApiKeyVault,
    ExternalSecurityError,
    SafeExternalMediaFetcher,
    neutralize_untrusted_text,
    validate_exa_api_key_format,
    validate_external_url,
)
from rag.multimodal_ingestor import extract_video_frames_adaptive, render_pdf_visual_pages
from rag.query_sanitizer import QuerySanitizer, SanitizedQuery
from rag.search_provider import ExternalSearchNotConfiguredError, SearchProvider, SearchResult

logger = logging.getLogger(__name__)

EXA_BASE_URL = "https://api.exa.ai"
EXA_SEARCH_ENDPOINT = f"{EXA_BASE_URL}/search"
EXA_CONTENTS_ENDPOINT = f"{EXA_BASE_URL}/contents"

ALLOWED_EXA_SEARCH_TYPES: tuple[str, ...] = ("auto", "fast", "deep-lite", "deep")
ALLOWED_EXA_CONTENT_MODES: tuple[str, ...] = ("highlights", "text")
ALLOWED_EXA_CATEGORIES: tuple[str, ...] = (
    "research paper",
    "news",
    "company",
    "personal site",
    "financial report",
    "pdf",
    "people",
    "tweet",
)
_CATEGORY_ALIASES: dict[str, str] = {
    "research-paper": "research paper",
    "research_paper": "research paper",
    "publication": "research paper",
    "paper": "research paper",
    "personal-site": "personal site",
    "personal_site": "personal site",
    "financial-report": "financial report",
    "financial_report": "financial report",
}

MAX_EXA_SEARCH_RESULTS: int = 10
DEFAULT_EXA_SEARCH_RESULTS: int = 5
MAX_EXA_CONTENTS_URLS: int = 5
MAX_EXA_FRESHNESS_HOURS: int = 720
DEFAULT_HIGHLIGHTS_MAX_CHARS: int = 1200
DEFAULT_TEXT_MAX_CHARS: int = 2200
HARD_MAX_CONTENT_CHARS: int = 4000


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_category(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    clean = str(raw).strip().lower()
    if not clean:
        return None
    mapped = _CATEGORY_ALIASES.get(clean, clean)
    if mapped not in ALLOWED_EXA_CATEGORIES:
        raise ValueError(
            f"Kategori Exa tidak didukung: {raw!r}. Pilihan: {', '.join(ALLOWED_EXA_CATEGORIES)}."
        )
    return mapped


def _extract_cost_usd(data: dict[str, Any]) -> Optional[float]:
    """Extract Exa reported costDollars.total safely without fabricating estimates."""
    cost_obj = data.get("costDollars")
    if isinstance(cost_obj, dict):
        tot = cost_obj.get("total")
        if isinstance(tot, (int, float)) and not isinstance(tot, bool):
            return round(float(tot), 6)
    elif isinstance(cost_obj, (int, float)) and not isinstance(cost_obj, bool):
        return round(float(cost_obj), 6)
    return None


def _normalize_domain_list(domains: Optional[Sequence[str]], *, max_items: int = 10) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in domains or ():
        d = str(raw or "").strip().lower()
        if not d:
            continue
        if "://" in d:
            d = (urlparse(d).hostname or "").strip().lower()
        d = d.strip("./ ")
        if d and "." in d and d not in seen:
            seen.add(d)
            out.append(d)
            if len(out) >= max_items:
                break
    return out


class ExaApiHttpError(RuntimeError):
    """Structured HTTP / transport error returned by Exa REST calls (never contains API key)."""

    def __init__(
        self,
        *,
        error_code: str,
        message: str,
        http_status: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.http_status = http_status


@dataclass
class ExaConfig:
    """Owner-controlled runtime settings for optional Exa external web search."""

    enabled: bool = False  # HARD DEFAULT OFF
    ask_every_time: bool = False
    max_results: int = DEFAULT_EXA_SEARCH_RESULTS
    max_requests_per_session: int = 12
    timeout_s: float = 15.0
    max_retries: int = 2
    include_domains: tuple[str, ...] = ()
    exclude_domains: tuple[str, ...] = ()
    search_type: str = "auto"  # auto | fast | deep-lite | deep
    max_text_chars_per_result: int = 1600

    @classmethod
    def from_app_config(cls, app_config: Optional[dict[str, Any]] = None) -> "ExaConfig":
        hr = (app_config or {}).get("hybrid_rag", {})
        if not isinstance(hr, dict):
            hr = {}
        st = str(hr.get("search_type", "auto")).strip().lower()
        if st not in ALLOWED_EXA_SEARCH_TYPES:
            st = "auto"
        return cls(
            enabled=bool(hr.get("external_search_enabled", False)),
            ask_every_time=bool(hr.get("ask_every_time", False)),
            max_results=max(1, min(MAX_EXA_SEARCH_RESULTS, int(hr.get("max_results", DEFAULT_EXA_SEARCH_RESULTS)))),
            max_requests_per_session=max(1, int(hr.get("max_requests_per_session", 12))),
            timeout_s=max(3.0, float(hr.get("timeout_s", 15.0))),
            max_retries=max(0, min(2, int(hr.get("max_retries", 2)))),
            include_domains=tuple(str(d).strip() for d in (hr.get("include_domains") or ()) if str(d).strip()),
            exclude_domains=tuple(str(d).strip() for d in (hr.get("exclude_domains") or ()) if str(d).strip()),
            search_type=st,
        )


@dataclass(frozen=True)
class ExaConnectionTestResult:
    """Structured verdict for lightweight `Test Exa Connection` check."""

    ok: bool
    status_code: str  # connected | invalid_api_key | rate_limited | network_failure | service_unavailable | missing_api_key | timeout
    status_label: str  # Human-readable label matching UI requirements
    message: str
    latency_ms: float
    http_status: Optional[int] = None
    request_id: Optional[str] = None
    cost_usd: Optional[float] = None


@dataclass(frozen=True)
class ExaEvidenceItem:
    """One verified external evidence record with full citation provenance & injection audit."""

    title: str
    url: str
    domain: str
    modality: str  # "webpage" | "pdf" | "image" | "video"
    content: str
    retrieved_at: str
    published_at: Optional[str] = None
    author: Optional[str] = None
    highlights: tuple[str, ...] = ()
    exa_result_id: Optional[str] = None
    score: Optional[float] = None
    crawl_freshness_hours: Optional[int] = None
    frame_path: Optional[str] = None
    timestamp_label: Optional[str] = None
    injection_markers: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExaSearchOutcome:
    """Structured outcome of an Exa search request with full privacy, cost & budget audit."""

    ok: bool
    external_called: bool
    sanitized_query: Optional[SanitizedQuery] = None
    items: tuple[ExaEvidenceItem, ...] = ()
    reason: str = ""
    error_code: Optional[str] = None
    budget_used: int = 0
    budget_limit: int = 12
    request_id: Optional[str] = None
    cost_usd: Optional[float] = None
    latency_ms: float = 0.0
    normalized_payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExaContentsOutcome:
    """Structured outcome of an Exa `/contents` request with normalized pages & cost audit."""

    ok: bool
    external_called: bool
    items: tuple[ExaEvidenceItem, ...] = ()
    reason: str = ""
    error_code: Optional[str] = None
    budget_used: int = 0
    budget_limit: int = 12
    request_id: Optional[str] = None
    cost_usd: Optional[float] = None
    latency_ms: float = 0.0
    normalized_payload: dict[str, Any] = field(default_factory=dict)


def _default_exa_http_post(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw.strip() else {}
            return int(getattr(resp, "status", 200)), parsed if isinstance(parsed, dict) else {}
    except urllib.error.HTTPError as exc:
        raw = ""
        try:
            raw = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        try:
            parsed = json.loads(raw) if raw.strip() else {"error": str(exc)}
        except ValueError:
            parsed = {"error": raw[:200] or str(exc)}
        return int(exc.code), parsed if isinstance(parsed, dict) else {"error": str(exc)}


def _classify_http_status(status: int) -> str:
    if status in (401, 403):
        return "invalid_api_key"
    if status == 429:
        return "rate_limited"
    if status in (500, 502, 503, 504):
        return "service_unavailable"
    if status == 400:
        return "bad_request"
    return f"http_{status}"


def _classify_transport_exception(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, (UnicodeEncodeError, ValueError)):
        return (
            "invalid_api_key",
            "Format Exa API key/header tidak valid (mengandung karakter non-ASCII atau baris baru). "
            "Simpan ulang Exa API key yang benar.",
        )
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "timeout", "Permintaan ke Exa API melebihi batas waktu (timeout)."
    if isinstance(exc, ssl.SSLCertVerificationError):
        return "network_failure", f"Verifikasi sertifikat TLS ke api.exa.ai gagal ({type(exc).__name__})."
    if isinstance(exc, ssl.SSLError):
        return "network_failure", f"Handshake TLS ke api.exa.ai gagal ({type(exc).__name__})."
    if isinstance(exc, socket.gaierror):
        return "network_failure", f"Resolusi DNS api.exa.ai gagal ({exc})."
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return "timeout", "Koneksi ke Exa API mengalami timeout."
        if isinstance(reason, ssl.SSLCertVerificationError):
            return "network_failure", f"Verifikasi sertifikat TLS ke api.exa.ai gagal ({reason})."
        if isinstance(reason, ssl.SSLError):
            return "network_failure", f"Handshake TLS ke api.exa.ai gagal ({reason})."
        if isinstance(reason, socket.gaierror):
            return "network_failure", f"Resolusi DNS api.exa.ai gagal ({reason})."
        return "network_failure", f"Koneksi jaringan ke Exa API gagal ({reason or exc})."
    return "network_failure", f"Kesalahan jaringan Exa API ({type(exc).__name__})."


class ExaSearchProvider(SearchProvider):
    """Direct Exa REST API SearchProvider supporting `/search`, `/contents`, DPAPI vault & QuerySanitizer."""

    def __init__(
        self,
        *,
        config: Optional[ExaConfig] = None,
        key_vault: Optional[ExaApiKeyVault] = None,
        sanitizer: Optional[QuerySanitizer] = None,
        media_fetcher: Optional[SafeExternalMediaFetcher] = None,
        vision_service: Optional[QwenVisionService] = None,
        http_post: Optional[
            Callable[[str, dict[str, str], dict[str, Any], float], tuple[int, dict[str, Any]]]
        ] = None,
        dns_resolver: Optional[Callable[[str, int], list[Any]]] = None,
    ) -> None:
        self._config = config or ExaConfig()
        self._vault = key_vault or ExaApiKeyVault()
        self._sanitizer = sanitizer or QuerySanitizer()
        self._dns_resolver = dns_resolver
        self._media_fetcher = media_fetcher or SafeExternalMediaFetcher(
            allowed_domains=self._config.include_domains or None,
            blocked_domains=self._config.exclude_domains or None,
            timeout_s=self._config.timeout_s,
            max_retries=self._config.max_retries,
            dns_resolver=dns_resolver,
        )
        self._vision = vision_service
        self._http_post = http_post or _default_exa_http_post
        self._lock = threading.Lock()
        self._session_requests_used = 0
        self._session_search_calls = 0
        self._session_contents_calls = 0
        self._session_estimated_cost_usd = 0.0
        self._has_cost_data = False

    @property
    def provider_name(self) -> str:
        return "exa"

    @property
    def config(self) -> ExaConfig:
        return self._config

    @property
    def key_vault(self) -> ExaApiKeyVault:
        return self._vault

    @property
    def is_enabled(self) -> bool:
        return bool(self._config.enabled)

    @property
    def is_configured(self) -> bool:
        """True ONLY when owner explicitly opted in AND a DPAPI-encrypted Exa API key exists."""
        return bool(self._config.enabled) and self._vault.has_api_key()

    @property
    def session_requests_used(self) -> int:
        with self._lock:
            return self._session_requests_used

    @property
    def session_estimated_cost_usd(self) -> Optional[float]:
        with self._lock:
            return round(self._session_estimated_cost_usd, 6) if self._has_cost_data else None

    def set_enabled(self, enabled: bool) -> None:
        self._config.enabled = bool(enabled)

    def set_ask_every_time(self, ask: bool) -> None:
        self._config.ask_every_time = bool(ask)

    def reset_session_budget(self) -> None:
        with self._lock:
            self._session_requests_used = 0
            self._session_search_calls = 0
            self._session_contents_calls = 0
            self._session_estimated_cost_usd = 0.0
            self._has_cost_data = False

    def status_summary(self) -> dict[str, Any]:
        with self._lock:
            used = self._session_requests_used
            s_calls = self._session_search_calls
            c_calls = self._session_contents_calls
            cost = round(self._session_estimated_cost_usd, 6) if self._has_cost_data else None
        return {
            "provider": self.provider_name,
            "enabled": self._config.enabled,
            "ask_every_time": self._config.ask_every_time,
            "has_api_key": self._vault.has_api_key(),
            "key_status": self._vault.masked_status(),
            "is_active": self.is_configured,
            "session_requests_used": used,
            "session_search_calls": s_calls,
            "session_contents_calls": c_calls,
            "session_requests_limit": self._config.max_requests_per_session,
            "session_estimated_cost_usd": cost,
            "include_domains": list(self._config.include_domains),
            "exclude_domains": list(self._config.exclude_domains),
        }

    def _consume_budget(self, *, kind: str) -> bool:
        with self._lock:
            if self._session_requests_used >= self._config.max_requests_per_session:
                return False
            self._session_requests_used += 1
            if kind == "search":
                self._session_search_calls += 1
            elif kind == "contents":
                self._session_contents_calls += 1
            return True

    def _record_cost(self, cost_usd: Optional[float]) -> None:
        if cost_usd is None:
            return
        with self._lock:
            self._session_estimated_cost_usd += float(cost_usd)
            self._has_cost_data = True

    def _post_exa(
        self,
        endpoint: str,
        payload: dict[str, Any],
        *,
        timeout_s: Optional[float] = None,
        max_retries: Optional[int] = None,
    ) -> dict[str, Any]:
        api_key = self._vault.load_api_key()
        if not api_key:
            raise ExaApiHttpError(
                error_code="missing_api_key",
                message="Exa API key tidak tersedia di vault DPAPI lokal.",
            )
        key_ok, clean_key, key_reason = validate_exa_api_key_format(api_key)
        if not key_ok:
            raise ExaApiHttpError(
                error_code="invalid_api_key",
                message=f"Format Exa API key tersimpan tidak valid: {key_reason}",
            )
        headers = {
            "x-api-key": clean_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "CASSANDRA-LocalRAG/1.1",
        }
        eff_timeout = max(1.0, float(timeout_s if timeout_s is not None else self._config.timeout_s))
        eff_retries = max(0, min(2, int(self._config.max_retries if max_retries is None else max_retries)))

        last_err: Optional[ExaApiHttpError] = None
        for attempt in range(eff_retries + 1):
            try:
                status, data = self._http_post(endpoint, headers, payload, eff_timeout)
                if status == 200:
                    return data
                err_code = _classify_http_status(status)
                detail = str(data.get("error") or data.get("message") or f"HTTP {status}")[:180]
                last_err = ExaApiHttpError(
                    error_code=err_code,
                    message=f"Exa HTTP {status}: {detail}",
                    http_status=status,
                )
                # Never retry auth or bad-request failures
                if status in (400, 401, 403):
                    break
            except Exception as exc:
                err_code, msg = _classify_transport_exception(exc)
                last_err = ExaApiHttpError(error_code=err_code, message=msg)
                if err_code == "invalid_api_key" or (err_code == "timeout" and eff_retries == 0):
                    break
            if attempt < eff_retries:
                time.sleep(0.4 * (attempt + 1))

        assert last_err is not None
        raise last_err

    def test_connection(self, *, timeout_s: float = 8.0) -> ExaConnectionTestResult:
        """Verify Exa API connectivity and DPAPI-stored API key with minimal low-cost request.

        Does NOT require External Search toggle to be ON so the owner can test credentials first.
        Does NOT request page text/highlights or deep search, and never logs the API key.
        """
        if not self._vault.has_api_key():
            return ExaConnectionTestResult(
                ok=False,
                status_code="missing_api_key",
                status_label="API key belum diatur",
                message="Simpan Exa API key melalui Windows DPAPI terlebih dahulu.",
                latency_ms=0.0,
            )

        # Minimal 1-result fast search with no content extraction to verify auth & connectivity cheaply
        ping_payload: dict[str, Any] = {
            "query": "exa api",
            "type": "fast",
            "numResults": 1,
        }
        t0 = time.perf_counter()
        try:
            data = self._post_exa(
                EXA_SEARCH_ENDPOINT,
                ping_payload,
                timeout_s=timeout_s,
                max_retries=0,
            )
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            req_id = str(data.get("requestId") or "").strip() or None
            cost = _extract_cost_usd(data)
            self._record_cost(cost)
            cost_note = f" (estimasi biaya ${cost:.4f})" if cost is not None else ""
            return ExaConnectionTestResult(
                ok=True,
                status_code="connected",
                status_label="Connected",
                message=f"Connected ke Exa REST API dalam {elapsed:.0f} ms{cost_note}.",
                latency_ms=elapsed,
                http_status=200,
                request_id=req_id,
                cost_usd=cost,
            )
        except ExaApiHttpError as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            raw_detail = str(exc.args[0]) if exc.args else ""
            if exc.error_code == "invalid_api_key":
                lbl = "Invalid API key"
                msg = (
                    "API key Exa ditolak (HTTP 401/403). Periksa ulang key Anda."
                    if exc.http_status in (401, 403)
                    else (raw_detail or "Format API key Exa tersimpan tidak valid. Simpan ulang key Anda.")
                )
            elif exc.error_code == "rate_limited":
                lbl, msg = "Rate limited", "Exa API membatasi laju permintaan (HTTP 429). Coba lagi sebentar."
            elif exc.error_code == "service_unavailable":
                lbl, msg = "Service unavailable", "Layanan Exa sedang tidak tersedia (HTTP 5xx)."
            elif exc.error_code == "timeout":
                lbl, msg = "Network failure", raw_detail or "Koneksi ke Exa API timeout. Periksa jaringan internet Anda."
            elif exc.error_code == "network_failure":
                lbl, msg = "Network failure", raw_detail or "Gagal menghubungi https://api.exa.ai."
            elif exc.error_code == "missing_api_key":
                lbl, msg = "API key belum diatur", "Exa API key tidak ditemukan di vault DPAPI."
            else:
                lbl, msg = "Service unavailable", raw_detail or f"Kesalahan Exa ({exc.error_code})."
            return ExaConnectionTestResult(
                ok=False,
                status_code=exc.error_code,
                status_label=lbl,
                message=msg,
                latency_ms=elapsed,
                http_status=exc.http_status,
            )

    def exa_search(
        self,
        raw_query: str,
        *,
        search_type: Optional[str] = None,
        num_results: Optional[int] = None,
        category: Optional[str] = None,
        include_domains: Optional[Sequence[str]] = None,
        exclude_domains: Optional[Sequence[str]] = None,
        freshness_hours: Optional[int] = None,
        include_highlights: bool = True,
        personal_memory_values: Sequence[str] = (),
        local_doc_terms: Sequence[str] = (),
        user_confirmed: bool = True,
        timeout_s: Optional[float] = None,
    ) -> ExaSearchOutcome:
        """Structured `POST /search` tool execution with provider-boundary QuerySanitizer & budget."""
        if not self._config.enabled:
            return ExaSearchOutcome(
                ok=False,
                external_called=False,
                reason="external_search_disabled_by_default",
                error_code="disabled",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                normalized_payload={
                    "status": "blocked",
                    "error": "disabled",
                    "message": "External Search dalam keadaan OFF (default). Aktifkan terlebih dahulu di dialog RAG.",
                    "results": [],
                },
            )
        if not self._vault.has_api_key():
            return ExaSearchOutcome(
                ok=False,
                external_called=False,
                reason="exa_api_key_missing",
                error_code="missing_api_key",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                normalized_payload={
                    "status": "blocked",
                    "error": "missing_api_key",
                    "message": "Exa API key belum dikonfigurasi di Windows DPAPI vault.",
                    "results": [],
                },
            )
        if self._config.ask_every_time and not user_confirmed:
            return ExaSearchOutcome(
                ok=False,
                external_called=False,
                reason="awaiting_explicit_user_confirmation",
                error_code="awaiting_confirmation",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                normalized_payload={
                    "status": "blocked",
                    "error": "awaiting_confirmation",
                    "message": "Mode ask-every-time aktif; membutuhkan konfirmasi pemilik sebelum pencarian eksternal.",
                    "results": [],
                },
            )

        # Validate & clamp tool arguments strictly at provider boundary
        eff_type = str(search_type or self._config.search_type or "auto").strip().lower()
        if eff_type not in ALLOWED_EXA_SEARCH_TYPES:
            return ExaSearchOutcome(
                ok=False,
                external_called=False,
                reason=f"invalid_search_type:{eff_type}",
                error_code="invalid_argument",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                normalized_payload={
                    "status": "error",
                    "error": "invalid_argument",
                    "message": f"search_type tidak didukung ({eff_type!r}). Pilihan: {', '.join(ALLOWED_EXA_SEARCH_TYPES)}.",
                    "results": [],
                },
            )

        try:
            eff_category = _normalize_category(category)
        except ValueError as exc:
            return ExaSearchOutcome(
                ok=False,
                external_called=False,
                reason=str(exc),
                error_code="invalid_argument",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                normalized_payload={
                    "status": "error",
                    "error": "invalid_argument",
                    "message": str(exc),
                    "results": [],
                },
            )

        # CRITICAL: Provider-boundary QuerySanitizer — NEVER bypassable via LLM tool arguments!
        private_terms = list(personal_memory_values) + [
            t for t in local_doc_terms if t and len(t.strip()) >= 4
        ]
        sanitized = self._sanitizer.sanitize(
            raw_query,
            personal_memory_values=private_terms,
        )
        if not sanitized.safe_for_external:
            return ExaSearchOutcome(
                ok=False,
                external_called=False,
                sanitized_query=sanitized,
                reason=f"blocked_by_query_sanitizer:{sanitized.blocked_reason}",
                error_code="privacy_blocked",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                normalized_payload={
                    "status": "blocked",
                    "error": "privacy_blocked",
                    "message": f"Query ditolak oleh QuerySanitizer ({sanitized.blocked_reason}).",
                    "results": [],
                },
            )

        if not self._consume_budget(kind="search"):
            return ExaSearchOutcome(
                ok=False,
                external_called=False,
                sanitized_query=sanitized,
                reason="session_request_budget_exceeded",
                error_code="budget_exceeded",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                normalized_payload={
                    "status": "blocked",
                    "error": "budget_exceeded",
                    "message": "Batas kuota pencarian Exa untuk sesi ini telah tercapai.",
                    "results": [],
                },
            )

        k = max(1, min(MAX_EXA_SEARCH_RESULTS, int(num_results if num_results is not None else self._config.max_results)))
        payload: dict[str, Any] = {
            "query": sanitized.sanitized_query,
            "type": eff_type,
            "numResults": k,
        }
        if eff_category:
            payload["category"] = eff_category

        merged_inc = _normalize_domain_list(
            list(include_domains or ()) + list(self._config.include_domains)
        )
        merged_exc = _normalize_domain_list(
            list(exclude_domains or ()) + list(self._config.exclude_domains)
        )
        if merged_inc:
            payload["includeDomains"] = merged_inc
        if merged_exc:
            payload["excludeDomains"] = merged_exc

        # Build contents sub-object: highlights-first (never full text by default!)
        contents_cfg: dict[str, Any] = {}
        if include_highlights:
            contents_cfg["highlights"] = True
        eff_freshness: Optional[int] = None
        if freshness_hours is not None:
            eff_freshness = max(-1, min(MAX_EXA_FRESHNESS_HOURS, int(freshness_hours)))
            contents_cfg["maxAgeHours"] = eff_freshness
        if contents_cfg:
            payload["contents"] = contents_cfg

        t0 = time.perf_counter()
        try:
            data = self._post_exa(EXA_SEARCH_ENDPOINT, payload, timeout_s=timeout_s)
        except ExaApiHttpError as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.warning("Exa /search failed (%s, %.0f ms).", exc.error_code, elapsed)
            return ExaSearchOutcome(
                ok=False,
                external_called=True,
                sanitized_query=sanitized,
                reason=f"exa_api_error:{exc.error_code}:{exc}",
                error_code=exc.error_code,
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                latency_ms=elapsed,
                normalized_payload={
                    "status": "error",
                    "error": exc.error_code,
                    "message": str(exc),
                    "query": sanitized.sanitized_query,
                    "results": [],
                },
            )

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        retrieved_at = _utc_now_iso()
        request_id = str(data.get("requestId") or "").strip() or None
        cost_usd = _extract_cost_usd(data)
        self._record_cost(cost_usd)

        raw_results = data.get("results") if isinstance(data.get("results"), list) else []
        items: list[ExaEvidenceItem] = []
        norm_results: list[dict[str, Any]] = []

        for entry in raw_results[:k]:
            if not isinstance(entry, dict):
                continue
            url = str(entry.get("url") or "").strip()
            if not url.lower().startswith("https://"):
                continue
            domain = (urlparse(url).hostname or "").lower()
            raw_title = str(entry.get("title") or domain or "Sumber Web").strip()
            neutral_title = neutralize_untrusted_text(raw_title, max_chars=200)
            pub_raw = entry.get("publishedDate") or entry.get("published_at")
            pub_date = str(pub_raw).strip() if pub_raw else None
            author_raw = entry.get("author")
            author = str(author_raw).strip() if author_raw else None
            exa_id = str(entry.get("id") or "").strip() or None
            raw_score = entry.get("score")
            score = round(float(raw_score), 6) if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool) else None

            raw_hls = entry.get("highlights")
            clean_hls: list[str] = []
            markers: list[str] = list(neutral_title.injection_markers)
            if isinstance(raw_hls, list):
                for hl in raw_hls[:4]:
                    hl_s = str(hl or "").strip()
                    if hl_s:
                        nh = neutralize_untrusted_text(hl_s, max_chars=700)
                        clean_hls.append(nh.text)
                        for mk in nh.injection_markers:
                            if mk not in markers:
                                markers.append(mk)

            # Fallback snippet only if Exa returned text/snippet without highlights
            fallback_txt = str(entry.get("text") or entry.get("snippet") or "").strip()
            if fallback_txt and not clean_hls:
                nt = neutralize_untrusted_text(fallback_txt, max_chars=self._config.max_text_chars_per_result)
                combined_content = nt.text
                for mk in nt.injection_markers:
                    if mk not in markers:
                        markers.append(mk)
            else:
                combined_content = "\n".join(clean_hls).strip() or neutral_title.text

            source_type = "pdf" if url.lower().split("?", 1)[0].endswith(".pdf") else "web"
            modality = "pdf" if source_type == "pdf" else "webpage"

            norm_results.append(
                {
                    "id": exa_id,
                    "title": neutral_title.text,
                    "url": url,
                    "domain": domain,
                    "published_date": pub_date,
                    "author": author,
                    "highlights": clean_hls,
                    "score": score,
                    "source_type": source_type,
                    "retrieved_at": retrieved_at,
                    "crawl_freshness_hours": eff_freshness,
                }
            )
            items.append(
                ExaEvidenceItem(
                    title=neutral_title.text,
                    url=url,
                    domain=domain,
                    modality=modality,
                    content=combined_content,
                    retrieved_at=retrieved_at,
                    published_at=pub_date,
                    author=author,
                    highlights=tuple(clean_hls),
                    exa_result_id=exa_id,
                    score=score,
                    crawl_freshness_hours=eff_freshness,
                    injection_markers=tuple(markers),
                    metadata={
                        "source_provider": "exa",
                        "exa_id": exa_id,
                        "request_id": request_id,
                        "search_type": eff_type,
                        "category": eff_category,
                    },
                )
            )

        normalized_payload: dict[str, Any] = {
            "status": "success",
            "query": sanitized.sanitized_query,
            "results": norm_results,
            "request_id": request_id,
            "cost": cost_usd,
        }
        logger.info(
            "Exa /search ok | type=%s results=%d latency=%.0f ms cost=%s req_id=%s",
            eff_type,
            len(norm_results),
            elapsed,
            cost_usd,
            request_id,
        )
        return ExaSearchOutcome(
            ok=True,
            external_called=True,
            sanitized_query=sanitized,
            items=tuple(items),
            reason="ok" if items else "no_results",
            budget_used=self.session_requests_used,
            budget_limit=self._config.max_requests_per_session,
            request_id=request_id,
            cost_usd=cost_usd,
            latency_ms=elapsed,
            normalized_payload=normalized_payload,
        )

    def exa_get_contents(
        self,
        urls: Sequence[str],
        *,
        content_mode: str = "highlights",
        max_age_hours: Optional[int] = None,
        max_characters: Optional[int] = None,
        highlights_query: Optional[str] = None,
        personal_memory_values: Sequence[str] = (),
        user_confirmed: bool = True,
        timeout_s: Optional[float] = None,
    ) -> ExaContentsOutcome:
        """Structured `POST /contents` tool execution for up to 5 validated HTTPS URLs."""
        if not self._config.enabled:
            return ExaContentsOutcome(
                ok=False,
                external_called=False,
                reason="external_search_disabled_by_default",
                error_code="disabled",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                normalized_payload={
                    "status": "blocked",
                    "error": "disabled",
                    "message": "External Search dalam keadaan OFF (default).",
                    "pages": [],
                },
            )
        if not self._vault.has_api_key():
            return ExaContentsOutcome(
                ok=False,
                external_called=False,
                reason="exa_api_key_missing",
                error_code="missing_api_key",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                normalized_payload={
                    "status": "blocked",
                    "error": "missing_api_key",
                    "message": "Exa API key belum dikonfigurasi di Windows DPAPI vault.",
                    "pages": [],
                },
            )
        if self._config.ask_every_time and not user_confirmed:
            return ExaContentsOutcome(
                ok=False,
                external_called=False,
                reason="awaiting_explicit_user_confirmation",
                error_code="awaiting_confirmation",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                normalized_payload={
                    "status": "blocked",
                    "error": "awaiting_confirmation",
                    "message": "Mode ask-every-time aktif; membutuhkan konfirmasi pemilik.",
                    "pages": [],
                },
            )

        mode = str(content_mode or "highlights").strip().lower()
        if mode not in ALLOWED_EXA_CONTENT_MODES:
            return ExaContentsOutcome(
                ok=False,
                external_called=False,
                reason=f"invalid_content_mode:{mode}",
                error_code="invalid_argument",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                normalized_payload={
                    "status": "error",
                    "error": "invalid_argument",
                    "message": "content_mode harus 'highlights' atau 'text'.",
                    "pages": [],
                },
            )

        # Validate every target URL strictly (HTTPS-only + SSRF/domain policy + cap <= 5)
        raw_urls = [str(u or "").strip() for u in (urls or ()) if str(u or "").strip()]
        if not raw_urls:
            return ExaContentsOutcome(
                ok=False,
                external_called=False,
                reason="empty_urls",
                error_code="invalid_argument",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                normalized_payload={"status": "error", "error": "invalid_argument", "message": "urls tidak boleh kosong.", "pages": []},
            )
        if len(raw_urls) > MAX_EXA_CONTENTS_URLS:
            return ExaContentsOutcome(
                ok=False,
                external_called=False,
                reason=f"too_many_urls:{len(raw_urls)}",
                error_code="invalid_argument",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                normalized_payload={
                    "status": "error",
                    "error": "invalid_argument",
                    "message": f"Maksimum {MAX_EXA_CONTENTS_URLS} URL per permintaan exa_get_contents.",
                    "pages": [],
                },
            )

        safe_urls: list[str] = []
        for u in raw_urls:
            try:
                norm_u, _host = validate_external_url(
                    u,
                    allowed_domains=self._config.include_domains or None,
                    blocked_domains=self._config.exclude_domains or None,
                    dns_resolver=self._dns_resolver,
                )
                if norm_u not in safe_urls:
                    safe_urls.append(norm_u)
            except ExternalSecurityError as exc:
                return ExaContentsOutcome(
                    ok=False,
                    external_called=False,
                    reason=f"unsafe_url:{exc}",
                    error_code="unsafe_url",
                    budget_used=self.session_requests_used,
                    budget_limit=self._config.max_requests_per_session,
                    normalized_payload={
                        "status": "blocked",
                        "error": "unsafe_url",
                        "message": str(exc),
                        "pages": [],
                    },
                )

        if not self._consume_budget(kind="contents"):
            return ExaContentsOutcome(
                ok=False,
                external_called=False,
                reason="session_request_budget_exceeded",
                error_code="budget_exceeded",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                normalized_payload={
                    "status": "blocked",
                    "error": "budget_exceeded",
                    "message": "Batas kuota permintaan Exa untuk sesi ini telah tercapai.",
                    "pages": [],
                },
            )

        default_chars = DEFAULT_HIGHLIGHTS_MAX_CHARS if mode == "highlights" else DEFAULT_TEXT_MAX_CHARS
        eff_max_chars = max(200, min(HARD_MAX_CONTENT_CHARS, int(max_characters if max_characters is not None else default_chars)))

        # Top-level parameters for POST /contents per Exa REST API spec
        payload: dict[str, Any] = {"urls": safe_urls}
        if mode == "highlights":
            hl_obj: dict[str, Any] = {"maxCharacters": eff_max_chars}
            if highlights_query and highlights_query.strip():
                san_hl = self._sanitizer.sanitize(
                    highlights_query,
                    personal_memory_values=personal_memory_values,
                )
                if san_hl.safe_for_external and san_hl.sanitized_query:
                    hl_obj["query"] = san_hl.sanitized_query
            payload["highlights"] = hl_obj
        else:
            payload["text"] = {"maxCharacters": eff_max_chars}

        eff_age: Optional[int] = None
        if max_age_hours is not None:
            eff_age = max(-1, min(MAX_EXA_FRESHNESS_HOURS, int(max_age_hours)))
            payload["maxAgeHours"] = eff_age

        t0 = time.perf_counter()
        try:
            data = self._post_exa(EXA_CONTENTS_ENDPOINT, payload, timeout_s=timeout_s)
        except ExaApiHttpError as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            logger.warning("Exa /contents failed (%s, %.0f ms).", exc.error_code, elapsed)
            return ExaContentsOutcome(
                ok=False,
                external_called=True,
                reason=f"exa_api_error:{exc.error_code}:{exc}",
                error_code=exc.error_code,
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
                latency_ms=elapsed,
                normalized_payload={
                    "status": "error",
                    "error": exc.error_code,
                    "message": str(exc),
                    "pages": [],
                },
            )

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        retrieved_at = _utc_now_iso()
        request_id = str(data.get("requestId") or "").strip() or None
        cost_usd = _extract_cost_usd(data)
        self._record_cost(cost_usd)

        raw_pages = data.get("results") if isinstance(data.get("results"), list) else []
        items: list[ExaEvidenceItem] = []
        norm_pages: list[dict[str, Any]] = []

        for entry in raw_pages[:MAX_EXA_CONTENTS_URLS]:
            if not isinstance(entry, dict):
                continue
            url = str(entry.get("url") or "").strip()
            if not url.lower().startswith("https://"):
                continue
            domain = (urlparse(url).hostname or "").lower()
            neutral_title = neutralize_untrusted_text(
                str(entry.get("title") or domain or "Halaman Web").strip(), max_chars=200
            )
            pub_raw = entry.get("publishedDate") or entry.get("published_at")
            pub_date = str(pub_raw).strip() if pub_raw else None
            author_raw = entry.get("author")
            author = str(author_raw).strip() if author_raw else None
            exa_id = str(entry.get("id") or "").strip() or None

            markers: list[str] = list(neutral_title.injection_markers)
            raw_text = str(entry.get("text") or "").strip()
            clean_text = ""
            if raw_text:
                nt = neutralize_untrusted_text(raw_text, max_chars=eff_max_chars)
                clean_text = nt.text
                for mk in nt.injection_markers:
                    if mk not in markers:
                        markers.append(mk)

            raw_hls = entry.get("highlights")
            clean_hls: list[str] = []
            if isinstance(raw_hls, list):
                for hl in raw_hls[:5]:
                    hl_s = str(hl or "").strip()
                    if hl_s:
                        nh = neutralize_untrusted_text(hl_s, max_chars=eff_max_chars)
                        clean_hls.append(nh.text)
                        for mk in nh.injection_markers:
                            if mk not in markers:
                                markers.append(mk)

            body = clean_text if (mode == "text" and clean_text) else ("\n".join(clean_hls).strip() or clean_text)
            norm_pages.append(
                {
                    "id": exa_id,
                    "title": neutral_title.text,
                    "url": url,
                    "domain": domain,
                    "text": clean_text,
                    "highlights": clean_hls,
                    "published_date": pub_date,
                    "author": author,
                    "retrieved_at": retrieved_at,
                    "max_age_hours": eff_age,
                }
            )
            items.append(
                ExaEvidenceItem(
                    title=neutral_title.text,
                    url=url,
                    domain=domain,
                    modality="pdf" if url.lower().split("?", 1)[0].endswith(".pdf") else "webpage",
                    content=body or neutral_title.text,
                    retrieved_at=retrieved_at,
                    published_at=pub_date,
                    author=author,
                    highlights=tuple(clean_hls),
                    exa_result_id=exa_id,
                    crawl_freshness_hours=eff_age,
                    injection_markers=tuple(markers),
                    metadata={
                        "source_provider": "exa_contents",
                        "content_mode": mode,
                        "exa_id": exa_id,
                        "request_id": request_id,
                    },
                )
            )

        normalized_payload: dict[str, Any] = {
            "status": "success",
            "pages": norm_pages,
            "request_id": request_id,
            "cost": cost_usd,
        }
        logger.info(
            "Exa /contents ok | mode=%s pages=%d latency=%.0f ms cost=%s req_id=%s",
            mode,
            len(norm_pages),
            elapsed,
            cost_usd,
            request_id,
        )
        return ExaContentsOutcome(
            ok=True,
            external_called=True,
            items=tuple(items),
            reason="ok" if items else "no_contents",
            budget_used=self.session_requests_used,
            budget_limit=self._config.max_requests_per_session,
            request_id=request_id,
            cost_usd=cost_usd,
            latency_ms=elapsed,
            normalized_payload=normalized_payload,
        )

    def search_with_privacy_guard(
        self,
        raw_query: str,
        *,
        personal_memory_values: Sequence[str] = (),
        local_doc_terms: Sequence[str] = (),
        max_results: Optional[int] = None,
        user_confirmed: bool = True,
        search_type: Optional[str] = None,
        category: Optional[str] = None,
        include_domains: Optional[Sequence[str]] = None,
        exclude_domains: Optional[Sequence[str]] = None,
        freshness_hours: Optional[int] = None,
        include_highlights: bool = True,
    ) -> ExaSearchOutcome:
        """Backward-compatible M6.4 entrypoint delegating cleanly to structured `exa_search()`."""
        return self.exa_search(
            raw_query,
            search_type=search_type,
            num_results=max_results,
            category=category,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
            freshness_hours=freshness_hours,
            include_highlights=include_highlights,
            personal_memory_values=personal_memory_values,
            local_doc_terms=local_doc_terms,
            user_confirmed=user_confirmed,
        )

    def search(
        self,
        sanitized_query: str,
        *,
        max_results: int = 3,
    ) -> list[SearchResult]:
        """SearchProvider compatibility method (expects already-sanitized public query)."""
        if not self.is_configured:
            raise ExternalSearchNotConfiguredError(
                "Exa External Search belum diaktifkan atau API key belum tersimpan di DPAPI."
            )
        outcome = self.exa_search(
            sanitized_query,
            num_results=max_results,
            user_confirmed=True,
        )
        if not outcome.ok:
            return []
        return [
            SearchResult(
                title=it.title,
                url=it.url,
                snippet=it.content[:500],
                retrieved_at=it.retrieved_at,
                published_at=it.published_at,
                source_name=f"Exa ({it.domain})",
            )
            for it in outcome.items
        ]

    def fetch_and_analyze_external_media(
        self,
        url: str,
        *,
        modality: str,  # "image" | "pdf" | "video"
        title: Optional[str] = None,
        max_pdf_pages: int = 3,
        max_video_frames: int = 4,
    ) -> list[ExaEvidenceItem]:
        """Safely fetch external PDF/Image/Video URL (SSRF/MIME/magic-byte/size gated) & analyze via Qwen Vision."""
        if not self._config.enabled:
            raise ExternalSecurityError("External media fetching ditolak karena Exa External Search dalam keadaan OFF.")

        fetched = self._media_fetcher.fetch(url, modality=modality)
        now = _utc_now_iso()
        label = (title or fetched.local_path.name).strip()
        out: list[ExaEvidenceItem] = []

        if modality == "image":
            if self._vision is not None and self._vision.is_vision_configured:
                vres = self._vision.analyze_image(
                    fetched.local_path,
                    prompt=DEFAULT_GROUNDED_IMAGE_PROMPT,
                    priority="interactive",
                )
                neutral = neutralize_untrusted_text(vres.description)
            else:
                neutral = neutralize_untrusted_text(
                    f"Gambar eksternal ({fetched.domain}, {fetched.byte_size} byte)."
                )
            out.append(
                ExaEvidenceItem(
                    title=label,
                    url=fetched.final_url,
                    domain=fetched.domain,
                    modality="image",
                    content=neutral.text,
                    retrieved_at=now,
                    frame_path=str(fetched.local_path),
                    injection_markers=neutral.injection_markers,
                    metadata={"sha256": fetched.sha256, "from_cache": fetched.from_cache},
                )
            )
            return out

        if modality == "pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(fetched.local_path))
            texts: list[str] = []
            for idx, page in enumerate(reader.pages[:10], start=1):
                pt = (page.extract_text() or "").strip()
                if pt:
                    texts.append(f"[Halaman {idx}] {pt}")
            combined = "\n".join(texts).strip()
            if combined:
                neutral = neutralize_untrusted_text(combined, max_chars=3000)
                out.append(
                    ExaEvidenceItem(
                        title=label,
                        url=fetched.final_url,
                        domain=fetched.domain,
                        modality="pdf",
                        content=neutral.text,
                        retrieved_at=now,
                        injection_markers=neutral.injection_markers,
                        metadata={"sha256": fetched.sha256, "pages": len(reader.pages)},
                    )
                )
            if self._vision is not None and self._vision.is_vision_configured:
                pages_dir = fetched.local_path.parent / f"pdf_{fetched.sha256[:12]}"
                rendered = render_pdf_visual_pages(
                    fetched.local_path, pages_dir, max_visual_pages=max_pdf_pages
                )
                for pnum, jpg_path, _reason in rendered:
                    vres = self._vision.analyze_image(
                        jpg_path, prompt=DEFAULT_PDF_PAGE_PROMPT, priority="interactive"
                    )
                    neutral = neutralize_untrusted_text(vres.description)
                    out.append(
                        ExaEvidenceItem(
                            title=f"{label} (Halaman {pnum})",
                            url=fetched.final_url,
                            domain=fetched.domain,
                            modality="pdf",
                            content=neutral.text,
                            retrieved_at=now,
                            frame_path=str(jpg_path),
                            injection_markers=neutral.injection_markers,
                            metadata={"page_number": pnum, "sha256": fetched.sha256},
                        )
                    )
            return out

        if modality == "video":
            frames_dir = fetched.local_path.parent / f"vid_{fetched.sha256[:12]}"
            frames, vmeta = extract_video_frames_adaptive(
                fetched.local_path, frames_dir, max_frames=max_video_frames
            )
            for fr in frames:
                if self._vision is not None and self._vision.is_vision_configured:
                    vres = self._vision.analyze_image(
                        fr.frame_path, prompt=DEFAULT_VIDEO_FRAME_PROMPT, priority="interactive"
                    )
                    neutral = neutralize_untrusted_text(vres.description)
                else:
                    neutral = neutralize_untrusted_text(
                        f"Frame video eksternal pada {fr.timestamp_label} (visual-only)."
                    )
                out.append(
                    ExaEvidenceItem(
                        title=f"{label} [{fr.timestamp_label}]",
                        url=fetched.final_url,
                        domain=fetched.domain,
                        modality="video",
                        content=f"[{fr.timestamp_label}] {neutral.text}",
                        retrieved_at=now,
                        frame_path=str(fr.frame_path),
                        timestamp_label=fr.timestamp_label,
                        injection_markers=neutral.injection_markers,
                        metadata={
                            "timestamp_sec": fr.timestamp_sec,
                            "audio_analyzed": False,
                            "visual_only": True,
                            "duration_sec": vmeta.get("duration_sec", 0.0),
                        },
                    )
                )
            return out

        return out
