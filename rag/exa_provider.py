"""M6.4 Direct Exa REST API External Web RAG Provider (Opt-In, Default OFF).

Architectural invariants (Approved Decisions D3 & D5):
- Direct Exa REST API (`https://api.exa.ai/search`, `https://api.exa.ai/contents`)
  using stdlib HTTP — zero third-party SDK bloat.
- External search is DEFAULT OFF (`enabled=False`) and requires explicit Owner opt-in.
- API key is stored & decrypted strictly via `ExaApiKeyVault` (Windows DPAPI).
- Every outbound query MUST pass `QuerySanitizer` with ALL active personal memory values
  and local document terms stripped — ZERO personal memory / local doc / private chat leakage.
- Enforces session request budget, timeouts, retry caps, domain allow/block lists,
  SSRF-safe multimodal media fetching (PDF, Image, safe Video), and prompt-injection
  neutralization on all retrieved web content.
- Strictly Voice Gate compliant: external video processing extracts visual frames ONLY.
"""

from __future__ import annotations

import json
import logging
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
)
from rag.multimodal_ingestor import extract_video_frames_adaptive, render_pdf_visual_pages
from rag.query_sanitizer import QuerySanitizer, SanitizedQuery
from rag.search_provider import ExternalSearchNotConfiguredError, SearchProvider, SearchResult

logger = logging.getLogger(__name__)

EXA_SEARCH_ENDPOINT = "https://api.exa.ai/search"
EXA_CONTENTS_ENDPOINT = "https://api.exa.ai/contents"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ExaConfig:
    """Owner-controlled runtime settings for optional Exa external web search."""

    enabled: bool = False  # HARD DEFAULT OFF
    ask_every_time: bool = False
    max_results: int = 3
    max_requests_per_session: int = 12
    timeout_s: float = 15.0
    max_retries: int = 2
    include_domains: tuple[str, ...] = ()
    exclude_domains: tuple[str, ...] = ()
    search_type: str = "auto"  # Exa search type: auto | neural | fast
    max_text_chars_per_result: int = 1600

    @classmethod
    def from_app_config(cls, app_config: Optional[dict[str, Any]] = None) -> "ExaConfig":
        hr = (app_config or {}).get("hybrid_rag", {})
        if not isinstance(hr, dict):
            hr = {}
        return cls(
            enabled=bool(hr.get("external_search_enabled", False)),
            ask_every_time=bool(hr.get("ask_every_time", False)),
            max_results=max(1, min(6, int(hr.get("max_results", 3)))),
            max_requests_per_session=max(1, int(hr.get("max_requests_per_session", 12))),
            timeout_s=max(3.0, float(hr.get("timeout_s", 15.0))),
            max_retries=max(0, min(2, int(hr.get("max_retries", 2)))),
            include_domains=tuple(str(d).strip() for d in (hr.get("include_domains") or ()) if str(d).strip()),
            exclude_domains=tuple(str(d).strip() for d in (hr.get("exclude_domains") or ()) if str(d).strip()),
        )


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
    frame_path: Optional[str] = None
    timestamp_label: Optional[str] = None
    injection_markers: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExaSearchOutcome:
    """Structured outcome of an Exa search request with full privacy & budget audit."""

    ok: bool
    external_called: bool
    sanitized_query: Optional[SanitizedQuery] = None
    items: tuple[ExaEvidenceItem, ...] = ()
    reason: str = ""
    budget_used: int = 0
    budget_limit: int = 12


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


class ExaSearchProvider(SearchProvider):
    """Direct Exa REST API SearchProvider with DPAPI vault, QuerySanitizer, and multimodal media support."""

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
    ) -> None:
        self._config = config or ExaConfig()
        self._vault = key_vault or ExaApiKeyVault()
        self._sanitizer = sanitizer or QuerySanitizer()
        self._media_fetcher = media_fetcher or SafeExternalMediaFetcher(
            allowed_domains=self._config.include_domains or None,
            blocked_domains=self._config.exclude_domains or None,
            timeout_s=self._config.timeout_s,
            max_retries=self._config.max_retries,
        )
        self._vision = vision_service
        self._http_post = http_post or _default_exa_http_post
        self._lock = threading.Lock()
        self._session_requests_used = 0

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

    def set_enabled(self, enabled: bool) -> None:
        self._config.enabled = bool(enabled)

    def set_ask_every_time(self, ask: bool) -> None:
        self._config.ask_every_time = bool(ask)

    def reset_session_budget(self) -> None:
        with self._lock:
            self._session_requests_used = 0

    def status_summary(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "enabled": self._config.enabled,
            "ask_every_time": self._config.ask_every_time,
            "has_api_key": self._vault.has_api_key(),
            "key_status": self._vault.masked_status(),
            "is_active": self.is_configured,
            "session_requests_used": self.session_requests_used,
            "session_requests_limit": self._config.max_requests_per_session,
            "include_domains": list(self._config.include_domains),
            "exclude_domains": list(self._config.exclude_domains),
        }

    def _consume_budget(self) -> bool:
        with self._lock:
            if self._session_requests_used >= self._config.max_requests_per_session:
                return False
            self._session_requests_used += 1
            return True

    def _post_exa(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        api_key = self._vault.load_api_key()
        if not api_key:
            raise ExternalSearchNotConfiguredError(
                "Exa API key tidak tersedia di vault DPAPI lokal."
            )
        headers = {
            "x-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "CASSANDRA-LocalRAG/1.0",
        }
        last_err = ""
        for attempt in range(self._config.max_retries + 1):
            try:
                status, data = self._http_post(
                    endpoint, headers, payload, self._config.timeout_s
                )
                if status == 200:
                    return data
                last_err = f"Exa HTTP {status}: {str(data.get('error') or data)[:160]}"
                if status in (400, 401, 403):
                    break  # Do not retry auth/bad-request errors
            except Exception as exc:
                last_err = f"Exa request error: {exc}"
            if attempt < self._config.max_retries:
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(last_err or "Exa API request failed.")

    def search_with_privacy_guard(
        self,
        raw_query: str,
        *,
        personal_memory_values: Sequence[str] = (),
        local_doc_terms: Sequence[str] = (),
        max_results: Optional[int] = None,
        user_confirmed: bool = True,
    ) -> ExaSearchOutcome:
        """Execute an opt-in, QuerySanitizer-gated Exa web search with zero personal data leakage."""
        if not self._config.enabled:
            return ExaSearchOutcome(
                ok=False,
                external_called=False,
                reason="external_search_disabled_by_default",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
            )
        if not self._vault.has_api_key():
            return ExaSearchOutcome(
                ok=False,
                external_called=False,
                reason="exa_api_key_missing",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
            )
        if self._config.ask_every_time and not user_confirmed:
            return ExaSearchOutcome(
                ok=False,
                external_called=False,
                reason="awaiting_explicit_user_confirmation",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
            )

        # Strip ALL personal memory values + local private document identifiers BEFORE outbound call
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
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
            )

        if not self._consume_budget():
            return ExaSearchOutcome(
                ok=False,
                external_called=False,
                sanitized_query=sanitized,
                reason="session_request_budget_exceeded",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
            )

        k = max(1, min(6, int(max_results or self._config.max_results)))
        payload: dict[str, Any] = {
            "query": sanitized.sanitized_query,
            "type": self._config.search_type,
            "numResults": k,
            "contents": {
                "text": {"maxCharacters": self._config.max_text_chars_per_result},
                "highlights": {"numSentences": 3, "highlightsPerUrl": 2},
            },
        }
        if self._config.include_domains:
            payload["includeDomains"] = list(self._config.include_domains)
        if self._config.exclude_domains:
            payload["excludeDomains"] = list(self._config.exclude_domains)

        try:
            data = self._post_exa(EXA_SEARCH_ENDPOINT, payload)
        except Exception as exc:
            logger.warning("Exa search call failed cleanly: %s", exc)
            return ExaSearchOutcome(
                ok=False,
                external_called=True,
                sanitized_query=sanitized,
                reason=f"exa_api_error:{exc}",
                budget_used=self.session_requests_used,
                budget_limit=self._config.max_requests_per_session,
            )

        retrieved_at = _utc_now_iso()
        raw_results = data.get("results") if isinstance(data.get("results"), list) else []
        items: list[ExaEvidenceItem] = []
        for entry in raw_results[:k]:
            if not isinstance(entry, dict):
                continue
            url = str(entry.get("url") or "").strip()
            if not url.lower().startswith("https://"):
                continue
            domain = (urlparse(url).hostname or "").lower()
            title = str(entry.get("title") or domain or "Sumber Web").strip()
            pub = entry.get("publishedDate") or entry.get("published_at")
            pub_str = str(pub).strip() if pub else None

            highlights = entry.get("highlights")
            hl_text = " ".join(str(h).strip() for h in highlights if str(h).strip()) if isinstance(highlights, list) else ""
            raw_text = str(entry.get("text") or "").strip() or hl_text or str(entry.get("snippet") or "").strip()
            if not raw_text:
                continue

            neutral = neutralize_untrusted_text(raw_text, max_chars=self._config.max_text_chars_per_result)
            modality = "pdf" if url.lower().split("?", 1)[0].endswith(".pdf") else "webpage"
            items.append(
                ExaEvidenceItem(
                    title=neutralize_untrusted_text(title, max_chars=180).text,
                    url=url,
                    domain=domain,
                    modality=modality,
                    content=neutral.text,
                    retrieved_at=retrieved_at,
                    published_at=pub_str,
                    injection_markers=neutral.injection_markers,
                    metadata={"source_provider": "exa", "exa_id": entry.get("id")},
                )
            )

        return ExaSearchOutcome(
            ok=True,
            external_called=True,
            sanitized_query=sanitized,
            items=tuple(items),
            reason="ok" if items else "no_results",
            budget_used=self.session_requests_used,
            budget_limit=self._config.max_requests_per_session,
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
        outcome = self.search_with_privacy_guard(
            sanitized_query,
            max_results=max_results,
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
            # Optional selective visual page analysis for diagrams in external PDFs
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
            # Strictly visual-only (Voice Gate: audio NEVER decoded/analyzed!)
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
