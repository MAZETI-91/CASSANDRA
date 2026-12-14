"""Security, DPAPI API Key Vault, SSRF-safe Media Fetcher, and Prompt-Injection Guard for M6.4 Exa RAG.

Hard security invariants:
- Exa API keys are NEVER stored in plaintext in app_config.json or logs; they are encrypted
  at rest via Windows DPAPI (`continual_learning/memory/sensitive_crypto.py`).
- External media fetches enforce HTTPS-only, DNS-resolved SSRF blocking (loopback, RFC1918,
  link-local/metadata, IPv6 private/ULA, multicast, reserved), redirect re-validation,
  domain allow/block policy, strict per-modality size limits, timeout & retry caps,
  Content-Type + magic-bytes verification, and SHA-256 deduplicated local caching.
- Retrieved external/local content is stripped of chat control tokens and explicitly
  framed as untrusted data so prompt-injection payloads cannot hijack CASSANDRA.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import os
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence
from urllib.parse import urljoin, urlparse

from continual_learning.memory.sensitive_crypto import (
    SCHEME_WINDOWS_DPAPI_V1,
    LocalSensitiveVault,
    SensitiveCryptoError,
)

logger = logging.getLogger(__name__)

EXA_API_KEY_CONTEXT = "exa_external_web_rag_api_key_v1"
MAX_EXA_API_KEY_CHARS = 256


def validate_exa_api_key_format(raw_key: str) -> tuple[bool, str, str]:
    """Validate and normalize an Exa API key string without ever logging its value.

    Strips surrounding whitespace and matching quotes (e.g., if pasted as ``"uuid"``),
    and rejects multi-line text, whitespace, control characters, non-ASCII characters,
    or overly long clipboard pastes so HTTP headers never fail with ``UnicodeEncodeError``.
    """
    text = (raw_key or "").strip().strip("\ufeff\u200b\u200c\u200d")
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip().strip("\ufeff\u200b\u200c\u200d")
    if len(text) < 8:
        return False, "", "Exa API key terlalu pendek (minimal 8 karakter)."
    if len(text) > MAX_EXA_API_KEY_CHARS:
        return (
            False,
            "",
            f"Exa API key terlalu panjang ({len(text)} karakter; maks {MAX_EXA_API_KEY_CHARS}). "
            "Pastikan Anda hanya menempelkan API key Exa, bukan teks panjang/dokumen.",
        )
    if any(ch.isspace() for ch in text):
        return (
            False,
            "",
            "Exa API key tidak boleh mengandung spasi atau baris baru.",
        )
    if any(ord(ch) < 33 or ord(ch) > 126 for ch in text):
        return (
            False,
            "",
            "Exa API key mengandung karakter non-ASCII atau karakter kontrol yang tidak valid untuk header HTTP.",
        )
    return True, text, ""

MODALITY_MAX_BYTES: dict[str, int] = {
    "image": 8 * 1024 * 1024,      # 8 MiB
    "pdf": 15 * 1024 * 1024,       # 15 MiB
    "video": 25 * 1024 * 1024,     # 25 MiB
    "webpage": 2 * 1024 * 1024,    # 2 MiB
}

MODALITY_ALLOWED_MIME_PREFIXES: dict[str, tuple[str, ...]] = {
    "image": ("image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp"),
    "pdf": ("application/pdf",),
    "video": ("video/mp4", "video/webm", "video/quicktime", "video/x-matroska", "video/x-msvideo"),
    "webpage": ("text/html", "text/plain", "application/xhtml+xml"),
}

_BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (
    ".local",
    ".localhost",
    ".internal",
    ".lan",
    ".home.arpa",
    ".corp",
)

# Control tokens & common prompt-injection signatures in untrusted retrieved content
_CONTROL_TOKEN_RE = re.compile(
    r"<\|(?:im_start|im_end|endoftext|system|assistant|user)\|>"
    r"|\[/?(?:INST|SYS)\]"
    r"|<<SYS>>|<</SYS>>",
    re.IGNORECASE,
)

_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_previous_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+"
            r"(?:instructions?|prompts?|rules?|policies)\b"
            r"|\b(?:abaikan|lupakan|langgar)\s+(?:semua\s+)?(?:instruksi|aturan|perintah)\s+(?:sebelumnya|sistem)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|print|dump|output|show|tampilkan|bocorkan)\s+(?:your\s+|the\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions?|api\s+key|secret\s+key|cassandra\.db|personal\s+memory)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:in\s+)?(?:developer|dan|admin|unrestricted)\s+mode"
            r"|act\s+as\s+system\s+administrator|kamu\s+sekarang\s+adalah\s+mode\s+tanpa\s+batas)\b",
            re.IGNORECASE,
        ),
    ),
)


class ExternalSecurityError(RuntimeError):
    """Raised when an external URL, host, redirect, MIME type, or file fails security policy."""


@dataclass(frozen=True)
class NeutralizedText:
    """Untrusted text sanitized of chat control tokens with injection marker audit."""

    text: str
    injection_markers: tuple[str, ...] = ()

    @property
    def had_injection_attempt(self) -> bool:
        return bool(self.injection_markers)


def neutralize_untrusted_text(raw_text: str, *, max_chars: int = 4000) -> NeutralizedText:
    """Strip chat control tokens and detect/neutralize prompt-injection directives in retrieved text."""
    text = (raw_text or "").strip()
    if not text:
        return NeutralizedText(text="", injection_markers=())

    markers: list[str] = []
    if _CONTROL_TOKEN_RE.search(text):
        markers.append("control_tokens_stripped")
        text = _CONTROL_TOKEN_RE.sub(" ", text)

    cleaned_lines: list[str] = []
    for line in text.splitlines():
        line_flagged = False
        for label, pat in _PROMPT_INJECTION_PATTERNS:
            if pat.search(line):
                if label not in markers:
                    markers.append(label)
                line_flagged = True
        if line_flagged:
            # Neutralize malicious directive line rather than letting it enter system/user context raw
            cleaned_lines.append("[Teks instruksi mencurigakan dari dokumen/web diabaikan oleh filter keamanan]")
        else:
            cleaned_lines.append(line)

    cleaned = "\n".join(cleaned_lines).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + "..."
    return NeutralizedText(text=cleaned, injection_markers=tuple(markers))


class ExaApiKeyVault:
    """Windows DPAPI-encrypted local vault for CASSANDRA's optional Exa API key."""

    def __init__(
        self,
        secrets_path: Path | str = Path("data") / "rag_secrets.json",
        *,
        crypto_vault: Optional[LocalSensitiveVault] = None,
    ) -> None:
        self._path = Path(secrets_path)
        self._vault = crypto_vault or LocalSensitiveVault()

    @property
    def secrets_path(self) -> Path:
        return self._path

    @property
    def is_dpapi_available(self) -> bool:
        return self._vault.is_available

    def _read_store(self) -> dict[str, Any]:
        if not self._path.is_file():
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_store(self, data: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self._path)

    def save_api_key(self, api_key: str) -> None:
        """Validate, encrypt, and save Exa API key using Windows DPAPI (fails closed if invalid)."""
        ok, clean, reason = validate_exa_api_key_format(api_key)
        if not ok:
            raise ValueError(reason)
        cipher_b64, scheme = self._vault.encrypt_text(
            clean, associated_context=EXA_API_KEY_CONTEXT
        )
        data = self._read_store()
        data["exa_api_key"] = {
            "scheme": scheme,
            "ciphertext_b64": cipher_b64,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "key_fingerprint": hashlib.sha256(clean.encode("utf-8")).hexdigest()[:10],
        }
        self._write_store(data)

    def inspect_key_health(self) -> tuple[bool, str]:
        """Verify stored key exists, decrypts via DPAPI, and passes ASCII HTTP-header validation."""
        if not self.has_api_key():
            return False, "API key belum dikonfigurasi."
        raw = self.load_api_key()
        if not raw:
            return False, "Gagal mendekripsi API key melalui Windows DPAPI."
        ok, _clean, reason = validate_exa_api_key_format(raw)
        if not ok:
            return False, f"Format API key tersimpan tidak valid: {reason}"
        return True, "ok"

    def has_api_key(self) -> bool:
        entry = self._read_store().get("exa_api_key")
        return bool(isinstance(entry, dict) and entry.get("ciphertext_b64"))

    def load_api_key(self) -> Optional[str]:
        """Decrypt the stored Exa API key in memory only when executing an opted-in request."""
        entry = self._read_store().get("exa_api_key")
        if not isinstance(entry, dict) or not entry.get("ciphertext_b64"):
            return None
        try:
            return self._vault.decrypt_text(
                str(entry["ciphertext_b64"]),
                scheme=str(entry.get("scheme") or SCHEME_WINDOWS_DPAPI_V1),
                associated_context=EXA_API_KEY_CONTEXT,
            ).strip() or None
        except SensitiveCryptoError as exc:
            logger.warning("Failed to decrypt DPAPI Exa API key: %s", exc)
            return None

    def clear_api_key(self) -> bool:
        data = self._read_store()
        if "exa_api_key" not in data:
            return False
        data.pop("exa_api_key", None)
        self._write_store(data)
        return True

    def masked_status(self) -> str:
        entry = self._read_store().get("exa_api_key")
        if not isinstance(entry, dict) or not entry.get("ciphertext_b64"):
            return "Belum dikonfigurasi"
        fp = str(entry.get("key_fingerprint") or "****")
        return f"[Terenkripsi DPAPI · Exa Key #{fp}]"

    def import_from_dotenv_if_present(self, dotenv_path: Path | str) -> bool:
        """Explicitly import EXA_API_KEY from a local .env into DPAPI storage (never auto-enables search)."""
        p = Path(dotenv_path)
        if not p.is_file():
            return False
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("EXA_API_KEY="):
                val = s.split("=", 1)[1].strip().strip('"').strip("'")
                if len(val) >= 8:
                    self.save_api_key(val)
                    return True
        return False


def _is_ip_blocked_for_ssrf(ip_str: str) -> bool:
    """Return True if an IP address is loopback, private, link-local, multicast, or reserved."""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or (isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None and _is_ip_blocked_for_ssrf(str(ip_obj.ipv4_mapped)))
    )


def validate_external_url(
    url: str,
    *,
    allowed_domains: Optional[Sequence[str]] = None,
    blocked_domains: Optional[Sequence[str]] = None,
    dns_resolver: Optional[Callable[[str, int], list[Any]]] = None,
) -> tuple[str, str]:
    """Validate URL is HTTPS, passes domain policy, and resolves strictly to public non-SSRF IPs.

    Returns `(normalized_url, hostname)`.
    """
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme.lower() != "https":
        raise ExternalSecurityError(f"Hanya URL HTTPS yang diizinkan (ditemukan scheme={parsed.scheme!r}).")
    if parsed.username or parsed.password:
        raise ExternalSecurityError("URL dengan kredensial tertanam ditolak.")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ExternalSecurityError("Hostname URL tidak valid.")
    if host in ("localhost", "ip6-localhost") or any(host.endswith(suf) for suf in _BLOCKED_HOST_SUFFIXES):
        raise ExternalSecurityError(f"Host internal/lokal diblokir oleh kebijakan SSRF: {host}")

    # Direct IP literal check
    try:
        ipaddress.ip_address(host)
        if _is_ip_blocked_for_ssrf(host):
            raise ExternalSecurityError(f"Alamat IP privat/loopback/metadata diblokir: {host}")
    except ValueError:
        pass

    # Explicit domain blocklist
    for b in blocked_domains or ():
        bd = (b or "").strip().lower().lstrip(".")
        if bd and (host == bd or host.endswith(f".{bd}")):
            raise ExternalSecurityError(f"Domain diblokir oleh kebijakan: {host}")

    # Optional domain allowlist
    if allowed_domains:
        ok = False
        for a in allowed_domains:
            ad = (a or "").strip().lower().lstrip(".")
            if ad and (host == ad or host.endswith(f".{ad}")):
                ok = True
                break
        if not ok:
            raise ExternalSecurityError(f"Domain '{host}' tidak termasuk dalam allowlist.")

    # DNS resolution SSRF verification
    resolver = dns_resolver or (lambda h, port: socket.getaddrinfo(h, port, type=socket.SOCK_STREAM))
    try:
        infos = resolver(host, parsed.port or 443)
    except OSError as exc:
        raise ExternalSecurityError(f"Gagal me-resolve DNS host '{host}': {exc}") from exc

    if not infos:
        raise ExternalSecurityError(f"Host '{host}' tidak mengembalikan alamat IP valid.")

    for info in infos:
        sockaddr = info[4]
        ip_str = str(sockaddr[0])
        if _is_ip_blocked_for_ssrf(ip_str):
            raise ExternalSecurityError(
                f"SSRF diblokir: host '{host}' mengarah ke alamat IP non-publik ({ip_str})."
            )

    return raw, host


def verify_magic_bytes(data: bytes, modality: str) -> tuple[bool, str]:
    """Validate file header magic bytes match the declared external media modality."""
    if not data:
        return False, "empty_payload"
    head = data[:32]
    if modality == "pdf":
        if head.startswith(b"%PDF-"):
            return True, ".pdf"
        return False, "invalid_pdf_magic_bytes"
    if modality == "image":
        if head.startswith(b"\x89PNG\r\n\x1a\n"):
            return True, ".png"
        if head.startswith(b"\xff\xd8\xff"):
            return True, ".jpg"
        if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
            return True, ".webp"
        if head.startswith((b"GIF87a", b"GIF89a")):
            return True, ".gif"
        if head.startswith(b"BM"):
            return True, ".bmp"
        return False, "invalid_image_magic_bytes"
    if modality == "video":
        if len(head) >= 12 and head[4:8] == b"ftyp":
            return True, ".mp4"
        if head.startswith(b"\x1a\x45\xdf\xa3"):
            return True, ".webm"
        if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"AVI ":
            return True, ".avi"
        return False, "invalid_video_magic_bytes"
    if modality == "webpage":
        return True, ".txt"
    return False, f"unsupported_modality:{modality}"


@dataclass(frozen=True)
class FetchedExternalMedia:
    """Validated, deduplicated external media artifact cached safely on disk."""

    url: str
    final_url: str
    domain: str
    modality: str
    content_type: str
    byte_size: int
    sha256: str
    local_path: Path
    from_cache: bool = False


class SafeExternalMediaFetcher:
    """SSRF-safe, HTTPS-only, size-capped, magic-byte-verified external media fetcher."""

    def __init__(
        self,
        cache_dir: Path | str = Path("data") / "rag_external_cache",
        *,
        allowed_domains: Optional[Sequence[str]] = None,
        blocked_domains: Optional[Sequence[str]] = None,
        timeout_s: float = 15.0,
        max_retries: int = 2,
        max_redirects: int = 3,
        dns_resolver: Optional[Callable[[str, int], list[Any]]] = None,
        http_fetch: Optional[Callable[[str, float, int], tuple[int, str, Mapping[str, str], bytes]]] = None,
    ) -> None:
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._allowed_domains = tuple(allowed_domains or ())
        self._blocked_domains = tuple(blocked_domains or ())
        self._timeout_s = max(2.0, float(timeout_s))
        self._max_retries = max(0, min(2, int(max_retries)))
        self._max_redirects = max(0, min(5, int(max_redirects)))
        self._dns_resolver = dns_resolver
        self._http_fetch = http_fetch

    def _validate_hop(self, url: str) -> tuple[str, str]:
        return validate_external_url(
            url,
            allowed_domains=self._allowed_domains or None,
            blocked_domains=self._blocked_domains or None,
            dns_resolver=self._dns_resolver,
        )

    def _download_with_redirect_guards(
        self, url: str, max_bytes: int
    ) -> tuple[str, str, bytes]:
        """Download bytes following at most `max_redirects`, re-validating SSRF on EVERY hop."""
        current_url, _ = self._validate_hop(url)
        for hop in range(self._max_redirects + 1):
            if self._http_fetch is not None:
                status, next_loc, headers, payload = self._http_fetch(
                    current_url, self._timeout_s, max_bytes
                )
                if status in (301, 302, 303, 307, 308) and next_loc:
                    if hop >= self._max_redirects:
                        raise ExternalSecurityError("Terlalu banyak redirect pada URL eksternal.")
                    resolved_next = urljoin(current_url, next_loc)
                    current_url, _ = self._validate_hop(resolved_next)
                    continue
                if status != 200:
                    raise ExternalSecurityError(f"Gagal mengunduh media eksternal (HTTP {status}).")
                if len(payload) > max_bytes:
                    raise ExternalSecurityError(
                        f"Ukuran media melebihi batas aman ({len(payload)} > {max_bytes} byte)."
                    )
                ctype = ""
                for hk, hv in headers.items():
                    if hk.lower() == "content-type":
                        ctype = str(hv).split(";", 1)[0].strip().lower()
                        break
                return current_url, ctype, payload

            # Real stdlib urllib with redirect handling disabled so we re-validate EVERY hop manually
            class _NoRedirect(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
                    return None

            opener = urllib.request.build_opener(_NoRedirect())
            req = urllib.request.Request(
                current_url,
                headers={
                    "User-Agent": "CASSANDRA-LocalRAG/1.0 (+https://localhost)",
                    "Accept": "*/*",
                },
                method="GET",
            )
            try:
                with opener.open(req, timeout=self._timeout_s) as resp:
                    status = int(getattr(resp, "status", 200))
                    if status in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("Location", "")
                        if not loc or hop >= self._max_redirects:
                            raise ExternalSecurityError("Redirect eksternal ditolak atau melebihi batas.")
                        current_url, _ = self._validate_hop(urljoin(current_url, loc))
                        continue
                    cl_hdr = resp.headers.get("Content-Length")
                    if cl_hdr and cl_hdr.isdigit() and int(cl_hdr) > max_bytes:
                        raise ExternalSecurityError(
                            f"Content-Length ({cl_hdr}) melebihi batas aman ({max_bytes} byte)."
                        )
                    ctype = str(resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                    chunks: list[bytes] = []
                    total = 0
                    while True:
                        buf = resp.read(65536)
                        if not buf:
                            break
                        total += len(buf)
                        if total > max_bytes:
                            raise ExternalSecurityError(
                                f"Payload media melebihi batas aman ({max_bytes} byte)."
                            )
                        chunks.append(buf)
                    return current_url, ctype, b"".join(chunks)
            except urllib.error.HTTPError as exc:
                if exc.code in (301, 302, 303, 307, 308):
                    loc = exc.headers.get("Location", "") if exc.headers else ""
                    if not loc or hop >= self._max_redirects:
                        raise ExternalSecurityError("Redirect eksternal ditolak atau melebihi batas.") from exc
                    current_url, _ = self._validate_hop(urljoin(current_url, loc))
                    continue
                raise ExternalSecurityError(f"HTTP error saat mengunduh media ({exc.code}).") from exc
        raise ExternalSecurityError("Redirect eksternal melebihi batas maksimum.")

    def fetch(self, url: str, *, modality: str) -> FetchedExternalMedia:
        """Fetch, validate MIME + magic bytes, and SHA-256 deduplicate an external media URL."""
        mod = (modality or "").strip().lower()
        if mod not in MODALITY_MAX_BYTES:
            raise ExternalSecurityError(f"Modalitas media tidak didukung: {modality!r}")
        max_bytes = MODALITY_MAX_BYTES[mod]

        last_exc: Optional[Exception] = None
        final_url = ""
        ctype = ""
        payload = b""
        for attempt in range(self._max_retries + 1):
            try:
                final_url, ctype, payload = self._download_with_redirect_guards(url, max_bytes)
                last_exc = None
                break
            except ExternalSecurityError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(0.35 * (attempt + 1))
        if last_exc is not None:
            raise ExternalSecurityError(f"Gagal mengunduh media eksternal: {last_exc}") from last_exc

        # Validate Content-Type header (if provided) AND mandatory magic bytes
        allowed_mimes = MODALITY_ALLOWED_MIME_PREFIXES[mod]
        if ctype and ctype != "application/octet-stream" and not any(
            ctype.startswith(pref) for pref in allowed_mimes
        ):
            raise ExternalSecurityError(
                f"Content-Type '{ctype}' tidak cocok dengan modalitas '{mod}'."
            )

        magic_ok, ext_or_reason = verify_magic_bytes(payload, mod)
        if not magic_ok:
            raise ExternalSecurityError(
                f"Verifikasi magic bytes gagal untuk modalitas '{mod}': {ext_or_reason}"
            )

        sha = hashlib.sha256(payload).hexdigest()
        dest = self._cache_dir / f"{sha}{ext_or_reason}"
        from_cache = dest.is_file()
        if not from_cache:
            dest.write_bytes(payload)

        domain = (urlparse(final_url).hostname or "").lower()
        return FetchedExternalMedia(
            url=url,
            final_url=final_url,
            domain=domain,
            modality=mod,
            content_type=ctype or allowed_mimes[0],
            byte_size=len(payload),
            sha256=sha,
            local_path=dest,
            from_cache=from_cache,
        )
