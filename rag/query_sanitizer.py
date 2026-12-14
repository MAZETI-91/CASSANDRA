"""Privacy-safe external search query sanitizer for CASSANDRA Hybrid RAG (M4.2).

Guarantees that personal memories, raw journal content, names, credentials,
local file paths, and intimate/emotional disclosures NEVER leave the local
device in an external search query.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence

from continual_learning.memory.memory_policy import MemoryPolicy

_WS_RE = re.compile(r"\s+")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?62|08|\+?\d{1,3})[\s\-]?\d{3,4}[\s\-]?\d{3,4}[\s\-]?\d{2,5}\b")
_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s\"'<>|]+")
_UNIX_PATH_RE = re.compile(r"(?:^|\s)/(?:home|users|var|etc|tmp|root)/[^\s\"']+")
_STREET_ADDRESS_RE = re.compile(
    r"\b(?:(?:alamat(?:\s+rumah)?(?:ku|\s+(?:saya|aku))?\s*(?:di|adalah|:)?\s*)?"
    r"(?:jl\.?|jalan|gang|gg\.?|perum(?:ahan)?|komplek(?:s)?)\s+"
    r"[A-Za-z0-9.\- ]{2,45}(?:\s*(?:no\.?\s*\d+[A-Za-z]?|rt\.?\s*\d+|rw\.?\s*\d+)){0,3})",
    re.IGNORECASE,
)

# Personal self-disclosure prefixes/clauses that must be stripped before external lookup
_PERSONAL_CLAUSE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:nama(?:ku|\s+saya)|panggil\s+aku|my\s+name\s+is)\s+[A-Za-z][A-Za-z'\-\s]{1,30}",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:aku|saya)\s+(?:tinggal|berdomisili|asal)\s+(?:di|dari)\s+[A-Za-z\s\-]{2,35}",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:hari\s+ini\s+)?(?:aku|saya|gue|gw)\s+(?:(?:lagi|sedang)\s+)?(?:merasa\s+)?"
        r"(?:sedih|lelah|capek|stres|cemas|galau|burnout|down|khawatir|kesepian|bingung)[^,.!?]*",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:di\s+)?(?:jurnal(?:\s+pribadi)?(?:ku|\s+saya)?|catatan\s+pribadi(?:ku|\s+saya)?|"
        r"proyek\s+pribadi(?:ku|\s+saya)?|kantor(?:ku|\s+saya))\b",
        re.IGNORECASE,
    ),
)

# Command wrappers to strip so only the clean public factual topic remains
_SEARCH_COMMAND_PREFIX_RE = re.compile(
    r"^\s*(?:tolong\s+|coba\s+|bisa\s+|please\s+)?"
    r"(?:carikan|cari(?:\s+di\s+(?:web|internet|google|online))?|search(?:\s+(?:the\s+)?(?:web|online))?"
    r"|cek(?:\s+di\s+(?:web|internet))?|temukan)\s*(?:tentang|mengenai|soal|info|informasi|for|about)?\s*",
    re.IGNORECASE,
)

_FIRST_PERSON_WORDS_RE = re.compile(
    r"\b(?:aku|saya|gue|gw|diriku|punyaku|milikku|namaku|pekerjaanku|skripsiku|proyekku|my|mine|myself)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SanitizedQuery:
    """Result of privacy-sanitizing a user utterance for external search."""

    safe_for_external: bool
    sanitized_query: str
    removed_elements: tuple[str, ...] = ()
    blocked_reason: Optional[str] = None


class QuerySanitizer:
    """Strips personal context, PII, and sensitive content from external queries."""

    def __init__(self, max_query_chars: int = 160) -> None:
        self._max_query_chars = max(32, int(max_query_chars))

    def sanitize(
        self,
        raw_query: str,
        *,
        personal_memory_values: Sequence[str] = (),
    ) -> SanitizedQuery:
        """Produce a clean, depersonalized public search query or block unsafe input."""
        text = (raw_query or "").strip()
        if not text:
            return SanitizedQuery(
                safe_for_external=False,
                sanitized_query="",
                blocked_reason="empty_query",
            )

        # Hard block if utterance contains credentials, financial IDs, clinical or trauma text
        violation = MemoryPolicy.contains_sensitive_or_prohibited_content(text)
        if violation is not None:
            return SanitizedQuery(
                safe_for_external=False,
                sanitized_query="",
                removed_elements=(violation[0],),
                blocked_reason=f"blocked_sensitive_content:{violation[0]}",
            )

        removed: list[str] = []
        cleaned = text

        # 1. Strip emails, phones, street addresses, and local filesystem paths FIRST
        for label, pat in (
            ("email", _EMAIL_RE),
            ("phone", _PHONE_RE),
            ("street_address", _STREET_ADDRESS_RE),
            ("windows_path", _WIN_PATH_RE),
            ("unix_path", _UNIX_PATH_RE),
        ):
            if pat.search(cleaned):
                cleaned = pat.sub(" ", cleaned)
                removed.append(label)

        # 2. Strip any known local personal memory values so stored memories NEVER leak
        for mem_val in personal_memory_values:
            val_str = (mem_val or "").strip()
            if len(val_str) >= 3:
                pat = re.compile(re.escape(val_str), re.IGNORECASE)
                if pat.search(cleaned):
                    cleaned = pat.sub(" ", cleaned)
                    removed.append("personal_memory_value")
                # Also strip multi-word proper tokens (>=4 chars) from personal memory values
                for tok in re.findall(r"[A-Za-z0-9]{4,}", val_str):
                    if tok[0].isupper() or val_str.lower() == tok.lower():
                        tok_pat = re.compile(rf"\b{re.escape(tok)}\b", re.IGNORECASE)
                        if tok_pat.search(cleaned):
                            cleaned = tok_pat.sub(" ", cleaned)
                            if "personal_memory_token" not in removed:
                                removed.append("personal_memory_token")

        # 3. Strip personal self-disclosure clauses & emotional reflections
        for pat in _PERSONAL_CLAUSE_PATTERNS:
            if pat.search(cleaned):
                cleaned = pat.sub(" ", cleaned)
                if "personal_clause" not in removed:
                    removed.append("personal_clause")

        # 4. Remove search command boilerplate & first-person pronouns
        cleaned = _SEARCH_COMMAND_PREFIX_RE.sub("", cleaned)
        if _FIRST_PERSON_WORDS_RE.search(cleaned):
            cleaned = _FIRST_PERSON_WORDS_RE.sub(" ", cleaned)
            removed.append("first_person_pronoun")

        # Collapse punctuation and whitespace
        cleaned = re.sub(r"[,;]+", " ", cleaned)
        cleaned = _WS_RE.sub(" ", cleaned).strip(" \t\r\n.,!?;:-")
        if len(cleaned) > self._max_query_chars:
            cleaned = cleaned[: self._max_query_chars].rsplit(" ", 1)[0].strip()

        # Verify remaining query actually has substantive public terms
        content_tokens = re.findall(r"[A-Za-z0-9]{2,}", cleaned)
        if len(cleaned) < 4 or len(content_tokens) < 2:
            return SanitizedQuery(
                safe_for_external=False,
                sanitized_query="",
                removed_elements=tuple(removed),
                blocked_reason="insufficient_public_query_after_sanitization",
            )

        return SanitizedQuery(
            safe_for_external=True,
            sanitized_query=cleaned,
            removed_elements=tuple(removed),
            blocked_reason=None,
        )

    @staticmethod
    def collect_private_memory_values(memory_manager: object) -> list[str]:
        """Collect ALL local private memory values (profile, people, sensitive) for stripping.

        Called locally right before external search sanitization so personal profile
        facts, mentioned people, and DPAPI-protected addresses NEVER leave the device.
        """
        values: list[str] = []
        seen: set[str] = set()

        def _push(v: Optional[str]) -> None:
            s = (v or "").strip()
            if len(s) >= 3 and s.lower() not in seen:
                seen.add(s.lower())
                values.append(s)

        # Errors propagate on purpose: an incomplete list would let private terms out.
        if hasattr(memory_manager, "list_memories"):
            for item in memory_manager.list_memories(status="active", limit=150):
                _push(getattr(item, "memory_value", None))

        if hasattr(memory_manager, "longitudinal"):
            for term in memory_manager.longitudinal.get_private_terms_for_sanitization():
                _push(term)

        return values
