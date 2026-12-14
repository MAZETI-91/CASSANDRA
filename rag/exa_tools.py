"""EXA-TOOLS-1 Structured Tool Definitions & Per-Turn Budget for Qwen3.5-4B ToolOrchestrator.

Provides policy-gated `exa_search` and `exa_get_contents` `ToolDefinition` objects
backed by CASSANDRA's single `ExaSearchProvider` instance (zero duplicate HTTP clients).

Hard invariants:
- Tool schemas expose ONLY safe, bounded parameters (`additionalProperties: false`).
- API keys are NEVER tool arguments.
- `QuerySanitizer` runs strictly inside `ExaSearchProvider` with live private terms
  fetched per call — impossible for LLM arguments to bypass.
- Per-turn call caps enforced strictly:
    * max 2 `exa_search` calls per turn
    * max 1 `exa_get_contents` call per turn
    * max 3 external Exa tool calls total per turn
- External Search OFF => zero outbound HTTP calls.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from core.tool_orchestrator import ToolDefinition
from rag.exa_provider import (
    ALLOWED_EXA_CATEGORIES,
    ALLOWED_EXA_CONTENT_MODES,
    ALLOWED_EXA_SEARCH_TYPES,
    DEFAULT_EXA_SEARCH_RESULTS,
    ExaContentsOutcome,
    ExaSearchOutcome,
    ExaSearchProvider,
    HARD_MAX_CONTENT_CHARS,
    MAX_EXA_CONTENTS_URLS,
    MAX_EXA_FRESHNESS_HOURS,
    MAX_EXA_SEARCH_RESULTS,
)

MAX_EXA_SEARCH_CALLS_PER_TURN: int = 2
MAX_EXA_CONTENTS_CALLS_PER_TURN: int = 1
MAX_EXA_TOTAL_CALLS_PER_TURN: int = 3

EXA_SEARCH_PARAMETERS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "Query pencarian publik yang bersih tanpa data pribadi pengguna.",
        },
        "search_type": {
            "type": "string",
            "enum": list(ALLOWED_EXA_SEARCH_TYPES),
            "description": "Mode pencarian Exa: auto (default), fast (latency rendah), deep-lite/deep (riset kompleks).",
        },
        "num_results": {
            "type": "integer",
            "minimum": 1,
            "maximum": MAX_EXA_SEARCH_RESULTS,
            "description": "Jumlah hasil pencarian (default 5, maksimum 10).",
        },
        "category": {
            "type": "string",
            "enum": list(ALLOWED_EXA_CATEGORIES)
            + ["research-paper", "personal-site", "financial-report"],
            "description": "Filter kategori opsional (misal: 'research paper', 'news', 'company', 'pdf').",
        },
        "include_domains": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 10,
            "description": "Daftar domain yang ingin diprioritaskan (opsional).",
        },
        "exclude_domains": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 10,
            "description": "Daftar domain yang ingin dikecualikan (opsional).",
        },
        "freshness_hours": {
            "type": "integer",
            "minimum": -1,
            "maximum": MAX_EXA_FRESHNESS_HOURS,
            "description": "Batas usia cache crawl dalam jam (0=live crawl, >0=maks umur cache, -1=cache only). Berbeda dari tanggal terbit artikel.",
        },
        "include_highlights": {
            "type": "boolean",
            "description": "Ambil highlights hemat token secara default (true).",
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}

EXA_GET_CONTENTS_PARAMETERS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "urls": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": MAX_EXA_CONTENTS_URLS,
            "description": "Daftar URL HTTPS publik yang sudah diketahui (maksimum 5 URL).",
        },
        "content_mode": {
            "type": "string",
            "enum": list(ALLOWED_EXA_CONTENT_MODES),
            "description": "'highlights' (default, hemat token) atau 'text' (bacaan lebih lengkap bila diperlukan).",
        },
        "max_age_hours": {
            "type": "integer",
            "minimum": -1,
            "maximum": MAX_EXA_FRESHNESS_HOURS,
            "description": "Batas usia cache crawl dalam jam (-1..720, 0=live crawl).",
        },
        "max_characters": {
            "type": "integer",
            "minimum": 200,
            "maximum": HARD_MAX_CONTENT_CHARS,
            "description": "Batas maksimum karakter konten per halaman (maks 4000).",
        },
    },
    "required": ["urls"],
    "additionalProperties": False,
}


@dataclass
class ExaTurnBudget:
    """Thread-safe per-turn invocation caps for Exa external tools."""

    max_search_calls: int = MAX_EXA_SEARCH_CALLS_PER_TURN
    max_contents_calls: int = MAX_EXA_CONTENTS_CALLS_PER_TURN
    max_total_calls: int = MAX_EXA_TOTAL_CALLS_PER_TURN

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self.search_calls: int = 0
        self.contents_calls: int = 0
        self.total_calls: int = 0

    def reset(self) -> None:
        with self._lock:
            self.search_calls = 0
            self.contents_calls = 0
            self.total_calls = 0

    def try_acquire(self, kind: str) -> tuple[bool, str]:
        with self._lock:
            if self.total_calls >= self.max_total_calls:
                return False, f"Batas total tool eksternal per turn tercapai ({self.max_total_calls})."
            if kind == "search":
                if self.search_calls >= self.max_search_calls:
                    return False, f"Batas exa_search per turn tercapai ({self.max_search_calls})."
                self.search_calls += 1
                self.total_calls += 1
                return True, ""
            if kind == "contents":
                if self.contents_calls >= self.max_contents_calls:
                    return False, f"Batas exa_get_contents per turn tercapai ({self.max_contents_calls})."
                self.contents_calls += 1
                self.total_calls += 1
                return True, ""
            return False, f"Unknown Exa tool kind: {kind}"

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "search_calls": self.search_calls,
                "contents_calls": self.contents_calls,
                "total_calls": self.total_calls,
                "max_search_calls": self.max_search_calls,
                "max_contents_calls": self.max_contents_calls,
                "max_total_calls": self.max_total_calls,
            }


def build_exa_tool_definitions(
    exa_provider: ExaSearchProvider,
    *,
    private_terms_supplier: Optional[Callable[[], tuple[Sequence[str], Sequence[str]]]] = None,
    turn_budget: Optional[ExaTurnBudget] = None,
    on_search_outcome: Optional[Callable[[ExaSearchOutcome], None]] = None,
    on_contents_outcome: Optional[Callable[[ExaContentsOutcome], None]] = None,
    confirmation_callback: Optional[Callable[[str, str], bool]] = None,
) -> tuple[ToolDefinition, ToolDefinition]:
    """Construct policy-gated `exa_search` and `exa_get_contents` ToolDefinitions."""

    def _get_private_terms() -> tuple[Sequence[str], Sequence[str]]:
        if private_terms_supplier is None:
            return (), ()
        try:
            return private_terms_supplier()
        except Exception:
            return (), ()

    def _resolve_permission(tool_name: str, safe_preview: str) -> bool:
        if not exa_provider.config.ask_every_time:
            return True
        if confirmation_callback is None:
            return False
        try:
            return bool(confirmation_callback(tool_name, safe_preview))
        except Exception:
            return False

    def _handle_exa_search(args: dict[str, Any]) -> dict[str, Any]:
        if turn_budget is not None:
            ok, msg = turn_budget.try_acquire("search")
            if not ok:
                return {
                    "status": "blocked",
                    "error": "turn_budget_exceeded",
                    "message": msg,
                    "results": [],
                }
        personal_vals, doc_terms = _get_private_terms()
        raw_q = str(args["query"])
        # Build privacy-sanitized preview BEFORE asking confirmation when ask_every_time is enabled
        user_confirmed = True
        if exa_provider.config.enabled and exa_provider.config.ask_every_time:
            preview = exa_provider._sanitizer.sanitize(
                raw_q,
                personal_memory_values=[*personal_vals, *doc_terms],
            ).sanitized_query
            user_confirmed = _resolve_permission("exa_search", preview or "(query web publik)")
        outcome = exa_provider.exa_search(
            raw_q,
            search_type=args.get("search_type") or "auto",
            num_results=args.get("num_results", DEFAULT_EXA_SEARCH_RESULTS),
            category=args.get("category"),
            include_domains=args.get("include_domains"),
            exclude_domains=args.get("exclude_domains"),
            freshness_hours=args.get("freshness_hours"),
            include_highlights=bool(args.get("include_highlights", True)),
            personal_memory_values=personal_vals,
            local_doc_terms=doc_terms,
            user_confirmed=user_confirmed,
        )
        if on_search_outcome is not None:
            on_search_outcome(outcome)
        return dict(outcome.normalized_payload)

    def _handle_exa_get_contents(args: dict[str, Any]) -> dict[str, Any]:
        if turn_budget is not None:
            ok, msg = turn_budget.try_acquire("contents")
            if not ok:
                return {
                    "status": "blocked",
                    "error": "turn_budget_exceeded",
                    "message": msg,
                    "pages": [],
                }
        personal_vals, _doc_terms = _get_private_terms()
        urls = [str(u) for u in (args.get("urls") or ())[:MAX_EXA_CONTENTS_URLS]]
        user_confirmed = True
        if exa_provider.config.enabled and exa_provider.config.ask_every_time:
            preview = ", ".join(urls[:3]) or "(URL web publik)"
            user_confirmed = _resolve_permission("exa_get_contents", preview)
        outcome = exa_provider.exa_get_contents(
            urls,
            content_mode=str(args.get("content_mode") or "highlights"),
            max_age_hours=args.get("max_age_hours"),
            max_characters=args.get("max_characters"),
            personal_memory_values=personal_vals,
            user_confirmed=user_confirmed,
        )
        if on_contents_outcome is not None:
            on_contents_outcome(outcome)
        return dict(outcome.normalized_payload)

    search_tool = ToolDefinition(
        name="exa_search",
        description=(
            "Mencari informasi web publik terbaru menggunakan Exa semantic search (POST /search). "
            "Hanya berjalan bila External Search diaktifkan pemilik; seluruh data pribadi otomatis disanitasi."
        ),
        parameters_schema=EXA_SEARCH_PARAMETERS_SCHEMA,
        handler=_handle_exa_search,
        read_only=True,
    )
    contents_tool = ToolDefinition(
        name="exa_get_contents",
        description=(
            "Mengambil highlights atau teks terbatasi dari URL HTTPS publik yang sudah diketahui (POST /contents, maks 5 URL). "
            "Gunakan hanya jika highlights dari exa_search belum cukup atau pengguna meminta membaca halaman spesifik."
        ),
        parameters_schema=EXA_GET_CONTENTS_PARAMETERS_SCHEMA,
        handler=_handle_exa_get_contents,
        read_only=True,
    )
    return search_tool, contents_tool
