"""M6.7 Intelligent Knowledge Domain Router, Personal-to-External Topic Derivation & Anti-Hallucination Guard.

Extends CASSANDRA's M6 Agentic Hybrid RAG architecture without replacing Personal Memory RAG.

Core invariants:
1. Two independent knowledge domains:
   - PERSONAL_MEMORY (canonical SQLite `cassandra.db`, PersonRegistry, episodes, relationships)
   - GENERAL_EXTERNAL (Exa `/search`, `/contents`, plus LOCAL_KNOWLEDGE when applicable)
2. Three retrieval modes (+ MODEL_KNOWLEDGE for timeless static definitions):
   - PERSONAL_ONLY
   - GENERAL_EXTERNAL
   - HYBRID_PERSONAL_AND_EXTERNAL
   - MODEL_KNOWLEDGE
3. Strict 4-class source attribution:
   - PERSONAL_MEMORY | LOCAL_KNOWLEDGE | EXTERNAL_WEB | MODEL_KNOWLEDGE
4. Anti-hallucination policy:
   - Time-sensitive / trend queries MUST verify recent evidence sufficiency before asserting claims.
   - Rank #1 in search results never automatically proves virality or recency.
   - Insufficient / stale / empty results trigger honest abstention instead of fabricated names,
     song titles, artists, dates, statistics, or URLs.
5. Privacy-first hybrid topic derivation:
   - Extracts ONLY general public academic/technical keywords from local personal context,
     never exporting names, universities, relationships, or raw conversation history to Exa.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Optional, Sequence


class KnowledgeRetrievalMode(str, Enum):
    """High-level knowledge routing mode for M6.7."""

    PERSONAL_ONLY = "PERSONAL_ONLY"
    GENERAL_EXTERNAL = "GENERAL_EXTERNAL"
    HYBRID_PERSONAL_AND_EXTERNAL = "HYBRID_PERSONAL_AND_EXTERNAL"
    MODEL_KNOWLEDGE = "MODEL_KNOWLEDGE"


class KnowledgeSourceClass(str, Enum):
    """Explicit 6-class source attribution taxonomy (M6.7 + P0 Memory Restoration)."""

    PERSONAL_MEMORY = "PERSONAL_MEMORY"
    PERSON_FACT = "PERSON_FACT"
    SOCIAL_MEMORY = "SOCIAL_MEMORY"
    LOCAL_KNOWLEDGE = "LOCAL_KNOWLEDGE"
    EXTERNAL_WEB = "EXTERNAL_WEB"
    MODEL_KNOWLEDGE = "MODEL_KNOWLEDGE"


@dataclass(frozen=True)
class KnowledgeIntentDecision:
    """Structured multi-signal intent and knowledge-domain classification verdict."""

    mode: KnowledgeRetrievalMode
    intent_type: str
    needs_personal_memory: bool
    needs_external_search: bool
    needs_personal_topic_derivation: bool = False
    is_time_sensitive: bool = False
    is_trend_query: bool = False
    suggested_category: Optional[str] = None
    suggested_freshness_hours: Optional[int] = None
    suggested_search_type: str = "auto"
    suggested_num_results: int = 3
    suggested_geography: Optional[str] = None
    suggested_platform: Optional[str] = None
    confidence: float = 0.85
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "intent_type": self.intent_type,
            "needs_personal_memory": self.needs_personal_memory,
            "needs_external_search": self.needs_external_search,
            "needs_personal_topic_derivation": self.needs_personal_topic_derivation,
            "is_time_sensitive": self.is_time_sensitive,
            "is_trend_query": self.is_trend_query,
            "suggested_category": self.suggested_category,
            "suggested_freshness_hours": self.suggested_freshness_hours,
            "suggested_search_type": self.suggested_search_type,
            "suggested_num_results": self.suggested_num_results,
            "suggested_geography": self.suggested_geography,
            "suggested_platform": self.suggested_platform,
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DerivedPublicTopic:
    """Privacy-safe public topic derived locally from Personal Memory for hybrid Exa search."""

    public_keywords: tuple[str, ...] = ()
    derived_query_phrase: str = ""
    personal_sources_used: tuple[str, ...] = ()
    stripped_private_count: int = 0


@dataclass(frozen=True)
class ExternalSearchPlan:
    """Structured Exa search query plan enriched with freshness/geography/platform cues."""

    query: str
    search_type: str = "auto"
    num_results: int = 3
    category: Optional[str] = None
    freshness_hours: Optional[int] = None
    derived_topic: Optional[DerivedPublicTopic] = None


@dataclass(frozen=True)
class EvidenceSufficiencyVerdict:
    """Anti-hallucination sufficiency assessment of returned external web evidence."""

    status: str  # "sufficient" | "weak_single_source" | "insufficient"
    is_sufficient: bool
    distinct_domains: int
    relevant_item_count: int
    dated_item_count: int
    stale_item_count: int
    reason: str
    prompt_instruction: str


# --- Orthogonal Domain Signal Patterns ---

_EXPLICIT_URL_RE = re.compile(r"https://[^\s\"'<>)\]]+", re.IGNORECASE)

_EXPLICIT_WEB_CMD_RE = re.compile(
    r"\b(?:cari\s+di\s+(?:web|internet|google|online|exa)|search\s+(?:the\s+)?(?:web|online)"
    r"|cek\s+(?:di\s+)?(?:web|internet|google|online)|pakai\s+exa|gunakan\s+exa|web\s+research)\b",
    re.IGNORECASE,
)

# Personal self / relationship / recall cues
_PERSONAL_SELF_RE = re.compile(
    r"\b(?:aku|akunya|saya|gue|gw|diriku|namaku|lengkap(?:ku)?|panjangku|lahirku|ultahku|umurku|usiaku"
    r"|nama\s+(?:lengkap|panjang|resmi)(?:ku|\s+(?:saya|aku))?|tanggal\s+lahir(?:ku|\s+(?:saya|aku))?|ulang\s*tahun(?:ku|\s+(?:saya|aku))?"
    r"|panggilan(?:ku)?|kuliah(?:ku)?|kampus(?:ku)?|jurusan(?:ku)?|prodi(?:ku)?"
    r"|semester(?:ku)?|magang(?:ku)?|peran(?:ku)?|pekerjaan(?:ku)?|profesi(?:ku)?|proyek(?:ku)?|projek(?:ku)?|skripsi(?:ku)?"
    r"|bidang(?:ku)?|hobi(?:ku)?|domisili(?:ku)?|asalku|alamat(?:ku)?|rutinitas(?:ku)?|kebiasaan(?:ku)?|target(?:ku)?|tujuan(?:ku)?"
    r"|keluargaku|temanku|ceritaku|pacar(?:ku)?|pasangan(?:ku)?)\b",
    re.IGNORECASE,
)
_PERSONAL_RECALL_RE = re.compile(
    r"\b(?:pernah\s+(?:aku|saya|kita)\s+(?:ceritakan|bahas|bicarakan|obrolkan|singgung)"
    r"|yang\s+(?:sedang|lagi)\s+(?:aku|saya)\s+(?:kerjakan|pelajari|jalani|ambil)"
    r"|yang\s+pernah\s+kita\s+bahas|kamu\s+(?:ingat|tau|tahu|kenal)\b"
    r"|aku\s+(?:kuliah|magang|tinggal|semester)\s+(?:di\s+mana|berapa|apa)"
    r"|tentang\s+(?:diriku|aku|saya|pacarku|pasanganku|keluargaku|proyekku|magangku))\b",
    re.IGNORECASE,
)
_PERSONAL_TOPIC_REFERENCE_RE = re.compile(
    r"\b(?:topik\s+yang\s+pernah\s+(?:kita|aku|saya)\s+(?:bahas|bicarakan|obrolkan)"
    r"|bidang\s+yang\s+(?:sedang|lagi)\s+(?:aku|saya)\s+(?:kerjakan|pelajari|tekuni)"
    r"|proyek\s+yang\s+(?:sedang|lagi)\s+(?:aku|saya)\s+kerjakan"
    r"|proyekku|projekku|magangku|skripsiku|kuliahku|jurusanku|bidangku)\b",
    re.IGNORECASE,
)
_EMOTIONAL_REFLECTIVE_RE = re.compile(
    r"\b(?:merasa\s+(?:sedih|lelah|capek|cemas|stres|kesepian|galau|bingung|takut|burnout)"
    r"|curhat|jurnal\s+harian|refleksi\s+diri|perasaanku|isi\s+hatiku|apa\s+kabar|gimana\s+harimu)\b",
    re.IGNORECASE,
)

# Time-sensitive / current general world knowledge cues
_VIRAL_TREND_CUE_RE = re.compile(
    r"\b(?:viral|trending|lagi\s+naik|booming|ngehits|hits\s+sekarang|terpopuler|populer\s+sekarang"
    r"|top\s+chart|chart\s+terbaru|paling\s+ramai|sedang\s+ramai)\b",
    re.IGNORECASE,
)
_MUSIC_ENTERTAINMENT_RE = re.compile(
    r"\b(?:lagu|musik|song|songs|music|track|penyanyi|artis|band|album|spotify|billboard|tiktok\s+sound"
    r"|sound\s+tiktok|film|movie|series|drakor|anime|game)\b",
    re.IGNORECASE,
)
_CURRENT_PUBLIC_FIGURE_RE = re.compile(
    r"\b(?:siapa|who\s+is|who's)\b.{0,45}\b(?:presiden|wakil\s+presiden|menteri|gubernur|walikota|bupati"
    r"|perdana\s+menteri|prime\s+minister|president|ceo|ketua\s+umum|paus|pope|juara|pemenang|pelatih)\b",
    re.IGNORECASE,
)
_CURRENT_NEWS_EVENT_RE = re.compile(
    r"\b(?:berita|news|headline|isu\s+terkini|kabar\s+terbaru|peristiwa\s+terbaru|kejadian\s+terbaru"
    r"|breaking\s+news|perkembangan\s+(?:terbaru|terkini|dunia))\b",
    re.IGNORECASE,
)
_TECH_AI_SCIENCE_RE = re.compile(
    r"\b(?:ai|kecerdasan\s+buatan|artificial\s+intelligence|llm|model\s+ai|qwen|llama\.cpp|openai|gemini"
    r"|claude|rag|retrieval[- ]augmented|machine\s+learning|deep\s+learning|python|rust|cuda|gpu|nvidia"
    r"|teknologi|tech|framework|library|software|sains|science|komputasi|algoritma)\b",
    re.IGNORECASE,
)
_RECENCY_TEMPORAL_RE = re.compile(
    r"\b(?:terbaru|terkini|sekarang|saat\s+ini|hari\s+ini|minggu\s+ini|pekan\s+ini|bulan\s+ini|tahun\s+ini"
    r"|belakangan\s+ini|baru[- ]baru\s+ini|latest|current|currently|recent|recently|today|this\s+week"
    r"|now|2025|2026|2027|rilis\s+baru|update\s+terbaru|versi\s+terbaru|perkembangan\s+terbaru)\b",
    re.IGNORECASE,
)
_RESEARCH_PAPER_RE = re.compile(
    r"\b(?:penelitian|riset|paper|jurnal\s+ilmiah|studi\s+ilmiah|arxiv|preprint|research\s+paper"
    r"|literatur\s+ilmiah|survei\s+ilmiah|publikasi\s+ilmiah)\b",
    re.IGNORECASE,
)
_LIVE_MARKET_WEATHER_RE = re.compile(
    r"\b(?:cuaca\s+(?:hari\s+ini|besok|sekarang|di\s+\w+|\w+\s+hari\s+ini)"
    r"|harga\s+(?:emas|bitcoin|btc|ethereum|eth|saham|bbm|minyak|bensin|komoditas)"
    r"|kurs\s+(?:dolar|dollar|usd|rupiah|idr|euro|yen)"
    r"|skor\s+(?:pertandingan|bola|timnas|liga))\b",
    re.IGNORECASE,
)
_STATIC_DEFINITION_RE = re.compile(
    r"^\s*(?:apa\s+itu|apa\s+yang\s+dimaksud\s+dengan|jelaskan(?:\s+secara\s+singkat)?\s+(?:apa\s+itu|konsep|tentang|perbedaan)"
    r"|pengertian|definisi|bedanya|perbedaan\s+antara|bagaimana\s+cara\s+kerja|what\s+is|explain\s+(?:what|how))\b",
    re.IGNORECASE,
)
_HYBRID_BRIDGE_RE = re.compile(
    r"\b(?:hubungan(?:nya)?|kaitan(?:nya)?|relevan(?:si)?(?:nya)?|cocok(?:nya)?|manfaat(?:nya)?|penerapan(?:nya)?"
    r"|implementasi(?:nya)?|integrasi(?:nya)?|pengaruh(?:nya)?|dampak(?:nya)?)\b",
    re.IGNORECASE,
)
_PLATFORM_HINTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("TikTok", re.compile(r"\btiktok\b", re.IGNORECASE)),
    ("Spotify", re.compile(r"\bspotify\b", re.IGNORECASE)),
    ("YouTube", re.compile(r"\byoutube\b", re.IGNORECASE)),
    ("Billboard", re.compile(r"\bbillboard\b", re.IGNORECASE)),
    ("Instagram", re.compile(r"\b(?:instagram|reels)\b", re.IGNORECASE)),
)
_GEOGRAPHY_HINTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Indonesia", re.compile(r"\b(?:indonesia|indo|jakarta|semarang|bandung|surabaya|nusantara)\b", re.IGNORECASE)),
    ("Global", re.compile(r"\b(?:global|dunia|worldwide|internasional|international)\b", re.IGNORECASE)),
    ("US", re.compile(r"\b(?:amerika|usa|united\s+states|billboard\s+hot\s+100)\b", re.IGNORECASE)),
    ("Korea", re.compile(r"\b(?:korea|k-?pop|kpop)\b", re.IGNORECASE)),
    ("Japan", re.compile(r"\b(?:jepang|japan|j-?pop|jpop)\b", re.IGNORECASE)),
)
_INDONESIAN_LANG_RE = re.compile(
    r"\b(?:apa|siapa|yang|lagi|sekarang|terbaru|hari\s+ini|di|dan|untuk|tentang|cari|carikan|lagu|musik|berita)\b",
    re.IGNORECASE,
)
_TODAY_CUE_RE = re.compile(r"\b(?:hari\s+ini|today|breaking|saat\s+ini\s+juga|live)\b", re.IGNORECASE)
_WEEK_CUE_RE = re.compile(r"\b(?:minggu\s+ini|pekan\s+ini|this\s+week|viral|trending|lagi\s+naik|booming)\b", re.IGNORECASE)

# Safe public academic/technical keywords allowed for Personal-to-External topic derivation
_PUBLIC_DOMAIN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Retrieval-Augmented Generation", re.compile(r"\b(?:rag|retrieval[- ]augmented|hybrid\s+rag)\b", re.IGNORECASE)),
    ("Large Language Models", re.compile(r"\b(?:llm|qwen|llama\.cpp|transformer|ai\s+companion|chatbot|agentic)\b", re.IGNORECASE)),
    ("Computer Science", re.compile(r"\b(?:teknik\s+informatika|ilmu\s+komputer|informatika|computer\s+science)\b", re.IGNORECASE)),
    ("Software Engineering", re.compile(r"\b(?:coding|koding|programming|pemrograman|software\s+engineering|asisten\s+mengajar|aplikasi|web\s+development)\b", re.IGNORECASE)),
    ("Machine Learning", re.compile(r"\b(?:machine\s+learning|deep\s+learning|artificial\s+intelligence|kecerdasan\s+buatan|neural\s+network)\b", re.IGNORECASE)),
    ("Public Health", re.compile(r"\b(?:kesehatan\s+masyarakat|public\s+health|epidemiologi)\b", re.IGNORECASE)),
    ("Data Science", re.compile(r"\b(?:data\s+science|database|sqlite|vector\s+search|embedding|fts5)\b", re.IGNORECASE)),
    ("Rust Systems Programming", re.compile(r"\b(?:rust|pyo3|systems\s+programming|native\s+extension)\b", re.IGNORECASE)),
)

# Relevance tokens for trend/viral music sufficiency verification
_MUSIC_EVIDENCE_RE = re.compile(
    r"\b(?:lagu|musik|song|songs|music|track|chart|spotify|tiktok|billboard|viral|trending"
    r"|penyanyi|singer|artist|artis|album|single|lyrics|lirik|top\s+\d+|hits|playlist)\b",
    re.IGNORECASE,
)


def _detect_known_person_mention(text: str, known_person_names: Sequence[str]) -> Optional[str]:
    low = text.lower()
    for name in known_person_names:
        clean = (name or "").strip()
        if len(clean) >= 2 and re.search(rf"\b{re.escape(clean.lower())}\b", low):
            return clean
    return None


def classify_knowledge_domain(
    user_message: str,
    *,
    known_person_names: Sequence[str] = (),
    has_history: bool = False,
) -> KnowledgeIntentDecision:
    """Classify a user query into PERSONAL_ONLY, GENERAL_EXTERNAL, HYBRID_PERSONAL_AND_EXTERNAL, or MODEL_KNOWLEDGE."""
    text = (user_message or "").strip()
    if not text:
        return KnowledgeIntentDecision(
            mode=KnowledgeRetrievalMode.PERSONAL_ONLY,
            intent_type="empty",
            needs_personal_memory=False,
            needs_external_search=False,
            reason="empty_message",
        )

    has_url = bool(_EXPLICIT_URL_RE.search(text))
    explicit_web = bool(_EXPLICIT_WEB_CMD_RE.search(text))
    known_person = _detect_known_person_mention(text, known_person_names)
    has_personal_self = bool(_PERSONAL_SELF_RE.search(text)) or bool(known_person)
    has_personal_recall = bool(_PERSONAL_RECALL_RE.search(text))
    has_personal_topic_ref = bool(_PERSONAL_TOPIC_REFERENCE_RE.search(text))
    is_emotional = bool(_EMOTIONAL_REFLECTIVE_RE.search(text))

    has_viral_trend = bool(_VIRAL_TREND_CUE_RE.search(text))
    has_music_ent = bool(_MUSIC_ENTERTAINMENT_RE.search(text))
    has_public_figure = bool(_CURRENT_PUBLIC_FIGURE_RE.search(text)) and not known_person
    has_news = bool(_CURRENT_NEWS_EVENT_RE.search(text))
    has_tech_ai = bool(_TECH_AI_SCIENCE_RE.search(text))
    has_recency = bool(_RECENCY_TEMPORAL_RE.search(text))
    has_research = bool(_RESEARCH_PAPER_RE.search(text))
    has_live_market = bool(_LIVE_MARKET_WEATHER_RE.search(text))
    is_static_def = bool(_STATIC_DEFINITION_RE.search(text))
    has_hybrid_bridge = bool(_HYBRID_BRIDGE_RE.search(text))

    # Extract optional geography & platform signals
    platform: Optional[str] = None
    for pname, ppat in _PLATFORM_HINTS:
        if ppat.search(text):
            platform = pname
            break
    geography: Optional[str] = None
    for gname, gpat in _GEOGRAPHY_HINTS:
        if gpat.search(text):
            geography = gname
            break
    if geography is None and _INDONESIAN_LANG_RE.search(text):
        geography = "Indonesia"

    # 1. Explicit HTTPS URL -> GENERAL_EXTERNAL (or HYBRID if also tying to personal project)
    if has_url:
        is_hybrid = has_personal_topic_ref or (has_personal_self and has_hybrid_bridge)
        return KnowledgeIntentDecision(
            mode=(
                KnowledgeRetrievalMode.HYBRID_PERSONAL_AND_EXTERNAL
                if is_hybrid
                else KnowledgeRetrievalMode.GENERAL_EXTERNAL
            ),
            intent_type="explicit_url",
            needs_personal_memory=is_hybrid,
            needs_external_search=True,
            is_time_sensitive=bool(_TODAY_CUE_RE.search(text)),
            suggested_freshness_hours=24 if _TODAY_CUE_RE.search(text) else None,
            confidence=0.98,
            reason="explicit_https_url_detected",
        )

    # 2. Pure personal recall / known person lookup / emotional chat (unless explicit web/research/recency hybrid)
    external_signal = bool(
        explicit_web
        or has_viral_trend
        or has_public_figure
        or has_news
        or has_live_market
        or (has_research and (has_recency or re.search(r"\b(?:cari|carikan|temukan|find|search)\b", text, re.IGNORECASE)))
        or (has_tech_ai and has_recency)
    )

    if is_emotional and not external_signal:
        return KnowledgeIntentDecision(
            mode=KnowledgeRetrievalMode.PERSONAL_ONLY,
            intent_type="emotional_reflective",
            needs_personal_memory=True,
            needs_external_search=False,
            confidence=0.95,
            reason="emotional_or_reflective_conversation_personal_only",
        )

    # 3. HYBRID: Personal project/topic reference combined with external research / concept bridge
    # Examples:
    # - "Apa hubungannya RAG dengan proyekku?"
    # - "Cari penelitian terbaru tentang topik yang pernah kita bahas."
    # - "Carikan penelitian terbaru tentang bidang yang sedang aku kerjakan."
    # - "Cari info terbaru tentang llama.cpp untuk proyek Aris di UDINUS."
    if has_personal_topic_ref and (external_signal or has_hybrid_bridge or has_tech_ai or has_research):
        needs_derivation = bool(
            (has_research or external_signal)
            and not has_tech_ai
            and not has_news
            and not has_music_ent
            and not has_live_market
        )
        # If user asks "Apa hubungannya RAG dengan proyekku?" (personal + general tech concept, no recency/search cmd),
        # treat as HYBRID_PERSONAL_AND_EXTERNAL with needs_external_search=True ONLY if recency/research/web cue exists
        # OR allow optional verification when Exa is enabled. For pure conceptual bridge without recency, Exa is still
        # useful when enabled if user asks about a technical topic linked to their project.
        wants_ext = bool(external_signal or has_research or (has_tech_ai and has_hybrid_bridge))
        cat = "research paper" if has_research else ("news" if has_news else None)
        fresh = 24 if _TODAY_CUE_RE.search(text) else (168 if _WEEK_CUE_RE.search(text) else (720 if has_recency else None))
        return KnowledgeIntentDecision(
            mode=KnowledgeRetrievalMode.HYBRID_PERSONAL_AND_EXTERNAL,
            intent_type="hybrid_personal_research" if (has_research or needs_derivation) else "hybrid_personal_concept",
            needs_personal_memory=True,
            needs_external_search=wants_ext,
            needs_personal_topic_derivation=needs_derivation,
            is_time_sensitive=bool(has_recency or has_news or has_viral_trend),
            suggested_category=cat,
            suggested_freshness_hours=fresh,
            suggested_num_results=4 if has_research else 3,
            suggested_geography=geography,
            confidence=0.92,
            reason="personal_project_or_topic_combined_with_general_external_domain",
        )

    if has_personal_self and external_signal and not (has_viral_trend or has_public_figure):
        # e.g., "Cari info terbaru tentang Qwen3.5 untuk proyek Aris di UDINUS"
        needs_derivation = bool(has_personal_recall and not has_tech_ai and not has_news and not has_live_market)
        cat = "research paper" if has_research else ("news" if has_news else None)
        fresh = 24 if _TODAY_CUE_RE.search(text) else (168 if _WEEK_CUE_RE.search(text) else (720 if has_recency else None))
        return KnowledgeIntentDecision(
            mode=KnowledgeRetrievalMode.HYBRID_PERSONAL_AND_EXTERNAL,
            intent_type="hybrid_personal_external",
            needs_personal_memory=True,
            needs_external_search=True,
            needs_personal_topic_derivation=needs_derivation,
            is_time_sensitive=bool(has_recency or has_news),
            suggested_category=cat,
            suggested_freshness_hours=fresh,
            suggested_num_results=3,
            suggested_geography=geography,
            confidence=0.90,
            reason="personal_context_present_alongside_external_lookup",
        )

    # 4. PERSONAL_ONLY: Direct personal recall or known person inquiry without external need
    if (has_personal_recall or known_person or has_personal_self) and not external_signal:
        return KnowledgeIntentDecision(
            mode=KnowledgeRetrievalMode.PERSONAL_ONLY,
            intent_type="personal_person_recall" if known_person else "personal_owner_recall",
            needs_personal_memory=True,
            needs_external_search=False,
            confidence=0.95,
            reason="personal_memory_domain_without_external_requirement",
        )

    # 5. GENERAL_EXTERNAL — Viral / Trending Music & Culture (Section 3 special focus!)
    if has_viral_trend and (has_music_ent or re.search(r"\b(?:sekarang|hari\s+ini|saat\s+ini|terbaru|lagi)\b", text, re.IGNORECASE)):
        return KnowledgeIntentDecision(
            mode=KnowledgeRetrievalMode.GENERAL_EXTERNAL,
            intent_type="viral_music_trend" if has_music_ent else "current_trend",
            needs_personal_memory=False,
            needs_external_search=True,
            is_time_sensitive=True,
            is_trend_query=True,
            suggested_category=None,
            suggested_freshness_hours=168,
            suggested_search_type="auto",
            suggested_num_results=5,  # Cross-check multiple sources for trend verification
            suggested_geography=geography,
            suggested_platform=platform,
            confidence=0.95,
            reason="time_sensitive_viral_or_trend_query",
        )

    # 6. GENERAL_EXTERNAL — Current Public Office Holders / Public Figures
    if has_public_figure and (has_recency or re.search(r"\b(?:indonesia|amerika|as|inggris|jepang|rusia|china|prancis|jerman|openai|google|apple|tesla|microsoft)\b", text, re.IGNORECASE)):
        return KnowledgeIntentDecision(
            mode=KnowledgeRetrievalMode.GENERAL_EXTERNAL,
            intent_type="current_public_figure",
            needs_personal_memory=False,
            needs_external_search=True,
            is_time_sensitive=True,
            suggested_freshness_hours=720,
            suggested_num_results=3,
            suggested_geography=geography,
            confidence=0.93,
            reason="current_public_office_holder_or_figure",
        )

    # 7. GENERAL_EXTERNAL — Recent Technology / AI Developments / Scientific Research
    if has_research and (has_recency or explicit_web or re.search(r"\b(?:cari|carikan|referensi|temukan|terbaru)\b", text, re.IGNORECASE)):
        return KnowledgeIntentDecision(
            mode=KnowledgeRetrievalMode.GENERAL_EXTERNAL,
            intent_type="scientific_research",
            needs_personal_memory=False,
            needs_external_search=True,
            is_time_sensitive=bool(has_recency),
            suggested_category="research paper",
            suggested_freshness_hours=720 if has_recency else None,
            suggested_num_results=4,
            suggested_geography=geography,
            confidence=0.92,
            reason="scientific_research_lookup",
        )

    if has_tech_ai and has_recency and not re.search(r"\b(?:berita|news|headline)\b", text, re.IGNORECASE):
        return KnowledgeIntentDecision(
            mode=KnowledgeRetrievalMode.GENERAL_EXTERNAL,
            intent_type="recent_tech_ai",
            needs_personal_memory=False,
            needs_external_search=True,
            is_time_sensitive=True,
            suggested_freshness_hours=168 if _WEEK_CUE_RE.search(text) else 720,
            suggested_num_results=4,
            suggested_geography=geography,
            confidence=0.91,
            reason="recent_technology_or_ai_development",
        )

    # 8. GENERAL_EXTERNAL — Current News & Live Events / Market / Weather
    if has_news or has_live_market:
        return KnowledgeIntentDecision(
            mode=KnowledgeRetrievalMode.GENERAL_EXTERNAL,
            intent_type="live_market_weather" if has_live_market else "current_news",
            needs_personal_memory=False,
            needs_external_search=True,
            is_time_sensitive=True,
            suggested_category="news" if has_news else None,
            suggested_freshness_hours=24 if _TODAY_CUE_RE.search(text) else 168,
            suggested_num_results=4,
            suggested_geography=geography,
            confidence=0.93,
            reason="current_news_or_live_world_fact",
        )

    if explicit_web:
        return KnowledgeIntentDecision(
            mode=KnowledgeRetrievalMode.GENERAL_EXTERNAL,
            intent_type="explicit_web_lookup",
            needs_personal_memory=False,
            needs_external_search=True,
            is_time_sensitive=bool(has_recency),
            suggested_freshness_hours=24 if _TODAY_CUE_RE.search(text) else (168 if _WEEK_CUE_RE.search(text) else None),
            suggested_num_results=4,
            suggested_geography=geography,
            confidence=0.95,
            reason="explicit_user_web_search_request",
        )

    # 9. MODEL_KNOWLEDGE — Static Educational / Definitional Questions (e.g., "Apa itu machine learning?")
    if is_static_def and not has_recency and not has_personal_self:
        return KnowledgeIntentDecision(
            mode=KnowledgeRetrievalMode.MODEL_KNOWLEDGE,
            intent_type="static_concept",
            needs_personal_memory=False,
            needs_external_search=False,
            is_time_sensitive=False,
            confidence=0.90,
            reason="timeless_educational_concept_model_knowledge",
        )

    # 10. Default fallback: ordinary casual/conversational turn (personal memory remains eligible!)
    return KnowledgeIntentDecision(
        mode=KnowledgeRetrievalMode.PERSONAL_ONLY,
        intent_type="casual_or_general_chat",
        needs_personal_memory=has_personal_self or has_history,
        needs_external_search=False,
        confidence=0.70,
        reason="default_conversational_local_mode",
    )


def derive_public_topic_from_personal_context(
    user_message: str,
    *,
    personal_memories: Sequence[Any] = (),
    recent_threads: Sequence[Any] = (),
    recent_episodes: Sequence[Any] = (),
    history: Optional[Sequence[dict[str, Any]]] = None,
    private_terms: Sequence[str] = (),
) -> DerivedPublicTopic:
    """Derive a strictly depersonalized public domain/topic locally from Personal Memory.

    NEVER exports personal names, institutions, relationships, or raw conversation history.
    Only matches safe public academic/technical domains for constructing an Exa query.
    """
    local_corpus_parts: list[str] = []
    sources_used: list[str] = []

    # 1. Inspect recent user/assistant conversation history topics first (for "topik yang pernah kita bahas")
    if history:
        for turn in list(history)[-6:]:
            content = str(turn.get("content") or "").strip()
            if content:
                local_corpus_parts.append(content)
                if "recent_conversation_topic" not in sources_used:
                    sources_used.append("recent_conversation_topic")

    # 2. Inspect active threads & episodes locally
    for th in recent_threads:
        title = str(getattr(th, "title", "") or getattr(th, "topic", "") or "").strip()
        summary = str(getattr(th, "summary", "") or "").strip()
        if title or summary:
            local_corpus_parts.append(f"{title} {summary}")
            if "memory_threads" not in sources_used:
                sources_used.append("memory_threads")

    for ep in recent_episodes:
        topic = str(getattr(ep, "topic", "") or "").strip()
        summary = str(getattr(ep, "summary", "") or "").strip()
        if topic or summary:
            local_corpus_parts.append(f"{topic} {summary}")
            if "memory_episodes" not in sources_used:
                sources_used.append("memory_episodes")

    # 3. Inspect owner's education/experience/project memory items locally
    for item in personal_memories:
        mkey = str(getattr(item, "memory_key", "") or "").lower()
        mval = str(getattr(item, "memory_value", "") or "").strip()
        if not mval:
            continue
        if any(
            k in mkey
            for k in (
                "education.major",
                "experience.",
                "project",
                "interest",
                "goal",
                "research",
                "work",
                "topic",
            )
        ):
            local_corpus_parts.append(mval)
            if mkey not in sources_used:
                sources_used.append(mkey)

    combined_local = " \n ".join(local_corpus_parts)

    # Match ONLY safe, general public academic/technical keywords
    matched_topics: list[str] = []
    for label, pat in _PUBLIC_DOMAIN_PATTERNS:
        if pat.search(combined_local) and label not in matched_topics:
            matched_topics.append(label)
        if len(matched_topics) >= 2:
            break

    # Scrub any accidentally matched private token just in case
    stripped_cnt = 0
    safe_keywords: list[str] = []
    priv_low = [p.strip().lower() for p in private_terms if p and len(p.strip()) >= 3]
    for kw in matched_topics:
        cleaned_kw = kw
        for pv in priv_low:
            if pv in cleaned_kw.lower():
                cleaned_kw = re.sub(re.escape(pv), "", cleaned_kw, flags=re.IGNORECASE).strip()
                stripped_cnt += 1
        cleaned_kw = re.sub(r"\s+", " ", cleaned_kw).strip(" -/()")
        cleaned_kw = re.sub(r"^(?:dan|and)\s+|\s+(?:dan|and)$", "", cleaned_kw, flags=re.IGNORECASE).strip()
        if len(cleaned_kw) >= 3:
            safe_keywords.append(cleaned_kw)

    if not safe_keywords:
        return DerivedPublicTopic(
            public_keywords=(),
            derived_query_phrase="",
            personal_sources_used=tuple(sources_used[:4]),
            stripped_private_count=stripped_cnt,
        )

    prefix = (
        "penelitian terbaru"
        if _RESEARCH_PAPER_RE.search(user_message)
        else ("perkembangan terbaru" if _RECENCY_TEMPORAL_RE.search(user_message) else "informasi terbaru")
    )
    phrase = f"{prefix} {' '.join(safe_keywords[:2])}".strip()
    return DerivedPublicTopic(
        public_keywords=tuple(safe_keywords[:2]),
        derived_query_phrase=phrase,
        personal_sources_used=tuple(sources_used[:4]),
        stripped_private_count=stripped_cnt,
    )


def build_external_search_plan(
    user_message: str,
    decision: KnowledgeIntentDecision,
    *,
    derived_topic: Optional[DerivedPublicTopic] = None,
    max_results_cap: int = 5,
) -> ExternalSearchPlan:
    """Build a clean, focused public Exa search plan for the classified intent."""
    query = (user_message or "").strip()

    if derived_topic is not None and derived_topic.derived_query_phrase:
        query = derived_topic.derived_query_phrase
    elif decision.intent_type == "viral_music_trend":
        parts = ["lagu musik viral trending terbaru"]
        if decision.suggested_geography:
            parts.append(decision.suggested_geography)
        if decision.suggested_platform:
            parts.append(decision.suggested_platform)
        else:
            parts.append("TikTok Spotify chart")
        query = " ".join(parts)
    elif decision.intent_type == "current_trend":
        parts = [query]
        if decision.suggested_geography and decision.suggested_geography.lower() not in query.lower():
            parts.append(decision.suggested_geography)
        query = " ".join(parts)

    num_res = max(1, min(max_results_cap, int(decision.suggested_num_results)))
    return ExternalSearchPlan(
        query=query,
        search_type=decision.suggested_search_type,
        num_results=num_res,
        category=decision.suggested_category,
        freshness_hours=decision.suggested_freshness_hours,
        derived_topic=derived_topic,
    )


def _parse_iso_date(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        m = re.match(r"(\d{4})-(\d{2})-(\d{2})", s)
        if m:
            try:
                return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=timezone.utc)
            except Exception:
                return None
        return None


def evaluate_external_evidence_sufficiency(
    decision: KnowledgeIntentDecision,
    items: Sequence[Any],
    *,
    now_utc: Optional[datetime] = None,
) -> EvidenceSufficiencyVerdict:
    """Verify whether Exa results provide sufficient, recent, grounded evidence (M6.7 Section 3).

    Prevents hallucinated song titles, artists, dates, events, or treating search rank #1
    as automatic proof of virality.
    """
    now = now_utc or datetime.now(timezone.utc)
    usable = [
        it
        for it in items
        if (getattr(it, "title", "") or "").strip()
        and len((getattr(it, "content", "") or "").strip()) >= 25
    ]
    domains = {str(getattr(it, "domain", "") or "").strip().lower() for it in usable if getattr(it, "domain", "")}
    dated_items = 0
    stale_items = 0
    # Stale threshold: > 365 days for viral trends, > 540 days for breaking/recent news
    stale_days = 365 if decision.is_trend_query else 540
    for it in usable:
        dt = _parse_iso_date(getattr(it, "published_at", None))
        if dt is not None:
            dated_items += 1
            if (now - dt) > timedelta(days=stale_days):
                stale_items += 1

    if not usable:
        abstention = (
            "ATURAN ANTI-HALUSINASI KETAT (BUKTI EKSTERNAL TIDAK CUKUP): "
            "Hasil pencarian Exa tidak memuat bukti terbaru yang cukup kuat. "
            "DILARANG KERAS mengarang judul lagu, nama artis, tokoh, tanggal, statistik, atau URL. "
        )
        if decision.intent_type == "viral_music_trend":
            abstention += (
                "Sampaikan dengan jujur: 'Aku belum menemukan sumber terbaru yang cukup kuat untuk "
                "memastikan lagu yang sedang viral.' lalu tawarkan klarifikasi platform (TikTok/Spotify) "
                "atau wilayah jika pengguna mau."
            )
        else:
            abstention += (
                "Sampaikan secara jujur bahwa sumber terbaru yang kredibel belum ditemukan, "
                "dan tanyakan klarifikasi bila pertanyaan masih ambigu."
            )
        return EvidenceSufficiencyVerdict(
            status="insufficient",
            is_sufficient=False,
            distinct_domains=0,
            relevant_item_count=0,
            dated_item_count=0,
            stale_item_count=0,
            reason="no_usable_external_items",
            prompt_instruction=abstention,
        )

    # For viral music trend queries, verify results actually talk about music/songs/charts/trends
    relevant_count = len(usable)
    if decision.intent_type == "viral_music_trend":
        music_hits = [
            it
            for it in usable
            if _MUSIC_EVIDENCE_RE.search(f"{getattr(it, 'title', '')} {getattr(it, 'content', '')}")
        ]
        relevant_count = len(music_hits)
        if relevant_count == 0:
            return EvidenceSufficiencyVerdict(
                status="insufficient",
                is_sufficient=False,
                distinct_domains=len(domains),
                relevant_item_count=0,
                dated_item_count=dated_items,
                stale_item_count=stale_items,
                reason="no_relevant_music_trend_evidence",
                prompt_instruction=(
                    "ATURAN ANTI-HALUSINASI KETAT (BUKTI TREN MUSIK TIDAK RELEVAN): "
                    "Hasil web yang kembali tidak memuat bukti lagu/chart viral yang relevan. "
                    "DILARANG KERAS mengarang judul lagu atau nama artis. Sampaikan jujur: "
                    "'Aku belum menemukan sumber terbaru yang cukup kuat untuk memastikan lagu yang sedang viral.'"
                ),
            )

    # If ALL dated items are stale for a viral trend query, refuse to present old songs as currently viral!
    if decision.is_trend_query and dated_items > 0 and stale_items == dated_items:
        return EvidenceSufficiencyVerdict(
            status="insufficient",
            is_sufficient=False,
            distinct_domains=len(domains),
            relevant_item_count=relevant_count,
            dated_item_count=dated_items,
            stale_item_count=stale_items,
            reason="stale_trend_evidence_only",
            prompt_instruction=(
                "ATURAN ANTI-HALUSINASI KETAT (BUKTI SUDAH USANG): "
                "Seluruh sumber yang ditemukan bertanggal lama sehingga tidak valid untuk memastikan tren SAAT INI. "
                "DILARANG menyebut lagu lama sebagai viral sekarang atau mengarang lagu baru. "
                "Sampaikan jujur bahwa sumber terbaru yang cukup kuat belum ditemukan."
            ),
        )

    if decision.is_trend_query and len(domains) < 2:
        return EvidenceSufficiencyVerdict(
            status="weak_single_source",
            is_sufficient=True,
            distinct_domains=len(domains),
            relevant_item_count=relevant_count,
            dated_item_count=dated_items,
            stale_item_count=stale_items,
            reason="single_domain_trend_evidence",
            prompt_instruction=(
                "ATURAN ANTI-HALUSINASI (TREN — SUMBER TUNGGAL): "
                "Sebutkan HANYA judul lagu, artis, sumber, dan tanggal terbit yang TERTULIS EKSPLISIT "
                "pada bukti [SUMBER: EXTERNAL_WEB] di atas. Karena hanya berasal dari 1 sumber, sampaikan "
                "bahwa ini baru indikasi dari satu sumber (bukan kepastian tren menyeluruh). "
                "Urutan #1 pencarian tidak otomatis membuktikan viral. DILARANG mengarang detail yang tidak ada."
            ),
        )

    if decision.is_trend_query:
        return EvidenceSufficiencyVerdict(
            status="sufficient",
            is_sufficient=True,
            distinct_domains=len(domains),
            relevant_item_count=relevant_count,
            dated_item_count=dated_items,
            stale_item_count=stale_items,
            reason="multi_source_trend_evidence",
            prompt_instruction=(
                "ATURAN ANTI-HALUSINASI (TREN TERVERIFIKASI): "
                "Rangkum HANYA judul lagu, artis, platform/sumber, dan tanggal terbit yang TERTULIS EKSPLISIT "
                "di bukti [SUMBER: EXTERNAL_WEB]. Bedakan fakta terkonfirmasi dari indikasi tren; "
                "jangan menganggap hasil #1 otomatis paling viral dan JANGAN mengarang lagu/artis/tanggal yang tidak ada di bukti."
            ),
        )

    return EvidenceSufficiencyVerdict(
        status="sufficient",
        is_sufficient=True,
        distinct_domains=len(domains),
        relevant_item_count=relevant_count,
        dated_item_count=dated_items,
        stale_item_count=stale_items,
        reason="sufficient_external_evidence",
        prompt_instruction=(
            "ATURAN ANTI-HALUSINASI & ATRIBUSI SUMBER (EXTERNAL_WEB): "
            "Jawab berdasarkan bukti faktual pada blok [SUMBER: EXTERNAL_WEB] di atas secara proporsional "
            "(ringkas untuk fakta sederhana, terstruktur untuk riset mendalam). "
            "JANGAN mengarang nama, judul, angka, tanggal terbit, atau URL. Bedakan tanggal terbit "
            "(published_date) dari waktu pengambilan (retrieved_at), dan bedakan fakta terkonfirmasi dari informasi belum pasti."
        ),
    )
