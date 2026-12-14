"""Hybrid Personal Memory Retrieval Backend (FTS5 + Rust/PyO3 + Vector + RRF) (M6.2).

Architectural invariants:
- `data/cassandra.db` remains the sole authoritative personal-memory system of record.
- `data/rag_index.db` supplies derived semantic vector hits (`domain="personal_memory"`,
  `profile_id`-partitioned) embedded by `EmbeddingGemma-300M Q8_0`.
- EVERY vector hit MUST be revalidated live against `data/cassandra.db` via
  `revalidate_personal_candidates()` before fusion — deleted, archived, superseded,
  expired, or cross-profile entries are immediately rejected and optionally pruned.
- Lexical (SQLite FTS5 + Rust/PyO3) and semantic vector rankings are combined via
  Reciprocal Rank Fusion (`k=60`), while preserving exact structured attribute boosts.
- Strict Stage 2 guards (`SubjectScope` isolation, attribute-aware filtering, sensitive
  memory filtering, speaker vs subject separation) remain 100% enforced downstream in
  `MemoryRetriever`.
- Graceful fallback: if the embedding engine hits RAM guard or is unavailable, retrieval
  automatically degrades to FTS5 + Rust/PyO3 without raising errors.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

from continual_learning.memory.memory_manager import MemoryItem, MemoryManager
from continual_learning.memory.memory_retriever import SQLiteFTS5RetrievalBackend
from core.rust_memory_backend import RustMemoryScoringBackend
from rag.embedding_client import EmbeddingBackend, EmbeddingError, EmbeddingMemoryGuardError
from rag.rrf import reciprocal_rank_fusion
from rag.vector_store import RagIndexStore, RevalidatedPersonalCandidate, revalidate_personal_candidates

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HybridRetrievalStats:
    """Observable telemetry for one Stage 1 hybrid personal memory retrieval pass."""

    used_fts5: bool = False
    used_vector: bool = False
    used_rrf: bool = False
    fts_candidate_count: int = 0
    vector_raw_hits: int = 0
    vector_revalidated_count: int = 0
    vector_dropped_stale_count: int = 0
    vector_pruned_count: int = 0
    fallback_reason: Optional[str] = None
    embedding_model_id: Optional[str] = None
    vector_backend: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "used_fts5": self.used_fts5,
            "used_vector": self.used_vector,
            "used_rrf": self.used_rrf,
            "fts_candidate_count": self.fts_candidate_count,
            "vector_raw_hits": self.vector_raw_hits,
            "vector_revalidated_count": self.vector_revalidated_count,
            "vector_dropped_stale_count": self.vector_dropped_stale_count,
            "vector_pruned_count": self.vector_pruned_count,
            "fallback_reason": self.fallback_reason,
            "embedding_model_id": self.embedding_model_id,
            "vector_backend": self.vector_backend,
        }


class HybridPersonalMemoryBackend:
    """Combines SQLite FTS5 + Rust/PyO3 lexical retrieval with sqlite-vec semantic search via RRF."""

    def __init__(
        self,
        manager: MemoryManager,
        *,
        rag_store: Optional[RagIndexStore] = None,
        embedding_backend: Optional[EmbeddingBackend] = None,
        lexical_backend: Optional[SQLiteFTS5RetrievalBackend] = None,
        scoring_backend: Optional[RustMemoryScoringBackend] = None,
        force_fts_fallback: bool = False,
        rrf_k: int = 60,
        lexical_weight: float = 1.15,
        vector_weight: float = 1.0,
        min_vector_similarity: float = 0.30,
        prune_stale_vectors: bool = True,
    ) -> None:
        self._manager = manager
        self._rag_store = rag_store
        self._embedding = embedding_backend
        self._lexical = lexical_backend or SQLiteFTS5RetrievalBackend(
            manager,
            force_fallback=force_fts_fallback,
            scoring_backend=scoring_backend,
        )
        self._rrf_k = max(1, int(rrf_k))
        self._lexical_weight = max(0.1, float(lexical_weight))
        self._vector_weight = max(0.1, float(vector_weight))
        self._min_vector_similarity = float(min_vector_similarity)
        self._prune_stale_vectors = bool(prune_stale_vectors)

        self._last_stats = HybridRetrievalStats()
        self._cached_longitudinal_query: Optional[str] = None
        self._cached_longitudinal_hits: tuple[RevalidatedPersonalCandidate, ...] = ()

    @property
    def last_used_fts5(self) -> bool:
        return self._lexical.last_used_fts5

    @property
    def last_used_vector(self) -> bool:
        return self._last_stats.used_vector

    @property
    def last_used_rrf(self) -> bool:
        return self._last_stats.used_rrf

    @property
    def last_stats(self) -> HybridRetrievalStats:
        return self._last_stats

    @property
    def rag_store(self) -> Optional[RagIndexStore]:
        return self._rag_store

    @property
    def embedding_backend(self) -> Optional[EmbeddingBackend]:
        return self._embedding

    def attach_vector_components(
        self,
        *,
        rag_store: Optional[RagIndexStore],
        embedding_backend: Optional[EmbeddingBackend],
    ) -> None:
        self._rag_store = rag_store
        self._embedding = embedding_backend

    def _query_and_revalidate_vectors(
        self,
        query: str,
        *,
        limit: int,
        now_utc: Optional[datetime],
    ) -> tuple[
        tuple[RevalidatedPersonalCandidate, ...],
        int,
        int,
        Optional[str],
    ]:
        """Run isolated personal_memory vector search and revalidate live against cassandra.db."""
        if self._rag_store is None or self._embedding is None:
            return (), 0, 0, "vector_components_not_configured"

        active_profile = getattr(self._manager, "active_profile", None)
        profile_id = str(getattr(active_profile, "profile_id", "") or "")
        if not profile_id:
            return (), 0, 0, "no_active_profile"

        # Fast short-circuit if this profile has no derived personal_memory vectors yet
        try:
            st = self._rag_store.stats(profile_id=profile_id)
            if int(st.get("personal_memory_vectors", 0)) <= 0:
                return (), 0, 0, "no_personal_vectors_indexed"
        except Exception as exc:
            logger.debug("RAG stats check failed (%s); falling back to FTS5.", exc)
            return (), 0, 0, f"rag_store_error:{type(exc).__name__}"

        try:
            if hasattr(self._embedding, "embed_queries"):
                vecs = self._embedding.embed_queries([query])
                if not vecs:
                    return (), 0, 0, "empty_query_embedding"
                q_vec = vecs[0]
            else:
                q_vec = self._embedding.embed_query(query)  # type: ignore[attr-defined]
        except EmbeddingMemoryGuardError as exc:
            logger.info("Personal vector retrieval skipped (RAM guard): %s", exc)
            return (), 0, 0, f"ram_guard:{exc}"
        except EmbeddingError as exc:
            logger.warning("Personal vector retrieval fallback (embedding error): %s", exc)
            return (), 0, 0, f"embedding_error:{exc}"
        except Exception as exc:
            logger.warning("Personal vector retrieval fallback (%s): %s", type(exc).__name__, exc)
            return (), 0, 0, f"embedding_error:{type(exc).__name__}"

        try:
            raw_hits = self._rag_store.search_vectors(
                query_vector=q_vec,
                profile_id=profile_id,
                domain="personal_memory",
                top_k=max(16, int(limit) * 2),
            )
        except Exception as exc:
            logger.warning("Vector search failed (%s); falling back to FTS5.", exc)
            return (), 0, 0, f"vector_search_error:{type(exc).__name__}"

        if not raw_hits:
            return (), 0, 0, None

        # Mandatory live revalidation against authoritative data/cassandra.db
        reval = revalidate_personal_candidates(
            self._manager,
            raw_hits,
            now_utc=now_utc or datetime.now(timezone.utc),
            prune_store=self._rag_store if self._prune_stale_vectors else None,
        )
        valid_filtered = tuple(
            cand
            for cand in reval.valid
            if float(cand.hit.similarity) >= self._min_vector_similarity
        )
        return (
            valid_filtered,
            len(raw_hits),
            len(reval.dropped_stale_ids),
            None,
        )

    def search_candidates(
        self,
        query: str,
        *,
        categories: Sequence[str],
        limit: int = 20,
        now_utc: Optional[datetime] = None,
    ) -> list[tuple[MemoryItem, float]]:
        """Stage 1 hybrid candidate retrieval for owner memory_items (FTS5 + Rust + Vector RRF)."""
        # 1. Lexical + structured + Rust/PyO3 channel (always runs)
        lexical_candidates = self._lexical.search_candidates(
            query,
            categories=categories,
            limit=limit,
            now_utc=now_utc,
        )
        lexical_sorted = sorted(
            lexical_candidates,
            key=lambda pair: (-float(pair[1]), pair[0].memory_id),
        )
        lexical_by_id: dict[str, tuple[MemoryItem, float]] = {
            item.memory_id: (item, float(score)) for item, score in lexical_sorted
        }

        # 2. Vector channel (profile-isolated + live cassandra.db revalidation)
        revalidated, raw_vec_count, dropped_stale, fallback_reason = (
            self._query_and_revalidate_vectors(query, limit=limit, now_utc=now_utc)
        )

        # Cache revalidated longitudinal hits (people/episodes/threads) for same-turn reuse
        self._cached_longitudinal_query = (query or "").strip()
        self._cached_longitudinal_hits = tuple(
            c for c in revalidated if c.source_table in ("memory_people", "memory_episodes", "memory_threads")
        )

        vector_item_hits = [
            c for c in revalidated if c.source_table == "memory_items" and isinstance(c.live_record, MemoryItem)
        ]

        vec_backend_name = (
            self._rag_store.active_backend_name if self._rag_store is not None else None
        )
        emb_model_id = (
            getattr(self._embedding, "model_id", None) if self._embedding is not None else None
        )

        if not vector_item_hits:
            self._last_stats = HybridRetrievalStats(
                used_fts5=self._lexical.last_used_fts5,
                used_vector=bool(revalidated),
                used_rrf=False,
                fts_candidate_count=len(lexical_sorted),
                vector_raw_hits=raw_vec_count,
                vector_revalidated_count=len(revalidated),
                vector_dropped_stale_count=dropped_stale,
                vector_pruned_count=dropped_stale if self._prune_stale_vectors else 0,
                fallback_reason=fallback_reason,
                embedding_model_id=emb_model_id,
                vector_backend=vec_backend_name,
            )
            return lexical_sorted

        # 3. Reciprocal Rank Fusion (FTS5/Rust + Revalidated Vector)
        fts_ranking = [
            (item.memory_id, float(score), item) for item, score in lexical_sorted
        ]
        vec_ranking = [
            (cand.source_id, float(cand.hit.similarity), cand.live_record)
            for cand in sorted(vector_item_hits, key=lambda c: -float(c.hit.similarity))
        ]
        fused = reciprocal_rank_fusion(
            {"fts5": fts_ranking, "vector": vec_ranking},
            weights={"fts5": self._lexical_weight, "vector": self._vector_weight},
            k=self._rrf_k,
            top_k=max(limit, len(lexical_sorted)),
        )

        merged: list[tuple[MemoryItem, float]] = []
        for entry in fused:
            item = entry.payload
            if not isinstance(item, MemoryItem):
                continue
            lex_pair = lexical_by_id.get(entry.item_id)
            vec_sim = entry.channel_scores.get("vector", 0.0)
            if lex_pair is not None and "vector" in entry.channels:
                # Both lexical + semantic agree -> strong fused relevance
                blended = min(1.0, max(lex_pair[1], 0.50 * entry.normalized_score + 0.50 * max(lex_pair[1], vec_sim)))
            elif lex_pair is not None:
                # Lexical-only hit (e.g. exact key intent boost) -> keep structured precision intact
                blended = min(1.0, max(lex_pair[1] * 0.96, entry.normalized_score))
            else:
                # Vector-only semantic paraphrase hit (missed by lexical FTS5!)
                blended = min(0.92, max(0.42, 0.55 * entry.normalized_score + 0.45 * vec_sim))
            merged.append((item, round(float(blended), 6)))

        self._last_stats = HybridRetrievalStats(
            used_fts5=self._lexical.last_used_fts5,
            used_vector=True,
            used_rrf=True,
            fts_candidate_count=len(lexical_sorted),
            vector_raw_hits=raw_vec_count,
            vector_revalidated_count=len(revalidated),
            vector_dropped_stale_count=dropped_stale,
            vector_pruned_count=dropped_stale if self._prune_stale_vectors else 0,
            fallback_reason=None,
            embedding_model_id=emb_model_id,
            vector_backend=vec_backend_name,
        )
        return merged

    def get_revalidated_longitudinal_hits(
        self,
        query: str,
        *,
        limit: int = 4,
    ) -> dict[str, list[Any]]:
        """Return revalidated semantic people/episodes/threads from the current turn's vector pass.

        Stage 2 in `MemoryRetriever` still applies strict SubjectScope, sensitive filtering,
        and scope gating to every returned object.
        """
        cleaned = (query or "").strip()
        if not cleaned or self._cached_longitudinal_query != cleaned:
            return {"people": [], "episodes": [], "threads": []}

        people: list[Any] = []
        episodes: list[Any] = []
        threads: list[Any] = []
        for cand in self._cached_longitudinal_hits:
            if cand.source_table == "memory_people" and len(people) < limit:
                people.append(cand.live_record)
            elif cand.source_table == "memory_episodes" and len(episodes) < limit:
                episodes.append(cand.live_record)
            elif cand.source_table == "memory_threads" and len(threads) < limit:
                threads.append(cand.live_record)
        return {"people": people, "episodes": episodes, "threads": threads}
