# CASSANDRA M6.2 — Hybrid Personal Memory RAG Report

**Project:** CASSANDRA  
**Branch:** `RAG`  
**Status:** Implemented & Verified  
**Authoritative Store:** `data/cassandra.db` (unchanged, zero destructive migrations)  
**Derived Vector Index:** `data/rag_index.db` (`sqlite-vec v0.1.9`, `numpy_fallback` parity verified)  
**Embedding Provider:** `EmbeddingGemma-300M Q8_0` (CPU-only `--device none -ngl 0`, 0.0 MiB GPU VRAM)

---

## 1. Architecture Summary

M6.2 integrates semantic vector search and Reciprocal Rank Fusion (RRF) directly into Stage 1 of CASSANDRA's existing 2-stage Personal Memory Retrieval pipeline (`continual_learning/memory/memory_retriever.py`), while preserving every Stage 2 safety, precision, and subject-isolation invariant introduced in M5.7–M5.7.5.

```
User Query
  │
  ├── Stage 0: Entity Resolution (PersonRegistry) + QueryIntentAnalysis (SubjectScope / QueryScope)
  │
  ├── Stage 1: Hybrid Candidate Retrieval (HybridPersonalMemoryBackend)
  │     ├── Channel A: SQLite FTS5 + Rust/PyO3 lexical scoring + canonical key-intent boosts
  │     ├── Channel B: EmbeddingGemma-300M (CPU) → RagIndexStore (sqlite-vec, profile_id + domain='personal_memory')
  │     ├── MANDATORY Live Revalidation against data/cassandra.db (revalidate_personal_candidates)
  │     │     └── Drops & prunes deleted / archived / superseded / expired / cross-profile vectors
  │     └── Reciprocal Rank Fusion (k=60, lexical_weight=1.15, vector_weight=1.0)
  │           + single-embed reuse of revalidated semantic episodes / people / threads
  │
  └── Stage 2: Strict Context Assembly (ContextAssembler + MemoryRetriever)
        ├── Strict SubjectScope isolation (Cici vs Aris cross-subject leakage = 0)
        ├── Attribute-aware minimum sufficient context (SPECIFIC_ATTRIBUTE / MULTI_ATTRIBUTE / BROAD_RECALL)
        ├── Sensitive memory filtering (medical / relationship conflict / home address)
        ├── Speaker vs subject separation & knowledge-state distinction
        └── Token budget ceiling + RetrievalDiagnosticTrace
```

## 2. Files Added & Updated

| File | Role |
|---|---|
| `rag/rrf.py` | Deterministic Reciprocal Rank Fusion (`k=60`) with channel provenance and normalized scores |
| `continual_learning/memory/hybrid_memory_backend.py` | `HybridPersonalMemoryBackend` combining SQLite FTS5 + Rust/PyO3 with `sqlite-vec` semantic vectors, mandatory live `cassandra.db` revalidation, automatic stale-vector pruning, single-embed longitudinal reuse, and graceful RAM-guard fallback |
| `continual_learning/memory/memory_retriever.py` | Additive wiring of `rag_store` / `embedding_backend` (`attach_hybrid_vector_index`), revalidated semantic longitudinal candidate merge prior to Stage 2 filters, and `used_vector` / `used_rrf` / `hybrid_stats` telemetry on `RetrievalResult` |
| `tests/test_m62_hybrid_personal_rag.py` | Automated test suite for RRF, zero-lexical-overlap paraphrase recall, Cici vs Aris strict subject isolation, attribute precision, live stale-vector rejection & pruning, RAM-guard fallback, and `cassandra.db` rebuild safety |

## 3. Verified Guarantees & Test Results

- **Automated M6.2 + M6.1 Suite:** `11 passed, 0 failed` (`tests/test_m62_hybrid_personal_rag.py`, `tests/test_m61_embedding_vector_index.py`).
- **Paraphrase Recall:** Queries with zero lexical overlap against stored owner facts surface via `sqlite-vec` + RRF (`used_vector=True`, `used_rrf=True`).
- **Attribute-Aware Precision:** `"Aku kuliah di mana?"` returns `UDINUS Semarang` without leaking `Bengkel Koding` or sensitive medical episodes (`fraktur`, `dislokasi`).
- **Strict Subject Isolation (Zero Leakage):** `"Apa yang kamu tahu tentang Cici?"` returns Cinta Dina Puspita's confirmed relationship and UNNES / Kesehatan Masyarakat Person Facts while actively rejecting Device Owner vector candidates (`wrong_subject`) so zero Aris facts leak onto Cici.
- **Live Revalidation & Stale Rejection:** Deleting or expiring a record in `data/cassandra.db` without updating `data/rag_index.db` causes `revalidate_personal_candidates()` to drop and prune the stale vector immediately (`vector_dropped_stale_count >= 1`, `vector_pruned_count >= 1`).
- **Graceful Degradation:** When `EmbeddingMemoryGuardError` triggers, retrieval seamlessly falls back to FTS5 + Rust/PyO3 with zero crash and records `fallback_reason="ram_guard:..."`.
- **Database Independence:** Clearing or rebuilding `data/rag_index.db` never touches or deletes canonical personal memories in `data/cassandra.db`.
