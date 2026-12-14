"""Deterministic lexical candidate scoring for CASSANDRA memory retrieval (M5.3).

This module isolates the CPU-intensive lexical overlap and batch candidate
scoring hot path identified by ``rust-anything profile`` (87% of total CPU time
in the synthetic memory retrieval workload). It serves as both:
1. The exact pure-Python reference / fallback implementation.
2. The specification target for the native Rust PyO3 module
   (``rust/cassandra_memory_core``) verified via ``rust-anything``.

Uses a flat Structure-of-Arrays (SoA) signature (``list[str]`` and ``list[float]``)
so that PyO3 transfers inputs and outputs natively with zero JSON serialization
overhead.
"""

from __future__ import annotations

import re
from typing import Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)


def lexical_overlap_score_fields(
    query_tokens: Sequence[str],
    category: str,
    memory_key: str,
    memory_value: str,
) -> float:
    """Compute deterministic lexical overlap relevance score in [0.0, 1.0].

    Matches the exact semantics of ``memory_retriever._lexical_overlap_score``:
    - Exact token match contributes +1.0
    - Prefix match (both tokens len >= 4) contributes +0.65
    - Normalized by ``max(1.0, min(len(query_tokens), 4.0))`` and rounded to 4 decimals
    """
    if not query_tokens:
        return 0.0

    haystack = f"{category} {memory_key} {memory_value}".lower()
    item_tokens = set(_TOKEN_RE.findall(haystack))
    if not item_tokens:
        return 0.0

    hits = 0.0
    for qt in query_tokens:
        if qt in item_tokens:
            hits += 1.0
        elif len(qt) >= 4 and any(
            it.startswith(qt) or qt.startswith(it) for it in item_tokens if len(it) >= 4
        ):
            hits += 0.65

    if hits <= 0.0:
        return 0.0

    coverage = hits / max(1.0, min(float(len(query_tokens)), 4.0))
    return min(1.0, round(coverage, 4))


def score_candidates_batch(
    query_tokens: Sequence[str],
    target_categories: Sequence[str],
    categories: Sequence[str],
    memory_keys: Sequence[str],
    memory_values: Sequence[str],
    existing_scores: Sequence[float],
) -> list[float]:
    """Score a batch of memory candidates deterministically in a single call.

    Parameters
    ----------
    query_tokens:
        Normalized non-stopword query tokens.
    target_categories:
        Detected relevant memory categories for the current query.
    categories, memory_keys, memory_values, existing_scores:
        Parallel sequences of equal length describing each candidate memory item.
        Use ``existing_score < 0.0`` when the item was not already matched by FTS5.

    Returns
    -------
    list[float]
        Parallel list of final relevance scores in ``[0.0, 1.0]`` (preserving
        input order). A score of ``0.0`` indicates the candidate should not be
        included (unless ``existing_score >= 0.0``).
    """
    n = len(categories)
    if len(memory_keys) != n or len(memory_values) != n or len(existing_scores) != n:
        raise ValueError(
            "categories, memory_keys, memory_values, and existing_scores must have equal length."
        )

    cat_set = set(target_categories)
    results: list[float] = []

    for i in range(n):
        category = categories[i]
        lex_score = lexical_overlap_score_fields(
            query_tokens, category, memory_keys[i], memory_values[i]
        )
        cat_score = 0.52 if category in cat_set else 0.0
        existing = float(existing_scores[i])

        if existing >= 0.0:
            boosted = min(
                1.0,
                max(existing, lex_score) + (0.15 if cat_score > 0.0 else 0.0),
            )
            results.append(round(boosted, 4))
        else:
            combined = max(lex_score, cat_score)
            if lex_score > 0.0 and cat_score > 0.0:
                combined = min(1.0, lex_score + 0.20)
            results.append(round(combined, 4) if combined > 0.0 else 0.0)

    return results
