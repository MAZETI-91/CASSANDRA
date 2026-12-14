"""Reciprocal Rank Fusion (RRF) for CASSANDRA Hybrid RAG (M6.2–M6.5).

Standard RRF formula:
    score(d) = sum_{r in rankings} weight_r / (k + rank_r(d))

Where `rank_r(d)` is 1-based rank in ranking list `r` and `k = 60` by default.
Deterministic tie-breaking preserves lexical/structured rank first, then item ID.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence


@dataclass(frozen=True)
class FusedRankEntry:
    """Single fused candidate with provenance of contributing retrieval channels."""

    item_id: str
    rrf_score: float
    normalized_score: float  # Mapped into (0, 1] relative to theoretical max or top hit
    channels: tuple[str, ...]
    channel_ranks: dict[str, int]
    channel_scores: dict[str, float]
    payload: Any = None


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[tuple[str, float, Any]]],
    *,
    weights: Optional[Mapping[str, float]] = None,
    k: int = 60,
    top_k: Optional[int] = None,
) -> list[FusedRankEntry]:
    """Fuse multiple ranked lists `(item_id, raw_score, payload)` via Reciprocal Rank Fusion.

    Args:
        rankings: mapping of channel name (e.g. ``"fts5"``, ``"vector"``) to an ordered
            sequence of ``(item_id, raw_score, payload)`` tuples (best first).
        weights: optional per-channel positive weights (default 1.0 per channel).
        k: smoothing constant (default 60).
        top_k: optional maximum number of fused items to return.

    Returns:
        Deterministically ordered list of ``FusedRankEntry`` (highest RRF score first).
    """
    k_val = max(1, int(k))
    chan_weights = {name: float((weights or {}).get(name, 1.0)) for name in rankings}

    scores: dict[str, float] = {}
    channels_map: dict[str, list[str]] = {}
    ranks_map: dict[str, dict[str, int]] = {}
    raw_scores_map: dict[str, dict[str, float]] = {}
    payloads: dict[str, Any] = {}

    for channel_name, ranked_items in rankings.items():
        w = chan_weights.get(channel_name, 1.0)
        if w <= 0.0:
            continue
        seen_in_channel: set[str] = set()
        rank = 0
        for item_id, raw_score, payload in ranked_items:
            if not item_id or item_id in seen_in_channel:
                continue
            seen_in_channel.add(item_id)
            rank += 1
            scores[item_id] = scores.get(item_id, 0.0) + (w / float(k_val + rank))
            channels_map.setdefault(item_id, []).append(channel_name)
            ranks_map.setdefault(item_id, {})[channel_name] = rank
            raw_scores_map.setdefault(item_id, {})[channel_name] = float(raw_score)
            if item_id not in payloads and payload is not None:
                payloads[item_id] = payload

    if not scores:
        return []

    max_possible = sum(
        w / float(k_val + 1)
        for name, w in chan_weights.items()
        if w > 0.0 and len(rankings.get(name, ())) > 0
    )
    if max_possible <= 0.0:
        max_possible = max(scores.values())

    fused: list[FusedRankEntry] = []
    for item_id, rrf_val in scores.items():
        norm = min(1.0, max(0.0, rrf_val / max_possible))
        fused.append(
            FusedRankEntry(
                item_id=item_id,
                rrf_score=round(rrf_val, 8),
                normalized_score=round(norm, 6),
                channels=tuple(channels_map[item_id]),
                channel_ranks=dict(ranks_map[item_id]),
                channel_scores=dict(raw_scores_map[item_id]),
                payload=payloads.get(item_id),
            )
        )

    # Deterministic order: highest RRF score, then more channels agreeing, then best min rank, then ID
    fused.sort(
        key=lambda e: (
            -e.rrf_score,
            -len(e.channels),
            min(e.channel_ranks.values()),
            e.item_id,
        )
    )
    if top_k is not None and int(top_k) > 0:
        return fused[: int(top_k)]
    return fused
