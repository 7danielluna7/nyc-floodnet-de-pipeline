"""Deterministic information-retrieval metrics for the FloodNet eval harness."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def _require_k(k: int) -> int:
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer")
    return k


def _as_id_list(values: Sequence[str] | Iterable[str]) -> list[str]:
    return [str(value) for value in values]


def _relevant_set(relevant_ids: Iterable[str]) -> set[str]:
    return {str(doc_id) for doc_id in relevant_ids}


def hit_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Return 1.0 if any relevant document appears in the top-k results."""
    cutoff = _require_k(k)
    relevant = _relevant_set(relevant_ids)
    if not relevant:
        return 0.0
    top = _as_id_list(retrieved_ids)[:cutoff]
    return 1.0 if any(doc_id in relevant for doc_id in top) else 0.0


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Return |relevant ∩ retrieved@k| / |relevant|. Empty gold sets score 0."""
    cutoff = _require_k(k)
    relevant = _relevant_set(relevant_ids)
    if not relevant:
        return 0.0
    retrieved = set(_as_id_list(retrieved_ids)[:cutoff])
    return len(relevant & retrieved) / len(relevant)


def capped_recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Return |relevant ∩ retrieved@k| / min(|relevant|, k).

    When a query has more relevant documents than k, this is the share of the
    top-k slots filled by relevant hits. Exact gold sets of size 1 match
    textbook recall_at_k.
    """
    cutoff = _require_k(k)
    relevant = _relevant_set(relevant_ids)
    if not relevant:
        return 0.0
    retrieved = set(_as_id_list(retrieved_ids)[:cutoff])
    return len(relevant & retrieved) / min(len(relevant), cutoff)


def mrr_at_k(retrieved_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    """Return reciprocal rank of the first relevant hit in the top-k, else 0."""
    cutoff = _require_k(k)
    relevant = _relevant_set(relevant_ids)
    if not relevant:
        return 0.0
    for rank, doc_id in enumerate(_as_id_list(retrieved_ids)[:cutoff], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def _nearest_rank_percentile(ordered: Sequence[float], percentile: float) -> float:
    if not ordered:
        raise ValueError("cannot compute a percentile of an empty sequence")
    if percentile <= 0:
        return float(ordered[0])
    if percentile >= 100:
        return float(ordered[-1])
    rank = max(1, math.ceil((percentile / 100.0) * len(ordered)))
    return float(ordered[rank - 1])


def latency_percentiles(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Return nearest-rank p50 and p95 latency in milliseconds."""
    values = [float(value) for value in latencies_ms]
    if any(math.isnan(value) or math.isinf(value) or value < 0 for value in values):
        raise ValueError("latencies_ms must be finite and non-negative")
    if not values:
        return {"p50_ms": 0.0, "p95_ms": 0.0}
    ordered = sorted(values)
    return {
        "p50_ms": _nearest_rank_percentile(ordered, 50),
        "p95_ms": _nearest_rank_percentile(ordered, 95),
    }
