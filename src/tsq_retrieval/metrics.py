"""Retrieval metrics: nDCG@k, Recall@k, and bootstrap CIs.

qrels: dict[query_id -> dict[doc_id -> graded relevance int]].
ranked: for each query, an ordered list of doc_ids (best first).
"""

from __future__ import annotations

import numpy as np


def dcg(gains: list[float]) -> float:
    return float(sum(g / np.log2(i + 2) for i, g in enumerate(gains)))


def ndcg_at_k(ranked_docs: list[str], rels: dict[str, int], k: int) -> float:
    gains = [float(rels.get(d, 0)) for d in ranked_docs[:k]]
    ideal = sorted((float(v) for v in rels.values()), reverse=True)[:k]
    idcg = dcg(ideal)
    if idcg == 0.0:
        return 0.0
    return dcg(gains) / idcg


def recall_at_k(ranked_docs: list[str], rels: dict[str, int], k: int) -> float:
    relevant = {d for d, v in rels.items() if v > 0}
    if not relevant:
        return 0.0
    hit = sum(1 for d in ranked_docs[:k] if d in relevant)
    return hit / len(relevant)


def per_query_ndcg(
    rankings: dict[str, list[str]], qrels: dict[str, dict[str, int]], k: int
) -> np.ndarray:
    """nDCG@k for each query that has qrels, in sorted query-id order (deterministic)."""
    qids = sorted(q for q in rankings if q in qrels and qrels[q])
    return np.array([ndcg_at_k(rankings[q], qrels[q], k) for q in qids], dtype=np.float64)


def mean_metric(
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    fn,
    k: int,
) -> float:
    qids = sorted(q for q in rankings if q in qrels and qrels[q])
    if not qids:
        return 0.0
    return float(np.mean([fn(rankings[q], qrels[q], k) for q in qids]))


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 10000, seed: int = 20260618, alpha: float = 0.05
) -> tuple[float, float]:
    """95% percentile bootstrap CI of the mean of a 1-D per-query array."""
    if values.size == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return (lo, hi)


def paired_bootstrap_diff_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 20260618, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Paired bootstrap CI of mean(a - b). Returns (point, lo, hi).

    a and b must be aligned per-query arrays (same query order).
    """
    assert a.shape == b.shape, "paired arrays must align"
    diff = a - b
    point = float(diff.mean())
    lo, hi = bootstrap_ci(diff, n_boot=n_boot, seed=seed, alpha=alpha)
    return (point, lo, hi)
