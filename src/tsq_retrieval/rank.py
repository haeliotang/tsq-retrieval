"""Brute-force exact top-k retrieval (no ANN — keeps quantization loss isolated)."""

from __future__ import annotations

import numpy as np


def l2_normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return m / norms


def rank_all(
    query_vecs: np.ndarray,
    corpus_vecs: np.ndarray,
    query_ids: list[str],
    corpus_ids: list[str],
    top_k: int = 100,
) -> dict[str, list[str]]:
    """Cosine top-k via dot product on L2-normalized vectors.

    Works for any numeric representation (float32, ternary trits, sign ±1,
    dequantized int8): we L2-normalize each side, so cosine == dot. For ternary
    this is exactly the sigma-cancelled trit cosine.
    """
    q = l2_normalize(query_vecs)
    c = l2_normalize(corpus_vecs)
    sims = q @ c.T  # (nq, nc)
    k = min(top_k, c.shape[0])
    # argpartition for top-k, then sort those k by score desc. Stable tie-break by id order.
    part = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    rankings: dict[str, list[str]] = {}
    for i, qid in enumerate(query_ids):
        cols = part[i]
        order = cols[np.argsort(-sims[i, cols], kind="stable")]
        rankings[qid] = [corpus_ids[j] for j in order]
    return rankings
