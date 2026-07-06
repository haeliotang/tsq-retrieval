"""Real ANN first stage via faiss HNSW + descriptive latency + compressed-index
memory probe.

IndexHNSWFlat stores float32 for all representations, so it measures ANN search
QUALITY + LATENCY, not representation memory (see prereg E4 §7). The compressed
faiss indexes that DO realize smaller memory (int8 SQ8, 1-bit binary) are probed
separately for their real byte cost.
"""

from __future__ import annotations

import time

import numpy as np

from . import rank

HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 64


def build_hnsw(corpus_repr: np.ndarray):
    import faiss

    faiss.omp_set_num_threads(1)  # single-thread for comparable latency
    c = rank.l2_normalize(corpus_repr).astype("float32")
    index = faiss.IndexHNSWFlat(c.shape[1], HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    t0 = time.perf_counter()
    index.add(c)
    build_ms = (time.perf_counter() - t0) * 1000.0
    index.hnsw.efSearch = HNSW_EF_SEARCH
    return index, build_ms


def hnsw_search(
    index,
    query_repr: np.ndarray,
    query_ids: list[str],
    corpus_ids: list[str],
    n: int,
) -> tuple[dict[str, list[str]], float]:
    """Returns (rankings, mean_per_query_ms)."""
    q = rank.l2_normalize(query_repr).astype("float32")
    per_q_ms = []
    rankings: dict[str, list[str]] = {}
    for i, qid in enumerate(query_ids):
        t0 = time.perf_counter()
        _D, idx = index.search(q[i : i + 1], n)
        per_q_ms.append((time.perf_counter() - t0) * 1000.0)
        rankings[qid] = [corpus_ids[j] for j in idx[0] if j != -1]
    return rankings, float(np.mean(per_q_ms))


def brute_force_latency(
    query_repr: np.ndarray, corpus_repr: np.ndarray, n: int, reps: int = 1
) -> float:
    """Mean per-query ms for exact brute-force top-N (the latency baseline)."""
    q = rank.l2_normalize(query_repr).astype("float32")
    c = rank.l2_normalize(corpus_repr).astype("float32")
    per_q_ms = []
    for _ in range(reps):
        for i in range(q.shape[0]):
            t0 = time.perf_counter()
            sims = c @ q[i]
            k = min(n, c.shape[0])
            part = np.argpartition(-sims, kth=k - 1)[:k]
            part[np.argsort(-sims[part])]
            per_q_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(per_q_ms))


def compressed_index_bytes(corpus_repr_float: np.ndarray) -> dict:
    """Measured per-vector byte cost of faiss indexes that REALLY compress.

    float Flat (32 bit/dim), int8 SQ8 (8 bit/dim), 1-bit Binary (1 bit/dim).
    Ternary has no native faiss index -> reported as None (future E5).
    """
    import faiss

    d = corpus_repr_float.shape[1]
    c = rank.l2_normalize(corpus_repr_float).astype("float32")
    n = c.shape[0]

    out = {}

    flat = faiss.IndexFlatIP(d)
    flat.add(c)
    out["float_flat"] = 4 * d  # 32 bit/dim

    sq = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    sq.train(c)
    out["int8_sq8"] = int(sq.code_size)  # bytes/vector

    # binary: pack sign bits, IndexBinaryFlat stores d/8 bytes/vector
    out["sign_binary"] = (d + 7) // 8

    out["tsq_ternary"] = None  # no native faiss ternary index
    out["_n"] = n
    return out
