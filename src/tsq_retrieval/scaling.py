"""E5(a): vectorized ternary IVF + brute force, and a corpus-size scaling study.

Compute representation = int8 trit matrix (fast integer matmul). At-rest storage
is the E5(b) packed form (20x); int8-trit (1 byte/dim, 4x) is the working form.
No per-cell / per-vector Python loops: the only loop is over queries (as faiss
does in C), and each query's scoring is a single vectorized matmul.
"""

from __future__ import annotations

import time

import numpy as np


def _topn(scores: np.ndarray, n: int) -> np.ndarray:
    k = min(n, scores.shape[0])
    part = np.argpartition(-scores, kth=k - 1)[:k]
    return part[np.argsort(-scores[part])]


def brute_force_search(
    q_trits: np.ndarray, c_trits: np.ndarray, query_ids, corpus_ids, n: int
) -> tuple[dict, float]:
    """Vectorized brute force: single int matmul over the whole corpus."""
    qf = q_trits.astype(np.float32)
    cf = c_trits.astype(np.float32)
    qn = np.linalg.norm(qf, axis=1, keepdims=True); qn[qn == 0] = 1.0
    cn = np.linalg.norm(cf, axis=1, keepdims=True); cn[cn == 0] = 1.0
    qf = qf / qn; cfn = (cf / cn).T
    t0 = time.perf_counter()
    sims = qf @ cfn  # (Q, N)
    rankings = {}
    for i, qid in enumerate(query_ids):
        rankings[qid] = [corpus_ids[j] for j in _topn(sims[i], n)]
    ms = (time.perf_counter() - t0) * 1000.0 / len(query_ids)
    return rankings, ms


class VectorizedTernaryIVF:
    """IVF over int8 trits; vectorized within-query scoring."""

    def __init__(self, n_cells: int, seed: int = 20260618):
        self.n_cells = n_cells
        self.seed = seed

    def build(self, c_trits: np.ndarray, corpus_ids):
        from sklearn.cluster import MiniBatchKMeans

        self.corpus_ids = corpus_ids
        self.cf = c_trits.astype(np.float32)
        cn = np.linalg.norm(self.cf, axis=1, keepdims=True); cn[cn == 0] = 1.0
        self.cf_norm = self.cf / cn  # normalized corpus trits (compute form)
        km = MiniBatchKMeans(n_clusters=self.n_cells, random_state=self.seed, n_init=3, batch_size=4096)
        cell_of = km.fit_predict(self.cf_norm)
        cent = km.cluster_centers_.astype(np.float32)
        cn2 = np.linalg.norm(cent, axis=1, keepdims=True); cn2[cn2 == 0] = 1.0
        self.centroids_norm = cent / cn2
        self.inverted = [np.where(cell_of == c)[0] for c in range(self.n_cells)]
        return self

    def search(self, q_trits: np.ndarray, query_ids, nprobe: int, n: int) -> tuple[dict, float]:
        nprobe = min(nprobe, self.n_cells)
        qf = q_trits.astype(np.float32)
        qn = np.linalg.norm(qf, axis=1, keepdims=True); qn[qn == 0] = 1.0
        qf = qf / qn
        t0 = time.perf_counter()
        cent_sims = qf @ self.centroids_norm.T  # (Q, K) — vectorized cell selection
        rankings = {}
        for i, qid in enumerate(query_ids):
            cells = np.argpartition(-cent_sims[i], kth=nprobe - 1)[:nprobe] if nprobe < self.n_cells else np.arange(self.n_cells)
            rows = np.concatenate([self.inverted[c] for c in cells])
            if rows.size == 0:
                rankings[qid] = []
                continue
            sims = self.cf_norm[rows] @ qf[i]  # vectorized matmul over candidates (gather-copy)
            rankings[qid] = [self.corpus_ids[rows[j]] for j in _topn(sims, n)]
        ms = (time.perf_counter() - t0) * 1000.0 / len(query_ids)
        return rankings, ms


class ContiguousTernaryIVF:
    """IVF with corpus sorted by cell -> each cell is a contiguous slice.

    Scoring scans probed cells as views (no per-query gather copy). This is the
    E5(a-2) fix to the gather artifact diagnosed in E5(a).
    """

    def __init__(self, n_cells: int, seed: int = 20260618):
        self.n_cells = n_cells
        self.seed = seed

    def build(self, c_trits: np.ndarray, corpus_ids):
        from sklearn.cluster import MiniBatchKMeans

        cf = c_trits.astype(np.float32)
        cn = np.linalg.norm(cf, axis=1, keepdims=True); cn[cn == 0] = 1.0
        cf_norm = cf / cn
        km = MiniBatchKMeans(n_clusters=self.n_cells, random_state=self.seed, n_init=3, batch_size=4096)
        cell_of = km.fit_predict(cf_norm)
        cent = km.cluster_centers_.astype(np.float32)
        cn2 = np.linalg.norm(cent, axis=1, keepdims=True); cn2[cn2 == 0] = 1.0
        self.centroids_norm = cent / cn2
        # permute corpus so cell members are contiguous (one copy, at build only)
        self.perm = np.argsort(cell_of, kind="stable")
        self.cf_sorted = np.ascontiguousarray(cf_norm[self.perm])
        self.sorted_ids = [corpus_ids[p] for p in self.perm]
        sorted_cells = cell_of[self.perm]
        # contiguous [start,end) per cell
        self.starts = np.zeros(self.n_cells, dtype=np.int64)
        self.ends = np.zeros(self.n_cells, dtype=np.int64)
        edges = np.searchsorted(sorted_cells, np.arange(self.n_cells + 1))
        self.starts = edges[:-1]
        self.ends = edges[1:]
        return self

    def search(self, q_trits: np.ndarray, query_ids, nprobe: int, n: int) -> tuple[dict, float]:
        nprobe = min(nprobe, self.n_cells)
        qf = q_trits.astype(np.float32)
        qn = np.linalg.norm(qf, axis=1, keepdims=True); qn[qn == 0] = 1.0
        qf = qf / qn
        t0 = time.perf_counter()
        cent_sims = qf @ self.centroids_norm.T
        rankings = {}
        for i, qid in enumerate(query_ids):
            cells = np.argpartition(-cent_sims[i], kth=nprobe - 1)[:nprobe] if nprobe < self.n_cells else np.arange(self.n_cells)
            score_parts, pos_parts = [], []
            qv = qf[i]
            for c in cells:
                s, e = self.starts[c], self.ends[c]
                if e > s:
                    score_parts.append(self.cf_sorted[s:e] @ qv)  # contiguous-slice view, no copy
                    pos_parts.append(np.arange(s, e))
            if not score_parts:
                rankings[qid] = []
                continue
            scores = np.concatenate(score_parts)
            positions = np.concatenate(pos_parts)
            top = positions[_topn(scores, n)]
            rankings[qid] = [self.sorted_ids[p] for p in top]
        ms = (time.perf_counter() - t0) * 1000.0 / len(query_ids)
        return rankings, ms
