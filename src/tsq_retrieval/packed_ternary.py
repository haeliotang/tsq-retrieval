"""Storage-realized, queryable ternary index (E5b).

Corpus vectors are stored as base-3 packed trits: 5 trits {-1,0,1} per byte
(3^5 = 243 <= 256), i.e. ceil(dim/5) bytes/vector ~= 1.6 bit/dim. Search is an
IVF (inverted-file) coarse quantizer (k-means on the ternary vectors) + exact
ternary cosine within probed cells. Trits are unpacked transiently per probed
cell; resident storage stays packed.
"""

from __future__ import annotations

import math
import time

import numpy as np

TRITS_PER_BYTE = 5  # 3^5 = 243 <= 256
_POW3 = np.array([1, 3, 9, 27, 81], dtype=np.int64)


def pack_trits(trits: np.ndarray) -> np.ndarray:
    """(N, D) int8 in {-1,0,1} -> (N, ceil(D/5)) uint8 base-3 packed."""
    t = np.asarray(trits, dtype=np.int64)
    n, d = t.shape
    pad = (-d) % TRITS_PER_BYTE
    if pad:
        t = np.concatenate([t, np.zeros((n, pad), dtype=np.int64)], axis=1)
    shifted = t + 1  # {-1,0,1} -> {0,1,2}
    groups = shifted.reshape(n, -1, TRITS_PER_BYTE)
    packed = (groups * _POW3).sum(axis=2)  # (N, nbytes), values 0..242
    return packed.astype(np.uint8)


def unpack_trits(packed: np.ndarray, dim: int) -> np.ndarray:
    """(N, nbytes) uint8 -> (N, dim) int8 in {-1,0,1}."""
    p = np.asarray(packed, dtype=np.int64)
    n = p.shape[0]
    digits = (p[:, :, None] // _POW3) % 3  # (N, nbytes, 5) in {0,1,2}
    trits = digits.reshape(n, -1) - 1  # back to {-1,0,1}
    return trits[:, :dim].astype(np.int8)


def packed_bytes_per_vector(dim: int) -> int:
    return math.ceil(dim / TRITS_PER_BYTE)


def _trit_cosine(q_trits: np.ndarray, c_trits: np.ndarray) -> np.ndarray:
    """Cosine between ternary vectors = integer dot / (L2 norms). (nq,) x (nc,) -> (nq,nc)."""
    q = q_trits.astype(np.float64)
    c = c_trits.astype(np.float64)
    qn = np.linalg.norm(q, axis=1, keepdims=True)
    cn = np.linalg.norm(c, axis=1, keepdims=True)
    qn[qn == 0] = 1.0
    cn[cn == 0] = 1.0
    return (q / qn) @ (c / cn).T


class PackedTernaryIVFIndex:
    """IVF over packed ternary codes. Resident storage = packed codes + centroids."""

    def __init__(self, k_cells: int | None = None, seed: int = 20260618):
        self.k_cells = k_cells
        self.seed = seed
        self.dim = 0
        self.packed = None  # (N, nbytes) uint8 — the resident corpus storage
        self.centroids = None  # (K, dim) float
        self.cell_of = None  # (N,) int
        self.inverted = None  # list[np.ndarray] row indices per cell
        self.corpus_ids: list[str] = []

    def build(self, corpus_trits: np.ndarray, corpus_ids: list[str]):
        from sklearn.cluster import KMeans

        n, d = corpus_trits.shape
        self.dim = d
        self.corpus_ids = corpus_ids
        self.packed = pack_trits(corpus_trits)  # <-- the 20x storage lives here
        k = self.k_cells or max(1, round(math.sqrt(n)))
        self.k_cells = k
        km = KMeans(n_clusters=k, random_state=self.seed, n_init=3)
        self.cell_of = km.fit_predict(corpus_trits.astype(np.float64))
        self.centroids = km.cluster_centers_.astype(np.float64)
        self.inverted = [np.where(self.cell_of == c)[0] for c in range(k)]
        return self

    def resident_bytes_per_vector(self) -> float:
        """Packed corpus codes + amortized centroid float cost per vector."""
        n = self.packed.shape[0]
        code_bytes = self.packed.shape[1]
        centroid_bytes = self.centroids.size * 4 / n  # float32 centroids amortized
        return code_bytes + centroid_bytes

    def search(
        self, query_trits: np.ndarray, query_ids: list[str], nprobe: int, n: int
    ) -> tuple[dict[str, list[str]], float]:
        """Probe nprobe nearest cells, exact ternary cosine within. Returns (rankings, mean_ms)."""
        nprobe = min(nprobe, self.k_cells)
        # rank cells by query-to-centroid cosine
        cent_sims = _trit_cosine(query_trits, self.centroids)  # (nq, K)
        per_q_ms = []
        rankings: dict[str, list[str]] = {}
        for i, qid in enumerate(query_ids):
            t0 = time.perf_counter()
            cells = np.argsort(-cent_sims[i])[:nprobe]
            rows = np.concatenate([self.inverted[c] for c in cells]) if len(cells) else np.array([], dtype=int)
            if rows.size == 0:
                rankings[qid] = []
                per_q_ms.append((time.perf_counter() - t0) * 1000.0)
                continue
            cand_trits = unpack_trits(self.packed[rows], self.dim)  # transient unpack
            sims = _trit_cosine(query_trits[i : i + 1], cand_trits)[0]
            k = min(n, rows.size)
            top = rows[np.argsort(-sims)[:k]]
            per_q_ms.append((time.perf_counter() - t0) * 1000.0)
            rankings[qid] = [self.corpus_ids[j] for j in top]
        return rankings, float(np.mean(per_q_ms))
