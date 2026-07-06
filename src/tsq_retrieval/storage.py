"""Honest storage accounting per representation.

We report TSQ two ways and take the smaller as its effective cost:
  (a) packed trits: 5 trits per byte (3^5 = 243 <= 256) -> 8/5 = 1.6 bit/dim
  (b) sparse nonzero index: only nonzeros stored as (index, sign).

Explicitly NOT the source header's "1/24" figure — that is an SDR baud
transmission ratio, not a storage ratio.
"""

from __future__ import annotations

import math


def float32_bytes(dim: int) -> int:
    return 4 * dim


def ternary_packed_bytes(dim: int) -> int:
    """5 ternary trits pack into 1 byte (base-3, 3^5=243 < 256)."""
    return math.ceil(dim / 5)


def ternary_sparse_bytes(dim: int, sparsity: float) -> int:
    """Nonzeros stored as index (ceil(log2 dim) bits) + 1 sign bit each."""
    nnz = round(dim * (1.0 - sparsity))
    idx_bits = max(1, math.ceil(math.log2(dim))) if dim > 1 else 1
    bits = nnz * (idx_bits + 1)
    return math.ceil(bits / 8)


def ternary_effective_bytes(dim: int, sparsity: float) -> int:
    return min(ternary_packed_bytes(dim), ternary_sparse_bytes(dim, sparsity))


def sign1bit_bytes(dim: int) -> int:
    return math.ceil(dim / 8)


def int8_bytes(dim: int) -> int:
    # int8 codes + one float32 per-vector scale.
    return dim + 4
