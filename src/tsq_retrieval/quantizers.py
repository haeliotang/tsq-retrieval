"""Embedding quantizers under test, ported to match the TS source of truth.

The ternary encoder is a byte-faithful port of
``src/routing/ternary-semantic.ts`` (``TernarySemanticEncoder.encode``):

    mean  = sum(x) / n
    sigma = sqrt( sum((x - mean)^2) / n )      # population std (/n, not /(n-1))
    theta = (2/9) * sigma                        # BFT_VARIANCE_PRIOR * sigma
    x_i - mean >  theta  -> +1
    x_i - mean < -theta  -> -1
    otherwise            ->  0   (silence band)

Strict inequalities, per the TS source. ``sigma == 0`` -> all-zero latent.

JS reads from a ``Float32Array`` (float32 storage) but computes in float64. To
reproduce its bits we cast the input to float32 first, then accumulate in
float64. The TS<->Python parity test pins this exactly.
"""

from __future__ import annotations

import numpy as np

# BFT_VARIANCE_PRIOR = f*(1-f) = (1/3)*(2/3) = 2/9. Mirrors src/topology/bft-axioms.ts.
BFT_VARIANCE_PRIOR: float = 2.0 / 9.0


def ternary_encode_vec(vector: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Encode one vector. Returns (latent int8 in {-1,0,1}, scale=sigma, sparsity).

    Byte-faithful to the TS encoder, including edge cases.
    """
    v32 = np.asarray(vector, dtype=np.float32)
    n = v32.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int8), 0.0, 1.0

    # Accumulate in float64 to match JS number arithmetic over float32 storage.
    v = v32.astype(np.float64)
    mean = float(v.sum() / n)
    var = float(((v - mean) ** 2).sum() / n)
    sigma = float(np.sqrt(var))

    if sigma == 0.0:
        return np.zeros(n, dtype=np.int8), 0.0, 1.0

    theta = BFT_VARIANCE_PRIOR * sigma
    centered = v - mean
    latent = np.zeros(n, dtype=np.int8)
    latent[centered > theta] = 1
    latent[centered < -theta] = -1
    sparsity = float((latent == 0).sum() / n)
    return latent, sigma, sparsity


def ternary_encode_batch(matrix: np.ndarray, theta_mult: float = BFT_VARIANCE_PRIOR) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized ternary encode of an (N, D) matrix.

    Returns (latents int8 (N,D), sparsity (N,)). Matches ternary_encode_vec
    row-for-row (verified by test_quantizers).

    theta_mult defaults to BFT_VARIANCE_PRIOR (2/9) — the production threshold,
    byte-identical to the TS encoder (verified by the parity test). E7 sweeps it
    to probe the threshold design space; do NOT change the default.
    """
    m32 = np.asarray(matrix, dtype=np.float32).astype(np.float64)
    n_rows, n_dim = m32.shape
    if n_dim == 0:
        return np.zeros((n_rows, 0), dtype=np.int8), np.ones(n_rows)

    mean = m32.mean(axis=1, keepdims=True)
    sigma = np.sqrt(((m32 - mean) ** 2).mean(axis=1, keepdims=True))
    theta = theta_mult * sigma
    centered = m32 - mean

    latent = np.zeros((n_rows, n_dim), dtype=np.int8)
    latent[centered > theta] = 1
    latent[centered < -theta] = -1
    # Rows with sigma==0 -> all zeros (theta==0, strict ineq keeps them 0). Correct.
    sparsity = (latent == 0).mean(axis=1)
    return latent, sparsity


def sign_encode_batch(matrix: np.ndarray) -> np.ndarray:
    """Adversarial control: 1-bit sign binarization {-1,+1}, mean-centered, NO zero band.

    Tie rule: centered >= 0 -> +1. This is the cheapest sensible baseline; TSQ
    must beat it for its zero band to justify its existence.
    """
    m = np.asarray(matrix, dtype=np.float32).astype(np.float64)
    mean = m.mean(axis=1, keepdims=True)
    centered = m - mean
    return np.where(centered >= 0.0, 1, -1).astype(np.int8)


def int8_encode_batch(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Control: per-vector symmetric scalar quantization to int8.

    Returns (q int8 (N,D), scale (N,)). Dequant = q * scale.
    """
    m = np.asarray(matrix, dtype=np.float32).astype(np.float64)
    amax = np.abs(m).max(axis=1, keepdims=True)
    amax[amax == 0.0] = 1.0  # avoid div0; constant vector -> all zeros
    scale = amax / 127.0
    q = np.clip(np.round(m / scale), -127, 127).astype(np.int8)
    return q, scale.squeeze(axis=1)
