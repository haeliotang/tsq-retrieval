"""Embedding via model2vec static embeddings (numpy+tokenizers, no torch).

3-tier, never blocks:
  1. cached .npz       -> load and return
  2. model2vec         -> encode, cache, return
  3. seeded fixture RNG -> deterministic synthetic embeddings (tests/offline)
"""

from __future__ import annotations

import os

import numpy as np

DEFAULT_MODEL = "minishlab/potion-base-8M"


def fixture_embed(texts: list[str], dim: int = 256, seed: int = 20260618) -> np.ndarray:
    """Deterministic synthetic embeddings: hash each text to a seed, draw Gaussian.

    Texts that share tokens get correlated vectors via a bag-of-hashed-words
    signal, so retrieval is non-trivial but fully reproducible and torch-free.
    """
    rng_dim = dim
    out = np.zeros((len(texts), rng_dim), dtype=np.float32)
    for i, t in enumerate(texts):
        base = np.random.default_rng(seed + (hash(t) & 0xFFFFFFFF)).standard_normal(rng_dim)
        signal = np.zeros(rng_dim, dtype=np.float64)
        for w in t.lower().split():
            wr = np.random.default_rng(seed * 7 + (hash(w) & 0xFFFFFFFF))
            signal += wr.standard_normal(rng_dim)
        vec = base + 2.0 * signal
        out[i] = vec.astype(np.float32)
    return out


def embed_texts(
    texts: list[str],
    cache_path: str | None = None,
    model_name: str = DEFAULT_MODEL,
    use_fixture: bool = False,
) -> np.ndarray:
    if cache_path and os.path.isfile(cache_path):
        with np.load(cache_path) as z:
            return z["emb"].astype(np.float32)

    if use_fixture:
        emb = fixture_embed(texts)
    else:
        from model2vec import StaticModel  # lazy: only when really embedding

        model = StaticModel.from_pretrained(model_name)
        emb = np.asarray(model.encode(texts), dtype=np.float32)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.savez_compressed(cache_path, emb=emb)
    return emb
