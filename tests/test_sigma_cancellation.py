"""Prove the decoder's per-vector sigma cancels under cosine.

The mathematical property: L2-normalizing trit*sigma yields exactly the same
unit vector as L2-normalizing the raw trits (the per-vector scalar sigma divides
out). Hence the full cosine similarity matrix is identical. We assert that
directly (the experiment ranks raw trits, so decoding is provably unnecessary).

We do NOT assert identical id-ORDER, because exact score ties are reordered by
floating-point rounding in the two compute paths — a tie-break artifact, not a
property of the encoder.
"""

import numpy as np

from tsq_retrieval import quantizers, rank


def test_sigma_cancellation_equal_similarity_matrix():
    rng = np.random.default_rng(7)
    c = rng.standard_normal((50, 64)).astype(np.float32)
    qv = rng.standard_normal((5, 64)).astype(np.float32)

    c_lat, _ = quantizers.ternary_encode_batch(c)
    q_lat, _ = quantizers.ternary_encode_batch(qv)

    c_sig = np.array([quantizers.ternary_encode_vec(c[i])[1] for i in range(c.shape[0])])
    q_sig = np.array([quantizers.ternary_encode_vec(qv[i])[1] for i in range(qv.shape[0])])
    c_dec = c_lat * c_sig[:, None]
    q_dec = q_lat * q_sig[:, None]

    # Normalized representations must be identical up to float tolerance.
    norm_trit = rank.l2_normalize(c_lat.astype(float))
    norm_dec = rank.l2_normalize(c_dec)
    assert np.allclose(norm_trit, norm_dec, atol=1e-9)

    # Therefore the cosine similarity matrices match.
    sims_trit = rank.l2_normalize(q_lat.astype(float)) @ norm_trit.T
    sims_dec = rank.l2_normalize(q_dec) @ norm_dec.T
    assert np.allclose(sims_trit, sims_dec, atol=1e-9)
