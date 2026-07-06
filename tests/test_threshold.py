"""E7: threshold knob behavior + sweep harness sanity."""

import numpy as np

from tsq_retrieval import embed, harness, quantizers
from tsq_retrieval.fixture import build_fixture


def test_default_theta_unchanged():
    # default theta_mult must equal the production (2/9) encoder (parity-preserving)
    rng = np.random.default_rng(0)
    m = rng.standard_normal((20, 64)).astype(np.float32)
    a, sa = quantizers.ternary_encode_batch(m)
    b, sb = quantizers.ternary_encode_batch(m, theta_mult=quantizers.BFT_VARIANCE_PRIOR)
    assert np.array_equal(a, b) and np.allclose(sa, sb)


def test_higher_theta_more_zeros():
    rng = np.random.default_rng(1)
    m = rng.standard_normal((30, 128)).astype(np.float32)
    _, s_low = quantizers.ternary_encode_batch(m, theta_mult=0.05)
    _, s_high = quantizers.ternary_encode_batch(m, theta_mult=0.75)
    assert s_high.mean() > s_low.mean()


def test_theta_zero_has_almost_no_zeros():
    rng = np.random.default_rng(2)
    m = rng.standard_normal((30, 128)).astype(np.float32)
    _, s0 = quantizers.ternary_encode_batch(m, theta_mult=0.0)
    assert s0.mean() < 0.05  # ~ sign binarization


def test_sweep_harness_structure_and_sanity():
    cids, ctxt, qids, qtxt, qrels = build_fixture()
    c = embed.embed_texts(ctxt, use_fixture=True)
    q = embed.embed_texts(qtxt, use_fixture=True)
    out = harness.run_threshold_sweep(q, c, qids, cids, qrels, baseline_range=(0.0, 1.0))
    assert any(p["is_production"] for p in out["points"])
    assert out["sanity"]["sparsity_monotonic_in_alpha"]["pass"] is True
    assert out["verdict"] in (
        "PRINCIPLED_THRESHOLD_NEAR_OPTIMAL",
        "PRINCIPLED_THRESHOLD_SUBOPTIMAL",
        "NULL_inconclusive",
    )
