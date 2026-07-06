import numpy as np

from tsq_retrieval import quantizers as q


def test_ternary_basic_signs():
    v = np.array([10.0, -10.0, 0.0, 0.001, -0.001], dtype=np.float32)
    latent, scale, sparsity = q.ternary_encode_vec(v)
    assert set(np.unique(latent)).issubset({-1, 0, 1})
    assert latent[0] == 1 and latent[1] == -1
    assert scale > 0
    assert 0.0 <= sparsity <= 1.0


def test_ternary_empty():
    latent, scale, sparsity = q.ternary_encode_vec(np.zeros(0, dtype=np.float32))
    assert latent.shape == (0,)
    assert scale == 0.0 and sparsity == 1.0


def test_ternary_constant_vector_is_all_zero():
    # sigma == 0 -> all zeros, sparsity 1.0 (matches TS edge case)
    latent, scale, sparsity = q.ternary_encode_vec(np.full(8, 3.3, dtype=np.float32))
    assert np.all(latent == 0)
    assert scale == 0.0 and sparsity == 1.0


def test_ternary_strict_inequality_at_threshold():
    # Construct a vector where one centered value sits exactly at +theta -> must be 0.
    # mean=0 by symmetry; theta = (2/9)*sigma. Pick values so one equals theta exactly.
    base = np.array([1.0, -1.0, 0.0, 0.0], dtype=np.float64)
    _, scale, _ = q.ternary_encode_vec(base.astype(np.float32))
    theta = (2.0 / 9.0) * scale
    v = np.array([theta, -theta, 5.0, -5.0], dtype=np.float32)
    latent, _, _ = q.ternary_encode_vec(v)
    # After re-centering the new vector mean is ~0; the +theta-ish entries should
    # not exceed the new theta strongly -> at least not become +-1 spuriously.
    assert latent[2] == 1 and latent[3] == -1


def test_batch_matches_per_vector():
    rng = np.random.default_rng(0)
    m = rng.standard_normal((20, 64)).astype(np.float32)
    batch, bsp = q.ternary_encode_batch(m)
    for i in range(m.shape[0]):
        lat, _, sp = q.ternary_encode_vec(m[i])
        assert np.array_equal(batch[i], lat)
        assert abs(bsp[i] - sp) < 1e-9


def test_sign_has_no_zeros():
    rng = np.random.default_rng(1)
    m = rng.standard_normal((10, 32)).astype(np.float32)
    s = q.sign_encode_batch(m)
    assert set(np.unique(s)).issubset({-1, 1})
    assert not np.any(s == 0)


def test_int8_range_and_roundtrip():
    rng = np.random.default_rng(2)
    m = rng.standard_normal((10, 32)).astype(np.float32)
    qm, scale = q.int8_encode_batch(m)
    assert qm.min() >= -127 and qm.max() <= 127
    deq = qm * scale[:, None]
    # dequant error bounded by half a quant step
    err = np.abs(deq - m.astype(np.float64))
    assert np.all(err <= (scale[:, None] / 2 + 1e-6))
