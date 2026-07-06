from tsq_retrieval import storage


def test_float32_bytes():
    assert storage.float32_bytes(256) == 1024


def test_ternary_packed_5_trits_per_byte():
    assert storage.ternary_packed_bytes(256) == 52  # ceil(256/5)
    assert storage.ternary_packed_bytes(5) == 1
    assert storage.ternary_packed_bytes(6) == 2


def test_ternary_effective_beats_quarter_float():
    dim = 256
    eff = storage.ternary_effective_bytes(dim, sparsity=0.18)
    assert eff < 0.25 * storage.float32_bytes(dim)


def test_sign_and_int8():
    assert storage.sign1bit_bytes(256) == 32  # 256/8
    assert storage.int8_bytes(256) == 260  # codes + 4-byte scale


def test_sparse_cost_lower_when_very_sparse():
    dim = 1000
    dense = storage.ternary_packed_bytes(dim)
    very_sparse = storage.ternary_sparse_bytes(dim, sparsity=0.99)
    assert very_sparse < dense
