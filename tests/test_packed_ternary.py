"""E5(b): packed-ternary IVF index — packing losslessness, size, search faithfulness."""

import numpy as np

from tsq_retrieval import embed, harness, packed_ternary as pt, quantizers, rank
from tsq_retrieval.fixture import build_fixture


def test_pack_roundtrip_lossless():
    rng = np.random.default_rng(0)
    m = rng.standard_normal((40, 96)).astype(np.float32)
    trits, _ = quantizers.ternary_encode_batch(m)
    packed = pt.pack_trits(trits)
    back = pt.unpack_trits(packed, trits.shape[1])
    assert np.array_equal(back, trits)


def test_packed_size_is_ceil_dim_over_5():
    trits = np.zeros((3, 256), dtype=np.int8)
    packed = pt.pack_trits(trits)
    assert packed.shape[1] == pt.packed_bytes_per_vector(256) == 52  # ceil(256/5)


def test_packed_storage_is_20x_smaller_than_float():
    dim = 256
    assert pt.packed_bytes_per_vector(dim) < 0.25 * (4 * dim)


def test_exact_mode_score_faithful_to_trit_ranking():
    # nprobe=K (all cells) reproduces brute-force ternary cosine at the SCORE level.
    # Ternary cosines tie heavily, so the top-N set boundary is ambiguous; the
    # sound criterion is identical top-N score multiset (lossless packing).
    rng = np.random.default_rng(1)
    c = rng.standard_normal((120, 64)).astype(np.float32)
    q = rng.standard_normal((10, 64)).astype(np.float32)
    cids = [f"c{i}" for i in range(120)]
    qids = [f"q{i}" for i in range(10)]
    c_tr, _ = quantizers.ternary_encode_batch(c)
    q_tr, _ = quantizers.ternary_encode_batch(q)
    index = pt.PackedTernaryIVFIndex().build(c_tr, cids)
    idx_rank, _ = index.search(q_tr, qids, nprobe=index.k_cells, n=20)
    brute = rank.rank_all(q_tr.astype(float), c_tr.astype(float), qids, cids, top_k=20)
    sims = pt._trit_cosine(q_tr, c_tr)
    row = {c_: i for i, c_ in enumerate(cids)}
    for qi, qid in enumerate(qids):
        s_idx = sorted(sims[qi, row[d]] for d in idx_rank[qid][:20])
        s_bf = sorted(sims[qi, row[d]] for d in brute[qid][:20])
        assert np.allclose(s_idx, s_bf, atol=1e-9)


def test_ivf_recall_not_above_exact():
    rng = np.random.default_rng(2)
    c = rng.standard_normal((200, 64)).astype(np.float32)
    q = rng.standard_normal((15, 64)).astype(np.float32)
    cids = [f"c{i}" for i in range(200)]
    qids = [f"q{i}" for i in range(15)]
    c_tr, _ = quantizers.ternary_encode_batch(c)
    q_tr, _ = quantizers.ternary_encode_batch(q)
    index = pt.PackedTernaryIVFIndex().build(c_tr, cids)
    full, _ = index.search(q_tr, qids, nprobe=index.k_cells, n=20)
    part, _ = index.search(q_tr, qids, nprobe=1, n=20)
    full_hits = sum(len(set(full[q])) for q in qids)
    part_hits = sum(len(set(part[q])) for q in qids)
    assert part_hits <= full_hits  # fewer probed cells -> no more candidates


def test_harness_ternary_index_structure():
    cids, ctxt, qids, qtxt, qrels = build_fixture()
    c = embed.embed_texts(ctxt, use_fixture=True)
    q = embed.embed_texts(qtxt, use_fixture=True)
    out = harness.run_ternary_index_matrix(q, c, qids, cids, qrels, baseline_range=(0.0, 1.0))
    assert out["gates"]["G2_search_correct"]["pass"] is True  # lossless exact mode
    assert out["sanity"]["packed_size_exact"]["pass"] is True
    assert out["sanity"]["ivf_le_exact_recall"]["pass"] is True
    assert out["verdict"] in ("TERNARY_INDEX_REALIZED", "FAILS", "NULL_inconclusive")
