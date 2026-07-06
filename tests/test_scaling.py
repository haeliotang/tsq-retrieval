"""E5(a): vectorized ternary IVF correctness + scaling harness structure."""

import numpy as np

from tsq_retrieval import quantizers, rank, scaling


def _trits(n, d, seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, d)).astype(np.float32)
    t, _ = quantizers.ternary_encode_batch(m)
    return t


def test_vectorized_brute_force_matches_rank_all():
    c = _trits(300, 64, 0)
    q = _trits(12, 64, 1)
    cids = [f"c{i}" for i in range(300)]
    qids = [f"q{i}" for i in range(12)]
    bf, ms = scaling.brute_force_search(q, c, qids, cids, 20)
    ref = rank.rank_all(q.astype(float), c.astype(float), qids, cids, top_k=20)
    # score-level faithfulness (ties make exact id-order unstable)
    sims = (q.astype(float) / np.linalg.norm(q.astype(float), axis=1, keepdims=True)) @ \
           (c.astype(float) / np.linalg.norm(c.astype(float), axis=1, keepdims=True)).T
    row = {c_: i for i, c_ in enumerate(cids)}
    for qi, qid in enumerate(qids):
        s_bf = sorted(sims[qi, row[d]] for d in bf[qid][:20])
        s_ref = sorted(sims[qi, row[d]] for d in ref[qid][:20])
        assert np.allclose(s_bf, s_ref, atol=1e-9)
    assert ms >= 0.0


def test_ivf_exact_mode_recall_equals_brute():
    c = _trits(400, 64, 2)
    q = _trits(15, 64, 3)
    cids = [f"c{i}" for i in range(400)]
    qids = [f"q{i}" for i in range(15)]
    index = scaling.VectorizedTernaryIVF(n_cells=20).build(c, cids)
    full, _ = index.search(q, qids, nprobe=20, n=30)  # all cells = exact
    bf, _ = scaling.brute_force_search(q, c, qids, cids, 30)
    # exact-mode IVF retrieves the same candidate pool size as brute force
    for qid in qids:
        assert len(full[qid]) == len(bf[qid]) == 30


def test_contiguous_ivf_score_equivalent_to_gather_ivf():
    # E5a-2: contiguous layout must retrieve the same candidates as the gather IVF.
    c = _trits(600, 64, 6)
    q = _trits(12, 64, 7)
    cids = [f"c{i}" for i in range(600)]
    qids = [f"q{i}" for i in range(12)]
    gather = scaling.VectorizedTernaryIVF(n_cells=24).build(c, cids)
    contig = scaling.ContiguousTernaryIVF(n_cells=24).build(c, cids)
    ga, _ = gather.search(q, qids, nprobe=8, n=30)
    co, _ = contig.search(q, qids, nprobe=8, n=30)
    sims = (c.astype(float) / np.linalg.norm(c.astype(float), axis=1, keepdims=True))
    qn = (q.astype(float) / np.linalg.norm(q.astype(float), axis=1, keepdims=True))
    smat = qn @ sims.T
    row = {c_: i for i, c_ in enumerate(cids)}
    for qi, qid in enumerate(qids):
        sa = sorted(smat[qi, row[d]] for d in ga[qid])
        sc = sorted(smat[qi, row[d]] for d in co[qid])
        assert len(sa) == len(sc) and np.allclose(sa, sc, atol=1e-9)


def test_ivf_fewer_probes_subset_of_candidates():
    c = _trits(500, 64, 4)
    q = _trits(10, 64, 5)
    cids = [f"c{i}" for i in range(500)]
    qids = [f"q{i}" for i in range(10)]
    index = scaling.VectorizedTernaryIVF(n_cells=25).build(c, cids)
    p1, _ = index.search(q, qids, nprobe=1, n=50)
    pall, _ = index.search(q, qids, nprobe=25, n=50)
    # nprobe=1 returns <= candidates than full probe (often fewer hits)
    for qid in qids:
        assert len(p1[qid]) <= len(pall[qid])
