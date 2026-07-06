"""Sanity gates must fire on broken inputs (negative controls on the harness)."""

import numpy as np

from tsq_retrieval import harness


def _trivial_qrels(qids, cids):
    return {q: {cids[0]: 1} for q in qids}


def test_baseline_ballpark_gate_fails_on_noise():
    # Random embeddings with no signal -> float32 nDCG near floor -> ballpark gate fails.
    rng = np.random.default_rng(0)
    c = rng.standard_normal((200, 64)).astype(np.float32)
    q = rng.standard_normal((30, 64)).astype(np.float32)
    cids = [f"c{i}" for i in range(200)]
    qids = [f"q{i}" for i in range(30)]
    qrels = {qid: {cids[(i * 7) % 200]: 1} for i, qid in enumerate(qids)}
    out = harness.run_matrix(q, c, qids, cids, qrels)
    assert out["sanity"]["baseline_ballpark"]["pass"] is False


def test_sparsity_gate_fails_on_constant_vectors():
    # Constant vectors -> TSQ all-zero -> sparsity 1.0 -> sparsity gate fails.
    c = np.full((100, 64), 0.5, dtype=np.float32)
    q = np.full((10, 64), 0.5, dtype=np.float32)
    cids = [f"c{i}" for i in range(100)]
    qids = [f"q{i}" for i in range(10)]
    qrels = _trivial_qrels(qids, cids)
    out = harness.run_matrix(q, c, qids, cids, qrels)
    assert out["methods"]["tsq"]["sparsity"] == 1.0
    assert out["sanity"]["sparsity_sane"]["pass"] is False
