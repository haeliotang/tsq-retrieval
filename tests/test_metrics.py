import numpy as np

from tsq_retrieval import metrics


def test_ndcg_perfect_and_zero():
    rels = {"a": 1, "b": 1, "c": 0}
    assert metrics.ndcg_at_k(["a", "b", "c"], rels, 10) == 1.0
    # all-irrelevant ranking
    assert metrics.ndcg_at_k(["c"], rels, 10) == 0.0


def test_ndcg_known_value():
    # one relevant doc at rank 2: DCG = 1/log2(3); IDCG = 1/log2(2)=1
    rels = {"x": 1}
    val = metrics.ndcg_at_k(["y", "x"], rels, 10)
    assert abs(val - (1.0 / np.log2(3))) < 1e-12


def test_recall_at_k():
    rels = {"a": 1, "b": 1, "c": 1, "d": 0}
    assert metrics.recall_at_k(["a", "b", "x", "y"], rels, 10) == 2 / 3
    assert metrics.recall_at_k(["a", "b", "c"], rels, 10) == 1.0


def test_bootstrap_ci_reproducible_and_bracketing():
    vals = np.array([0.1, 0.5, 0.9, 0.4, 0.6])
    lo1, hi1 = metrics.bootstrap_ci(vals, seed=42)
    lo2, hi2 = metrics.bootstrap_ci(vals, seed=42)
    assert (lo1, hi1) == (lo2, hi2)
    assert lo1 <= vals.mean() <= hi1


def test_paired_bootstrap_diff_sign():
    a = np.array([0.5, 0.6, 0.7, 0.8])
    b = np.array([0.4, 0.5, 0.6, 0.7])  # a strictly > b by 0.1
    pt, lo, hi = metrics.paired_bootstrap_diff_ci(a, b, seed=1)
    assert abs(pt - 0.1) < 1e-9
    assert lo > 0.0
