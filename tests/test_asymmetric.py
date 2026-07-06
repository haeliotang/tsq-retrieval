"""E8: asymmetric (float query x ternary corpus) scoring."""

import numpy as np

from tsq_retrieval import embed, harness, quantizers, rank
from tsq_retrieval.fixture import build_fixture


def test_asymmetric_ranks_ternary_corpus_with_float_query():
    # asymmetric = float query x ternary corpus (corpus storage unchanged).
    rng = np.random.default_rng(0)
    c = rng.standard_normal((100, 64)).astype(np.float32)
    q = rng.standard_normal((8, 64)).astype(np.float32)
    cids = [f"c{i}" for i in range(100)]
    qids = [f"q{i}" for i in range(8)]
    c_tr, _ = quantizers.ternary_encode_batch(c)
    asym = rank.rank_all(q.astype(float), c_tr.astype(float), qids, cids, top_k=10)
    assert all(len(asym[qid]) == 10 for qid in qids)


def test_harness_asymmetric_structure():
    cids, ctxt, qids, qtxt, qrels = build_fixture()
    c = embed.embed_texts(ctxt, use_fixture=True)
    q = embed.embed_texts(qtxt, use_fixture=True)
    out = harness.run_asymmetric_matrix(q, c, qids, cids, qrels, baseline_range=(0.0, 1.0))
    for s in ("float", "tsq_sym", "tsq_asym", "sign_sym", "sign_asym", "int8_asym"):
        assert s in out["methods"]
        assert 0.0 <= out["methods"][s]["ndcg@10"] <= 1.0
    # asym and sym share the SAME corpus storage (ternary)
    assert out["methods"]["tsq_asym"]["bytes_per_vector"] == out["methods"]["tsq_sym"]["bytes_per_vector"]
    assert out["verdict"] in (
        "ASYMMETRIC_RESCUES_SINGLE_STAGE",
        "ASYMMETRIC_HELPS_INSUFFICIENT",
        "NO_ASYMMETRIC_BENEFIT",
    )


def test_asymmetric_not_worse_than_symmetric_on_fixture():
    # more query information should not hurt nDCG in expectation
    cids, ctxt, qids, qtxt, qrels = build_fixture()
    c = embed.embed_texts(ctxt, use_fixture=True)
    q = embed.embed_texts(qtxt, use_fixture=True)
    out = harness.run_asymmetric_matrix(q, c, qids, cids, qrels, baseline_range=(0.0, 1.0))
    assert out["methods"]["tsq_asym"]["ndcg@10"] >= out["methods"]["tsq_sym"]["ndcg@10"] - 1e-6
