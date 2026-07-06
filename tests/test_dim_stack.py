"""E9: stacked compression (PCA + ternary) harness."""

import numpy as np

from tsq_retrieval import embed, harness, storage
from tsq_retrieval.fixture import build_fixture


def test_dim_stack_structure_and_sanity():
    cids, ctxt, qids, qtxt, qrels = build_fixture()
    c = embed.embed_texts(ctxt, use_fixture=True)
    q = embed.embed_texts(qtxt, use_fixture=True)
    out = harness.run_dim_stack_matrix(q, c, qids, cids, qrels, baseline_range=(0.0, 1.0))
    assert "baseline_raw_ternary" in out and out["pca_points"]
    for p in out["pca_points"]:
        assert 0.0 <= p["two_stage_recovery@50"] <= 1.5  # recovery can slightly exceed 1.0
        assert p["compression_x"] > 0
        assert p["resident_bytes_per_vec"] > 0
    assert out["verdict"] in ("COMPRESSION_STACKS", "TERNARY_ALONE_BEST", "NULL_inconclusive")


def test_smaller_dim_more_compression():
    # packed storage shrinks as PCA dim shrinks
    assert storage.ternary_packed_bytes(64) < storage.ternary_packed_bytes(256)


def test_explained_variance_decreases_with_fewer_dims():
    cids, ctxt, qids, qtxt, qrels = build_fixture()
    c = embed.embed_texts(ctxt, use_fixture=True)
    q = embed.embed_texts(qtxt, use_fixture=True)
    out = harness.run_dim_stack_matrix(q, c, qids, cids, qrels, baseline_range=(0.0, 1.0))
    evrs = [p["explained_variance"] for p in out["pca_points"]]  # grid is descending dim
    assert all(evrs[i] >= evrs[i + 1] - 1e-9 for i in range(len(evrs) - 1))
