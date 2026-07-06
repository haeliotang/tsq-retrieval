"""E4 ANN harness: faiss HNSW first stage + float rerank.

Skips if faiss is unavailable (it is an optional dep, like model2vec).
"""

import numpy as np
import pytest

from tsq_retrieval import embed, harness
from tsq_retrieval.fixture import build_fixture

faiss = pytest.importorskip("faiss")


def _data():
    cids, ctxt, qids, qtxt, qrels = build_fixture()
    c = embed.embed_texts(ctxt, use_fixture=True)
    q = embed.embed_texts(qtxt, use_fixture=True)
    return q, c, qids, cids, qrels


def test_ann_harness_structure_and_sanity():
    q, c, qids, cids, qrels = _data()
    out = harness.run_ann_matrix(q, c, qids, cids, qrels, baseline_range=(0.0, 1.0))
    for s in ("float", "tsq", "int8", "sign"):
        assert s in out["stages"]
        for n in out["ann_ns"]:
            cell = out["stages"][s]["by_n"][str(n)]
            assert 0.0 <= cell["ndcg@10"] <= 1.0
            assert cell["mean_query_ms"] >= 0.0
    # SOUND sanity: ANN recall can never exceed exact recall
    assert out["sanity"]["ann_le_exact_recall"]["pass"] is True
    assert out["verdict"] in ("ANN_SURVIVES", "ANN_BREAKS_TSQ", "NULL_inconclusive")


def test_ann_recall_never_exceeds_exact():
    q, c, qids, cids, qrels = _data()
    out = harness.run_ann_matrix(q, c, qids, cids, qrels, baseline_range=(0.0, 1.0))
    for s in ("float", "tsq", "int8", "sign"):
        for n in out["ann_ns"]:
            cell = out["stages"][s]["by_n"][str(n)]
            assert cell["ann_first_stage_recall@n"] <= cell["exact_first_stage_recall@n"] + 1e-6


def test_compressed_index_bytes_ordering():
    q, c, qids, cids, qrels = _data()
    out = harness.run_ann_matrix(q, c, qids, cids, qrels, baseline_range=(0.0, 1.0))
    mem = out["compressed_index_bytes_per_vec"]
    # binary < int8 < float; ternary has no native faiss index
    assert mem["sign_binary"] < mem["int8_sq8"] < mem["float_flat"]
    assert mem["tsq_ternary"] is None
