"""End-to-end: fixture -> full method matrix -> deterministic results, all gates present."""

import numpy as np

from tsq_retrieval import embed, harness
from tsq_retrieval.fixture import build_fixture


def _run():
    cids, ctxt, qids, qtxt, qrels = build_fixture()
    c = embed.embed_texts(ctxt, use_fixture=True)
    q = embed.embed_texts(qtxt, use_fixture=True)
    return harness.run_matrix(q, c, qids, cids, qrels)


def test_matrix_has_all_methods_and_gates():
    out = _run()
    for m in ("float32", "tsq", "sign", "int8"):
        assert m in out["methods"]
        r = out["methods"][m]
        assert 0.0 <= r["ndcg@10"] <= 1.0
        assert r["bytes_per_vector"] > 0
    for g in ("G1_retention", "G2_beat_sign", "G3_materiality"):
        assert g in out["gates"]
        assert "pass" in out["gates"][g]
    assert out["verdict"] in (
        "TSQ_WINS",
        "TSQ_LOSES_negative_zero_band_adds_nothing",
        "NULL_inconclusive",
    )


def test_deterministic_across_runs():
    a = _run()
    b = _run()
    assert a == b


def test_float32_is_strong_on_fixture():
    # sanity: the synthetic retrieval task is learnable (topic-clustered)
    out = _run()
    assert out["methods"]["float32"]["ndcg@10"] > 0.3


def test_tsq_materiality_holds():
    out = _run()
    f32 = out["methods"]["float32"]["bytes_per_vector"]
    tsq = out["methods"]["tsq"]["bytes_per_vector"]
    assert tsq < f32
