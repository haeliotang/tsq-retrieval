"""Two-stage rerank logic + harness sanity."""

import numpy as np

from tsq_retrieval import embed, harness, metrics, rank, rerank
from tsq_retrieval.fixture import build_fixture


def _data():
    cids, ctxt, qids, qtxt, qrels = build_fixture()
    c = embed.embed_texts(ctxt, use_fixture=True)
    q = embed.embed_texts(qtxt, use_fixture=True)
    return q, c, qids, cids, qrels


def test_float_rerank_is_noop_for_float_first_stage():
    # float first-stage candidates reranked by float == direct float ranking (top-N).
    q, c, qids, cids, qrels = _data()
    qf, cf = q.astype(float), c.astype(float)
    n = len(cids)
    cand = rerank.first_stage_topn(rank.l2_normalize(qf), rank.l2_normalize(cf), qids, cids, n)
    reranked = rerank.float_rerank(cand, qf, cf, qids, cids)
    direct = rank.rank_all(qf, cf, qids, cids, top_k=n)
    a = metrics.per_query_ndcg(reranked, qrels, 10).mean()
    b = metrics.per_query_ndcg(direct, qrels, 10).mean()
    assert abs(a - b) < 1e-9


def test_rerank_respects_first_stage_recall_bound():
    q, c, qids, cids, qrels = _data()
    qf, cf = q.astype(float), c.astype(float)
    cand = rerank.first_stage_topn(rank.l2_normalize(qf), rank.l2_normalize(cf), qids, cids, 5)
    reranked = rerank.float_rerank(cand, qf, cf, qids, cids)
    r10 = metrics.mean_metric(reranked, qrels, metrics.recall_at_k, 10)
    rN = metrics.mean_metric(cand, qrels, metrics.recall_at_k, 5)
    assert r10 <= rN + 1e-9


def test_harness_rerank_structure_and_sanity():
    q, c, qids, cids, qrels = _data()
    out = harness.run_rerank_matrix(q, c, qids, cids, qrels)
    for s in ("float", "tsq", "int8", "sign"):
        assert s in out["stages"]
        for n in out["rerank_ns"]:
            cell = out["stages"][s]["by_n"][str(n)]
            assert "_per_query_ndcg" not in cell  # stripped for JSON
            assert 0.0 <= cell["ndcg@10"] <= 1.0
    # sanity: first-stage recall is monotonic (sound, required) and recall-bound holds
    assert out["sanity"]["first_stage_recall_monotonic"]["pass"] is True
    assert out["sanity"]["recall_bound"]["pass"] is True
    # advisory present but non-gating
    assert "reranked_ndcg_monotonic_advisory" in out["sanity"]
    assert out["verdict"] in (
        "TSQ_RERANK_WINS",
        "TSQ_RERANK_LOSES_recall_ceiling_defeats_rerank",
        "NULL_inconclusive",
    )


def test_rerank_recovers_at_least_single_stage_tsq():
    # Reranking TSQ candidates with float must be >= single-stage TSQ nDCG@10
    # (rerank can only reorder within the recalled set in float's favor).
    q, c, qids, cids, qrels = _data()
    out = harness.run_rerank_matrix(q, c, qids, cids, qrels)
    single = harness.run_matrix(q, c, qids, cids, qrels)["methods"]["tsq"]["ndcg@10"]
    best_rerank = max(out["stages"]["tsq"]["by_n"][str(n)]["ndcg@10"] for n in out["rerank_ns"])
    assert best_rerank >= single - 1e-9
