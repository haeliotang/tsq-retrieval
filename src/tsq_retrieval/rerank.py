"""Two-stage retrieval: first-stage top-N candidates -> float32 rerank.

The first stage produces a compressed-index ranking (top-N candidate doc ids).
The reranker rescore those N candidates with exact float32 cosine and re-sorts.
End-to-end metrics are computed on the reranked list.
"""

from __future__ import annotations

import numpy as np

from . import metrics, rank


def first_stage_topn(
    q_repr: np.ndarray,
    c_repr: np.ndarray,
    query_ids: list[str],
    corpus_ids: list[str],
    n: int,
) -> dict[str, list[str]]:
    """First-stage candidate generation: top-N by cosine on the given representation."""
    return rank.rank_all(q_repr, c_repr, query_ids, corpus_ids, top_k=n)


def float_rerank(
    candidates: dict[str, list[str]],
    q_float: np.ndarray,
    c_float: np.ndarray,
    query_ids: list[str],
    corpus_ids: list[str],
) -> dict[str, list[str]]:
    """Rerank each query's candidate set by exact float32 cosine."""
    qn = rank.l2_normalize(q_float)
    cn = rank.l2_normalize(c_float)
    cid_to_row = {cid: i for i, cid in enumerate(corpus_ids)}
    qid_to_row = {qid: i for i, qid in enumerate(query_ids)}
    out: dict[str, list[str]] = {}
    for qid, cand in candidates.items():
        rows = np.array([cid_to_row[c] for c in cand], dtype=np.int64)
        scores = cn[rows] @ qn[qid_to_row[qid]]
        order = np.argsort(-scores, kind="stable")
        out[qid] = [cand[i] for i in order]
    return out


def pipeline_eval(
    q_repr: np.ndarray,
    c_repr: np.ndarray,
    q_float: np.ndarray,
    c_float: np.ndarray,
    query_ids: list[str],
    corpus_ids: list[str],
    qrels: dict[str, dict[str, int]],
    n: int,
) -> dict:
    """Run first-stage top-N (on q_repr/c_repr) -> float rerank, return metrics."""
    cand = first_stage_topn(q_repr, c_repr, query_ids, corpus_ids, n)
    reranked = float_rerank(cand, q_float, c_float, query_ids, corpus_ids)

    pq = metrics.per_query_ndcg(reranked, qrels, 10)
    lo, hi = metrics.bootstrap_ci(pq)
    return {
        "n": n,
        "ndcg@10": float(pq.mean()) if pq.size else 0.0,
        "ndcg@10_ci95": [lo, hi],
        "recall@10": metrics.mean_metric(reranked, qrels, metrics.recall_at_k, 10),
        "first_stage_recall@n": metrics.mean_metric(cand, qrels, metrics.recall_at_k, n),
        "_per_query_ndcg": pq,  # internal, stripped before JSON
    }
