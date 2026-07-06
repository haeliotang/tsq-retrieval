"""Experiment harness: run the full method matrix, apply sanity gates, emit verdict.

Deterministic given embeddings: no RNG except the fixed-seed bootstrap.
"""

from __future__ import annotations

import math

import numpy as np

from . import ann, metrics, packed_ternary, quantizers, rank, rerank, scaling, storage

K_PRIMARY = 10
TOP_K = 100

# Frozen decision-rule constants (mirror prereg.md §4).
G1_RETENTION = 0.95
G2_MARGIN = 0.01
G3_MATERIALITY = 0.25
SPARSITY_LO, SPARSITY_HI = 0.10, 0.30
# SciFact-calibrated "is the pipeline working" bracket. Dataset-specific; callers
# pass a preregistered range for other datasets (e.g. NFCorpus).
BASELINE_LO, BASELINE_HI = 0.45, 0.80


def _repr_vectors(method: str, q_emb: np.ndarray, c_emb: np.ndarray):
    """Return (query_repr, corpus_repr, sparsity_or_None) for a method."""
    if method == "float32":
        return q_emb.astype(np.float64), c_emb.astype(np.float64), None
    if method == "tsq":
        ql, qs = quantizers.ternary_encode_batch(q_emb)
        cl, cs = quantizers.ternary_encode_batch(c_emb)
        sparsity = float(np.concatenate([qs, cs]).mean())
        return ql.astype(np.float64), cl.astype(np.float64), sparsity
    if method == "sign":
        qs_ = quantizers.sign_encode_batch(q_emb)
        cs_ = quantizers.sign_encode_batch(c_emb)
        return qs_.astype(np.float64), cs_.astype(np.float64), 0.0
    if method == "int8":
        qq, qsc = quantizers.int8_encode_batch(q_emb)
        cq, csc = quantizers.int8_encode_batch(c_emb)
        # dequantize for cosine ranking
        return (qq * qsc[:, None]).astype(np.float64), (cq * csc[:, None]).astype(np.float64), None
    raise ValueError(method)


def run_matrix(
    q_emb: np.ndarray,
    c_emb: np.ndarray,
    query_ids: list[str],
    corpus_ids: list[str],
    qrels: dict[str, dict[str, int]],
    baseline_range: tuple[float, float] = (BASELINE_LO, BASELINE_HI),
) -> dict:
    dim = c_emb.shape[1]
    methods = ["float32", "tsq", "sign", "int8"]
    results: dict[str, dict] = {}
    per_query_ndcg: dict[str, np.ndarray] = {}

    for m in methods:
        qr, cr, sparsity = _repr_vectors(m, q_emb, c_emb)
        rankings = rank.rank_all(qr, cr, query_ids, corpus_ids, top_k=TOP_K)
        pq = metrics.per_query_ndcg(rankings, qrels, K_PRIMARY)
        per_query_ndcg[m] = pq
        ndcg = float(pq.mean()) if pq.size else 0.0
        lo, hi = metrics.bootstrap_ci(pq)

        if m == "float32":
            byts = storage.float32_bytes(dim)
        elif m == "tsq":
            byts = storage.ternary_effective_bytes(dim, sparsity)
        elif m == "sign":
            byts = storage.sign1bit_bytes(dim)
        else:
            byts = storage.int8_bytes(dim)

        results[m] = {
            "ndcg@10": ndcg,
            "ndcg@10_ci95": [lo, hi],
            "recall@10": metrics.mean_metric(rankings, qrels, metrics.recall_at_k, 10),
            "recall@100": metrics.mean_metric(rankings, qrels, metrics.recall_at_k, 100),
            "bytes_per_vector": byts,
            "sparsity": sparsity,
        }

    # Paired bootstrap on TSQ - sign (aligned per-query).
    t_pt, t_lo, t_hi = metrics.paired_bootstrap_diff_ci(per_query_ndcg["tsq"], per_query_ndcg["sign"])

    N = results["float32"]["ndcg@10"]
    T = results["tsq"]["ndcg@10"]
    f32_bytes = results["float32"]["bytes_per_vector"]
    tsq_bytes = results["tsq"]["bytes_per_vector"]

    gates = {
        "G1_retention": {
            "value": (T / N) if N > 0 else 0.0,
            "threshold": G1_RETENTION,
            "pass": bool(N > 0 and (T / N) >= G1_RETENTION),
        },
        "G2_beat_sign": {
            "diff_point": t_pt,
            "diff_ci95": [t_lo, t_hi],
            "margin": G2_MARGIN,
            "pass": bool(t_pt >= G2_MARGIN and t_lo > 0.0),
        },
        "G3_materiality": {
            "ratio": (tsq_bytes / f32_bytes) if f32_bytes else 1.0,
            "threshold": G3_MATERIALITY,
            "pass": bool(f32_bytes > 0 and (tsq_bytes / f32_bytes) <= G3_MATERIALITY),
        },
    }

    # Sanity gates.
    sparsity = results["tsq"]["sparsity"]
    sanity = {
        "baseline_ballpark": {
            "value": N,
            "range": [baseline_range[0], baseline_range[1]],
            "pass": bool(baseline_range[0] <= N <= baseline_range[1]),
        },
        "sparsity_sane": {
            "value": sparsity,
            "range": [SPARSITY_LO, SPARSITY_HI],
            "pass": bool(SPARSITY_LO <= sparsity <= SPARSITY_HI),
        },
    }

    verdict = _verdict(gates, t_pt)

    return {
        "k_primary": K_PRIMARY,
        "n_queries_scored": int(per_query_ndcg["float32"].size),
        "dim": int(dim),
        "methods": results,
        "gates": gates,
        "sanity": sanity,
        "verdict": verdict,
    }


def _verdict(gates: dict, beat_sign_point: float) -> str:
    if beat_sign_point < gates["G2_beat_sign"]["margin"]:
        return "TSQ_LOSES_negative_zero_band_adds_nothing"
    if gates["G1_retention"]["pass"] and gates["G2_beat_sign"]["pass"] and gates["G3_materiality"]["pass"]:
        return "TSQ_WINS"
    return "NULL_inconclusive"


# --- Two-stage rerank experiment (prereg_rerank.md) ---

RERANK_NS = [50, 100, 200]
RECOVERY_GATE = 0.95
LOSS_GATE = 0.90
PARETO_MARGIN = 0.01


def run_rerank_matrix(
    q_emb: np.ndarray,
    c_emb: np.ndarray,
    query_ids: list[str],
    corpus_ids: list[str],
    qrels: dict[str, dict[str, int]],
    baseline_range: tuple[float, float] = (BASELINE_LO, BASELINE_HI),
) -> dict:
    """First-stage {float,tsq,int8,sign} -> float rerank, for N in RERANK_NS."""
    dim = c_emb.shape[1]
    q_float = q_emb.astype(np.float64)
    c_float = c_emb.astype(np.float64)

    stages = ["float", "tsq", "int8", "sign"]
    bytes_per = {
        "float": storage.float32_bytes(dim),
        "int8": storage.int8_bytes(dim),
        "sign": storage.sign1bit_bytes(dim),
    }

    F = float(metrics.per_query_ndcg(
        rank.rank_all(q_float, c_float, query_ids, corpus_ids, top_k=max(RERANK_NS)),
        qrels, K_PRIMARY,
    ).mean())

    results: dict[str, dict] = {}
    pq_store: dict[tuple[str, int], np.ndarray] = {}
    tsq_sparsity = None

    for s in stages:
        qr, cr, sparsity = _repr_vectors("float32" if s == "float" else s, q_emb, c_emb)
        if s == "tsq":
            tsq_sparsity = sparsity
            bytes_per["tsq"] = storage.ternary_effective_bytes(dim, sparsity)
        per_n = {}
        for n in RERANK_NS:
            ev = rerank.pipeline_eval(qr, cr, q_float, c_float, query_ids, corpus_ids, qrels, n)
            pq_store[(s, n)] = ev.pop("_per_query_ndcg")
            per_n[str(n)] = ev
        results[s] = {"bytes_per_vector": bytes_per[s], "by_n": per_n, "sparsity": sparsity}

    # Gates.
    def recovery(stage, n):
        return results[stage]["by_n"][str(n)]["ndcg@10"] / F if F > 0 else 0.0

    tsq_recovery = {n: recovery("tsq", n) for n in RERANK_NS}
    g1_n = next((n for n in RERANK_NS if tsq_recovery[n] >= RECOVERY_GATE), None)

    tsq_bytes = bytes_per["tsq"]
    f32_bytes = bytes_per["float"]
    int8_bytes = bytes_per["int8"]

    if g1_n is not None:
        diff_pt, diff_lo, diff_hi = metrics.paired_bootstrap_diff_ci(
            pq_store[("tsq", g1_n)], pq_store[("int8", g1_n)]
        )
        g3_pass = bool(tsq_bytes < int8_bytes and diff_pt >= -PARETO_MARGIN)
        g3_detail = {"n": g1_n, "diff_vs_int8": diff_pt, "diff_ci95": [diff_lo, diff_hi]}
    else:
        g3_pass = False
        g3_detail = {"n": None, "diff_vs_int8": None, "diff_ci95": None}

    gates = {
        "G1_recovery": {
            "recovery_by_n": tsq_recovery,
            "threshold": RECOVERY_GATE,
            "first_passing_n": g1_n,
            "pass": bool(g1_n is not None),
        },
        "G2_materiality": {
            "ratio": tsq_bytes / f32_bytes if f32_bytes else 1.0,
            "threshold": G3_MATERIALITY,
            "pass": bool(f32_bytes > 0 and tsq_bytes / f32_bytes <= G3_MATERIALITY),
        },
        "G3_pareto_vs_int8": {**g3_detail, "pass": g3_pass},
    }

    # Sanity. See amendment_A_rerank_sanity.md: the REQUIRED monotonicity check
    # is on first-stage recall@N (a guaranteed property), NOT on reranked nDCG@10
    # (which is not monotonic in N under cosine-score ties — tie-break noise).
    # Reranked-nDCG monotonicity is kept as a NON-GATING advisory, tolerant to
    # noise = the largest per-cell bootstrap CI half-width.
    ci_halfwidths = [
        (results[s]["by_n"][str(n)]["ndcg@10_ci95"][1] - results[s]["by_n"][str(n)]["ndcg@10_ci95"][0]) / 2
        for s in stages
        for n in RERANK_NS
    ]
    noise_tol = max(ci_halfwidths) if ci_halfwidths else 0.0
    sanity = {
        "first_stage_recall_monotonic": {  # required, sound (recall@N is non-decreasing in N)
            "pass": all(
                results[s]["by_n"][str(RERANK_NS[i])]["first_stage_recall@n"]
                <= results[s]["by_n"][str(RERANK_NS[i + 1])]["first_stage_recall@n"] + 1e-9
                for s in stages
                for i in range(len(RERANK_NS) - 1)
            )
        },
        "baseline_ballpark": {
            "value": F,
            "range": [baseline_range[0], baseline_range[1]],
            "pass": bool(baseline_range[0] <= F <= baseline_range[1]),
        },
        "recall_bound": {
            # end-to-end recall@10 <= first-stage recall@n, all (s,n)
            "pass": all(
                results[s]["by_n"][str(n)]["recall@10"]
                <= results[s]["by_n"][str(n)]["first_stage_recall@n"] + 1e-9
                for s in stages
                for n in RERANK_NS
            )
        },
        "reranked_ndcg_monotonic_advisory": {  # NON-gating; noise-tolerant diagnostic
            "noise_tol": noise_tol,
            "pass": all(
                results[s]["by_n"][str(RERANK_NS[i])]["ndcg@10"]
                <= results[s]["by_n"][str(RERANK_NS[i + 1])]["ndcg@10"] + noise_tol
                for s in stages
                for i in range(len(RERANK_NS) - 1)
            ),
        },
    }

    verdict = _rerank_verdict(gates, tsq_recovery)

    return {
        "k_primary": K_PRIMARY,
        "n_queries_scored": int(pq_store[("float", RERANK_NS[0])].size),
        "dim": int(dim),
        "float_full_ndcg@10": F,
        "tsq_sparsity": tsq_sparsity,
        "rerank_ns": RERANK_NS,
        "stages": results,
        "gates": gates,
        "sanity": sanity,
        "verdict": verdict,
    }


def _rerank_verdict(gates: dict, tsq_recovery: dict) -> str:
    if tsq_recovery[max(tsq_recovery)] < LOSS_GATE:
        return "TSQ_RERANK_LOSES_recall_ceiling_defeats_rerank"
    if gates["G1_recovery"]["pass"] and gates["G2_materiality"]["pass"] and gates["G3_pareto_vs_int8"]["pass"]:
        return "TSQ_RERANK_WINS"
    return "NULL_inconclusive"


# --- E4: two-stage WIN under a real ANN (faiss HNSW) first stage ---

ANN_NS = [50, 100]
ANN_RECOVERY_GATE = 0.95
ANN_RECALL_FIDELITY = 0.95
ANN_LOSS_GATE = 0.90


def run_ann_matrix(
    q_emb: np.ndarray,
    c_emb: np.ndarray,
    query_ids: list[str],
    corpus_ids: list[str],
    qrels: dict[str, dict[str, int]],
    baseline_range: tuple[float, float] = (BASELINE_LO, BASELINE_HI),
) -> dict:
    q_float = q_emb.astype(np.float64)
    c_float = c_emb.astype(np.float64)
    stages = ["float", "tsq", "int8", "sign"]

    F = float(metrics.per_query_ndcg(
        rank.rank_all(q_float, c_float, query_ids, corpus_ids, top_k=max(ANN_NS)),
        qrels, K_PRIMARY,
    ).mean())

    # brute-force latency baseline (float repr, largest N)
    bf_ms = ann.brute_force_latency(q_float, c_float, max(ANN_NS))

    results: dict[str, dict] = {}
    pq_store: dict[tuple[str, int], np.ndarray] = {}
    for s in stages:
        qr, cr, _sp = _repr_vectors("float32" if s == "float" else s, q_emb, c_emb)
        index, build_ms = ann.build_hnsw(cr)
        per_n = {}
        for n in ANN_NS:
            cand, q_ms = ann.hnsw_search(index, qr, query_ids, corpus_ids, n)
            reranked = rerank.float_rerank(cand, q_float, c_float, query_ids, corpus_ids)
            pq = metrics.per_query_ndcg(reranked, qrels, K_PRIMARY)
            pq_store[(s, n)] = pq
            # exact first-stage recall@n for fidelity
            exact_cand = rerank.first_stage_topn(qr, cr, query_ids, corpus_ids, n)
            per_n[str(n)] = {
                "n": n,
                "ndcg@10": float(pq.mean()) if pq.size else 0.0,
                "recovery": (float(pq.mean()) / F) if F > 0 else 0.0,
                "ann_first_stage_recall@n": metrics.mean_metric(cand, qrels, metrics.recall_at_k, n),
                "exact_first_stage_recall@n": metrics.mean_metric(exact_cand, qrels, metrics.recall_at_k, n),
                "mean_query_ms": q_ms,
            }
        results[s] = {"build_ms": build_ms, "by_n": per_n}

    # Gates (TSQ).
    tsq_recovery = {n: results["tsq"]["by_n"][str(n)]["recovery"] for n in ANN_NS}
    g1_n = next((n for n in ANN_NS if tsq_recovery[n] >= ANN_RECOVERY_GATE), None)
    if g1_n is not None:
        cell = results["tsq"]["by_n"][str(g1_n)]
        fidelity = (
            cell["ann_first_stage_recall@n"] / cell["exact_first_stage_recall@n"]
            if cell["exact_first_stage_recall@n"] > 0 else 0.0
        )
        g2_pass = bool(fidelity >= ANN_RECALL_FIDELITY)
    else:
        fidelity, g2_pass = None, False

    tsq_ann_ms = results["tsq"]["by_n"][str(max(ANN_NS))]["mean_query_ms"]
    gates = {
        "G1_win_survives": {"recovery_by_n": tsq_recovery, "first_passing_n": g1_n, "threshold": ANN_RECOVERY_GATE, "pass": bool(g1_n is not None)},
        "G2_recall_fidelity": {"n": g1_n, "ann_over_exact": fidelity, "threshold": ANN_RECALL_FIDELITY, "pass": g2_pass},
        "G3_latency_descriptive": {"hnsw_mean_query_ms": tsq_ann_ms, "brute_force_mean_query_ms": bf_ms, "speedup": (bf_ms / tsq_ann_ms) if tsq_ann_ms > 0 else None, "gating": False},
    }

    sanity = {
        "ann_le_exact_recall": {
            "pass": all(
                results[s]["by_n"][str(n)]["ann_first_stage_recall@n"]
                <= results[s]["by_n"][str(n)]["exact_first_stage_recall@n"] + 1e-6
                for s in stages for n in ANN_NS
            )
        },
        "baseline_ballpark": {"value": F, "range": [baseline_range[0], baseline_range[1]], "pass": bool(baseline_range[0] <= F <= baseline_range[1])},
    }

    # Compressed-index memory (descriptive, prereg §7).
    mem = ann.compressed_index_bytes(c_float)

    verdict = _ann_verdict(gates, tsq_recovery)
    return {
        "k_primary": K_PRIMARY,
        "n_queries_scored": int(pq_store[("float", ANN_NS[0])].size),
        "dim": int(c_emb.shape[1]),
        "float_full_ndcg@10": F,
        "ann_ns": ANN_NS,
        "hnsw_params": {"M": ann.HNSW_M, "efConstruction": ann.HNSW_EF_CONSTRUCTION, "efSearch": ann.HNSW_EF_SEARCH},
        "stages": results,
        "compressed_index_bytes_per_vec": mem,
        "gates": gates,
        "sanity": sanity,
        "verdict": verdict,
    }


def _ann_verdict(gates: dict, tsq_recovery: dict) -> str:
    if tsq_recovery[max(tsq_recovery)] < ANN_LOSS_GATE:
        return "ANN_BREAKS_TSQ"
    if gates["G1_win_survives"]["pass"] and gates["G2_recall_fidelity"]["pass"]:
        return "ANN_SURVIVES"
    return "NULL_inconclusive"


# --- E5(b): storage-realized, queryable ternary index ---

TIDX_NS = [50, 100]
TIDX_NPROBE = [1, 4, 8, 16, 32]  # plus K (all cells) appended at runtime for exact mode
TIDX_RECOVERY_GATE = 0.95
TIDX_LOSS_GATE = 0.90


def run_ternary_index_matrix(
    q_emb: np.ndarray,
    c_emb: np.ndarray,
    query_ids: list[str],
    corpus_ids: list[str],
    qrels: dict[str, dict[str, int]],
    baseline_range: tuple[float, float] = (BASELINE_LO, BASELINE_HI),
) -> dict:
    dim = c_emb.shape[1]
    q_float = q_emb.astype(np.float64)
    c_float = c_emb.astype(np.float64)

    q_trits, _ = quantizers.ternary_encode_batch(q_emb)
    c_trits, _ = quantizers.ternary_encode_batch(c_emb)

    index = packed_ternary.PackedTernaryIVFIndex().build(c_trits, corpus_ids)
    K = index.k_cells
    nprobes = sorted(set(TIDX_NPROBE + [K]))

    F = float(metrics.per_query_ndcg(
        rank.rank_all(q_float, c_float, query_ids, corpus_ids, top_k=max(TIDX_NS)),
        qrels, K_PRIMARY,
    ).mean())

    # G1 storage.
    resident = index.resident_bytes_per_vector()
    f32_bytes = storage.float32_bytes(dim)

    # G2 parity: exact mode (nprobe=K) is faithful to brute-force trit cosine.
    # Ternary cosines tie heavily, so the top-N *set* boundary is ambiguous; the
    # sound correctness criterion is score-multiset identity at top-N (lossless
    # packing => identical scores), with set differences confined to boundary ties.
    exact_trit_ranking = rank.rank_all(
        q_trits.astype(np.float64), c_trits.astype(np.float64), query_ids, corpus_ids, top_k=max(TIDX_NS)
    )
    idx_exact, _ = index.search(q_trits, query_ids, nprobe=K, n=max(TIDX_NS))
    parity_topn = max(TIDX_NS)
    sims_full = packed_ternary._trit_cosine(q_trits, c_trits)  # (nq, nc)
    cid_row = {c: i for i, c in enumerate(corpus_ids)}
    parity_ok = True
    for qi, q in enumerate(query_ids):
        idx_scores = sorted((sims_full[qi, cid_row[d]] for d in idx_exact[q][:parity_topn]))
        bf_scores = sorted((sims_full[qi, cid_row[d]] for d in exact_trit_ranking[q][:parity_topn]))
        if not np.allclose(idx_scores, bf_scores, atol=1e-9):
            parity_ok = False
            break

    # sweep nprobe x N: IVF first-stage recall + two-stage recovery + latency.
    sweep: dict[str, dict] = {}
    best_recovery = 0.0
    best_cell = None
    for npb in nprobes:
        per_n = {}
        last_ms = 0.0
        for n in TIDX_NS:
            cand, ms = index.search(q_trits, query_ids, nprobe=npb, n=n)
            last_ms = ms
            reranked = rerank.float_rerank(cand, q_float, c_float, query_ids, corpus_ids)
            ndcg = float(metrics.per_query_ndcg(reranked, qrels, K_PRIMARY).mean())
            recovery = ndcg / F if F > 0 else 0.0
            per_n[str(n)] = {
                "n": n,
                "ndcg@10": ndcg,
                "recovery": recovery,
                "ivf_first_stage_recall@n": metrics.mean_metric(cand, qrels, metrics.recall_at_k, n),
                "mean_query_ms": ms,
            }
            if recovery > best_recovery:
                best_recovery = recovery
                best_cell = (npb, n)
        sweep[str(npb)] = {"by_n": per_n, "mean_query_ms_last": last_ms}

    # exact-mode (nprobe=K) recall reference for IVF<=exact sanity
    exact_recall = {
        str(n): metrics.mean_metric(
            index.search(q_trits, query_ids, nprobe=K, n=n)[0], qrels, metrics.recall_at_k, n
        )
        for n in TIDX_NS
    }

    gates = {
        "G1_storage_realized": {
            "resident_bytes_per_vector": resident,
            "float_bytes_per_vector": f32_bytes,
            "ratio": resident / f32_bytes,
            "compression_x": f32_bytes / resident,
            "threshold": G3_MATERIALITY,
            "pass": bool(resident / f32_bytes <= G3_MATERIALITY),
        },
        "G2_search_correct": {
            "parity_topn": parity_topn,
            "exact_mode_matches_trit_ranking": parity_ok,
            "pass": bool(parity_ok),
        },
        "G3_win_holds": {
            "best_recovery": best_recovery,
            "best_nprobe_n": best_cell,
            "threshold": TIDX_RECOVERY_GATE,
            "pass": bool(best_recovery >= TIDX_RECOVERY_GATE),
        },
    }

    sanity = {
        "ivf_le_exact_recall": {
            "pass": all(
                sweep[str(npb)]["by_n"][str(n)]["ivf_first_stage_recall@n"] <= exact_recall[str(n)] + 1e-6
                for npb in nprobes for n in TIDX_NS
            )
        },
        "packed_size_exact": {
            "value": int(index.packed.shape[1]),
            "expected": packed_ternary.packed_bytes_per_vector(dim),
            "pass": bool(index.packed.shape[1] == packed_ternary.packed_bytes_per_vector(dim)),
        },
        "baseline_ballpark": {"value": F, "range": [baseline_range[0], baseline_range[1]], "pass": bool(baseline_range[0] <= F <= baseline_range[1])},
    }

    verdict = _tidx_verdict(gates, best_recovery)
    return {
        "k_primary": K_PRIMARY,
        "n_queries_scored": int(metrics.per_query_ndcg(exact_trit_ranking, qrels, K_PRIMARY).size),
        "dim": int(dim),
        "float_full_ndcg@10": F,
        "k_cells": int(K),
        "nprobes": nprobes,
        "tidx_ns": TIDX_NS,
        "exact_first_stage_recall": exact_recall,
        "sweep": sweep,
        "gates": gates,
        "sanity": sanity,
        "verdict": verdict,
    }


def _tidx_verdict(gates: dict, best_recovery: float) -> str:
    if not gates["G2_search_correct"]["pass"] or best_recovery < TIDX_LOSS_GATE:
        return "FAILS"
    if gates["G1_storage_realized"]["pass"] and gates["G2_search_correct"]["pass"] and gates["G3_win_holds"]["pass"]:
        return "TERNARY_INDEX_REALIZED"
    return "NULL_inconclusive"


# --- E9: stacked compression (PCA dim-reduction + ternary) ---

DIM_STACK_GRID = [256, 128, 96, 64, 48, 32]
STACK_RECOVERY_GATE = 0.95


def run_dim_stack_matrix(
    q_emb: np.ndarray,
    c_emb: np.ndarray,
    query_ids: list[str],
    corpus_ids: list[str],
    qrels: dict[str, dict[str, int]],
    baseline_range: tuple[float, float] = (BASELINE_LO, BASELINE_HI),
) -> dict:
    from sklearn.decomposition import PCA

    full_dim = c_emb.shape[1]
    n = c_emb.shape[0]
    q_float = q_emb.astype(np.float64)
    c_float = c_emb.astype(np.float64)
    f32_bytes = storage.float32_bytes(full_dim)

    F = float(metrics.per_query_ndcg(
        rank.rank_all(q_float, c_float, query_ids, corpus_ids, top_k=100), qrels, K_PRIMARY).mean())

    def two_stage(q_repr, c_repr):
        rk = rank.rank_all(np.asarray(q_repr, float), np.asarray(c_repr, float), query_ids, corpus_ids, top_k=100)
        rer = rerank.float_rerank({q: rk[q][:50] for q in query_ids}, q_float, c_float, query_ids, corpus_ids)
        ndcg1 = float(metrics.per_query_ndcg(rk, qrels, K_PRIMARY).mean())
        rec = float(metrics.per_query_ndcg(rer, qrels, K_PRIMARY).mean()) / F if F > 0 else 0.0
        fsr = metrics.mean_metric(rk, qrels, metrics.recall_at_k, 50)
        return ndcg1, rec, fsr

    # baseline: raw ternary @ full dim (E2 point, no PCA)
    c_tr0, sp0 = quantizers.ternary_encode_batch(c_emb)
    q_tr0, _ = quantizers.ternary_encode_batch(q_emb)
    b_n1, b_rec, b_fsr = two_stage(q_tr0, c_tr0)
    baseline = {
        "scheme": "raw_ternary_full", "dim": full_dim, "single_ndcg@10": b_n1,
        "two_stage_recovery@50": b_rec, "first_stage_recall@50": b_fsr,
        "bytes_per_vec": storage.ternary_effective_bytes(full_dim, float(sp0.mean())),
        "compression_x": f32_bytes / storage.ternary_effective_bytes(full_dim, float(sp0.mean())),
    }

    # clamp requested dims to what PCA supports (n_samples, n_features); dedup.
    max_dp = min(full_dim, n - 1)
    eff_dims = sorted({min(dp, max_dp) for dp in DIM_STACK_GRID}, reverse=True)
    points = []
    for dp in eff_dims:
        pca = PCA(n_components=dp, random_state=20260618)
        c_red = pca.fit_transform(c_float)
        q_red = pca.transform(q_float)
        evr = float(pca.explained_variance_ratio_.sum())
        c_tr, sp = quantizers.ternary_encode_batch(c_red.astype(np.float32))
        q_tr, _ = quantizers.ternary_encode_batch(q_red.astype(np.float32))
        n1, rec, fsr = two_stage(q_tr, c_tr)
        packed = storage.ternary_packed_bytes(dp)
        pca_overhead = full_dim * dp * 4 / n  # projection matrix amortized over corpus
        resident = packed + pca_overhead
        points.append({
            "dim": dp, "explained_variance": evr, "sparsity": float(sp.mean()),
            "single_ndcg@10": n1, "two_stage_recovery@50": rec, "first_stage_recall@50": fsr,
            "packed_bytes": packed, "pca_overhead_amortized": pca_overhead,
            "resident_bytes_per_vec": resident, "compression_x": f32_bytes / resident,
        })

    # Gates.
    stackers = [p for p in points if p["dim"] < full_dim and p["compression_x"] > baseline["compression_x"] and p["two_stage_recovery@50"] >= STACK_RECOVERY_GATE]
    g1 = bool(len(stackers) > 0)
    best_stack = max(stackers, key=lambda p: p["compression_x"]) if stackers else None
    recs = [p["two_stage_recovery@50"] for p in points]
    g2_monotone = all(recs[i] >= recs[i + 1] - 0.02 for i in range(len(recs) - 1))

    gates = {
        "G1_stacks_usefully": {"pass": g1, "best_stack_dim": best_stack["dim"] if best_stack else None, "best_stack_compression_x": best_stack["compression_x"] if best_stack else None},
        "G2_monotone_safety": {"pass": bool(g2_monotone)},
    }
    sanity = {
        "baseline_reproduces_e2": {"value": baseline["two_stage_recovery@50"], "pass": bool(abs(baseline["two_stage_recovery@50"] - 1.0) < 0.02)},
        "baseline_ballpark": {"value": F, "range": [baseline_range[0], baseline_range[1]], "pass": bool(baseline_range[0] <= F <= baseline_range[1])},
        "recovery_monotone_in_dim": {"pass": bool(g2_monotone)},
    }
    max_comp_at_recall = max((p["compression_x"] for p in points if p["two_stage_recovery@50"] >= STACK_RECOVERY_GATE), default=None)
    verdict = "COMPRESSION_STACKS" if g1 else ("TERNARY_ALONE_BEST" if not any(p["dim"] < full_dim and p["two_stage_recovery@50"] >= STACK_RECOVERY_GATE and p["compression_x"] > baseline["compression_x"] for p in points) else "NULL_inconclusive")

    return {
        "k_primary": K_PRIMARY, "n_queries_scored": len(query_ids), "full_dim": full_dim, "corpus_n": n,
        "float_full_ndcg@10": F, "baseline_raw_ternary": baseline, "pca_points": points,
        "max_compression_at_recovery_0.95": max_comp_at_recall,
        "gates": gates, "sanity": sanity, "verdict": verdict,
    }


# --- E8: asymmetric quantization (float query x ternary corpus) ---

ASYM_RETENTION_GATE = 0.95


def run_asymmetric_matrix(
    q_emb: np.ndarray,
    c_emb: np.ndarray,
    query_ids: list[str],
    corpus_ids: list[str],
    qrels: dict[str, dict[str, int]],
    baseline_range: tuple[float, float] = (BASELINE_LO, BASELINE_HI),
) -> dict:
    dim = c_emb.shape[1]
    q_float = q_emb.astype(np.float64)
    c_float = c_emb.astype(np.float64)
    q_tr, _ = quantizers.ternary_encode_batch(q_emb)
    c_tr, c_tr_sp = quantizers.ternary_encode_batch(c_emb)
    q_sg = quantizers.sign_encode_batch(q_emb)
    c_sg = quantizers.sign_encode_batch(c_emb)
    cq, csc = quantizers.int8_encode_batch(c_emb)
    c_i8 = cq * csc[:, None]

    tsq_sparsity = float(c_tr_sp.mean())

    schemes = {
        "float": (q_float, c_float, storage.float32_bytes(dim)),
        "tsq_sym": (q_tr, c_tr, storage.ternary_effective_bytes(dim, tsq_sparsity)),
        "tsq_asym": (q_float, c_tr, storage.ternary_effective_bytes(dim, tsq_sparsity)),
        "sign_sym": (q_sg, c_sg, storage.sign1bit_bytes(dim)),
        "sign_asym": (q_float, c_sg, storage.sign1bit_bytes(dim)),
        "int8_asym": (q_float, c_i8, storage.int8_bytes(dim)),
    }

    pqs = {}
    out_methods = {}
    for name, (qr, cr, byts) in schemes.items():
        rk = rank.rank_all(np.asarray(qr, float), np.asarray(cr, float), query_ids, corpus_ids, top_k=100)
        pq = metrics.per_query_ndcg(rk, qrels, K_PRIMARY)
        pqs[name] = pq
        lo, hi = metrics.bootstrap_ci(pq)
        rer = rerank.float_rerank({q: rk[q][:50] for q in query_ids}, q_float, c_float, query_ids, corpus_ids)
        out_methods[name] = {
            "ndcg@10": float(pq.mean()), "ndcg@10_ci95": [lo, hi],
            "recall@10": metrics.mean_metric(rk, qrels, metrics.recall_at_k, 10),
            "recall@100": metrics.mean_metric(rk, qrels, metrics.recall_at_k, 100),
            "bytes_per_vector": byts,
            "two_stage_recovery@50": float(metrics.per_query_ndcg(rer, qrels, K_PRIMARY).mean()),
        }

    F = out_methods["float"]["ndcg@10"]
    for m in out_methods.values():
        m["retention"] = m["ndcg@10"] / F if F > 0 else 0.0
        m["two_stage_recovery@50"] = m["two_stage_recovery@50"] / F if F > 0 else 0.0

    A = out_methods["tsq_asym"]["ndcg@10"]
    S = out_methods["tsq_sym"]["ndcg@10"]
    diff_pt, diff_lo, diff_hi = metrics.paired_bootstrap_diff_ci(pqs["tsq_asym"], pqs["tsq_sym"])

    gates = {
        "G1_asym_helps": {"diff_point": diff_pt, "diff_ci95": [diff_lo, diff_hi], "pass": bool(diff_lo > 0.0)},
        "G2_escapes_null": {"retention": A / F if F > 0 else 0.0, "threshold": ASYM_RETENTION_GATE, "pass": bool(F > 0 and A / F >= ASYM_RETENTION_GATE)},
    }
    sanity = {
        "sym_reproduces_e1": {"value": S, "expected": 0.4456, "pass": bool(abs(S - 0.4456) < 0.02)},
        "asym_ge_sym": {"pass": bool(A >= S - 1e-3)},
        "baseline_ballpark": {"value": F, "range": [baseline_range[0], baseline_range[1]], "pass": bool(baseline_range[0] <= F <= baseline_range[1])},
    }
    if gates["G1_asym_helps"]["pass"] and gates["G2_escapes_null"]["pass"]:
        verdict = "ASYMMETRIC_RESCUES_SINGLE_STAGE"
    elif gates["G1_asym_helps"]["pass"]:
        verdict = "ASYMMETRIC_HELPS_INSUFFICIENT"
    else:
        verdict = "NO_ASYMMETRIC_BENEFIT"

    return {
        "k_primary": K_PRIMARY, "n_queries_scored": int(pqs["float"].size), "dim": int(dim),
        "float_full_ndcg@10": F, "tsq_sparsity": tsq_sparsity,
        "methods": out_methods, "gates": gates, "sanity": sanity, "verdict": verdict,
    }


# --- E7: threshold Pareto frontier (is (2/9)sigma empirically optimal?) ---

THETA_GRID = [0.0, 0.05, 0.10, 0.15, quantizers.BFT_VARIANCE_PRIOR, 0.30, 0.40, 0.55, 0.75, 1.0]
THETA_NEAR_OPTIMAL = 0.99
RETENTION_TARGET = 0.95


def run_threshold_sweep(
    q_emb: np.ndarray,
    c_emb: np.ndarray,
    query_ids: list[str],
    corpus_ids: list[str],
    qrels: dict[str, dict[str, int]],
    baseline_range: tuple[float, float] = (BASELINE_LO, BASELINE_HI),
) -> dict:
    dim = c_emb.shape[1]
    q_float = q_emb.astype(np.float64)
    c_float = c_emb.astype(np.float64)
    prod_alpha = quantizers.BFT_VARIANCE_PRIOR

    F = float(metrics.per_query_ndcg(
        rank.rank_all(q_float, c_float, query_ids, corpus_ids, top_k=50), qrels, K_PRIMARY,
    ).mean())

    # sign-1bit reference (for the alpha=0 anchor sanity)
    qs = quantizers.sign_encode_batch(q_emb).astype(np.float64)
    cs = quantizers.sign_encode_batch(c_emb).astype(np.float64)
    sign_ndcg = float(metrics.per_query_ndcg(
        rank.rank_all(qs, cs, query_ids, corpus_ids, top_k=50), qrels, K_PRIMARY).mean())

    points = []
    for alpha in THETA_GRID:
        q_tr, qsp = quantizers.ternary_encode_batch(q_emb, theta_mult=alpha)
        c_tr, csp = quantizers.ternary_encode_batch(c_emb, theta_mult=alpha)
        sparsity = float(np.concatenate([qsp, csp]).mean())
        rk = rank.rank_all(q_tr.astype(np.float64), c_tr.astype(np.float64), query_ids, corpus_ids, top_k=50)
        pq = metrics.per_query_ndcg(rk, qrels, K_PRIMARY)
        ndcg = float(pq.mean())
        lo, hi = metrics.bootstrap_ci(pq)
        sparse_bytes = storage.ternary_sparse_bytes(dim, sparsity)
        # two-stage recovery at N=50
        rer = rerank.float_rerank({q: rk[q][:50] for q in query_ids}, q_float, c_float, query_ids, corpus_ids)
        recovery = float(metrics.per_query_ndcg(rer, qrels, K_PRIMARY).mean()) / F if F > 0 else 0.0
        points.append({
            "alpha": alpha, "is_production": bool(abs(alpha - prod_alpha) < 1e-9),
            "ndcg@10": ndcg, "ndcg@10_ci95": [lo, hi], "sparsity": sparsity,
            "sparse_bytes_per_vec": sparse_bytes, "retention": ndcg / F if F > 0 else 0.0,
            "two_stage_recovery@50": recovery,
        })

    prod = next(p for p in points if p["is_production"])
    best = max(points, key=lambda p: p["ndcg@10"])
    g1 = bool(prod["ndcg@10"] >= THETA_NEAR_OPTIMAL * best["ndcg@10"])
    dominators = [p for p in points if p["ndcg@10"] > prod["ndcg@10"] + 1e-12 and p["sparse_bytes_per_vec"] <= prod["sparse_bytes_per_vec"]]
    g2 = bool(len(dominators) == 0)
    any_escape = next((p["alpha"] for p in points if p["retention"] >= RETENTION_TARGET), None)

    gates = {
        "G1_near_optimal": {"prod_ndcg": prod["ndcg@10"], "best_ndcg": best["ndcg@10"], "best_alpha": best["alpha"], "ratio": prod["ndcg@10"] / best["ndcg@10"] if best["ndcg@10"] else 0.0, "threshold": THETA_NEAR_OPTIMAL, "pass": g1},
        "G2_not_dominated": {"dominator_alphas": [p["alpha"] for p in dominators], "pass": g2},
    }
    # sanity
    sps = [p["sparsity"] for p in points]
    a0 = next(p for p in points if abs(p["alpha"]) < 1e-9)
    sanity = {
        "sparsity_monotonic_in_alpha": {"pass": all(sps[i] <= sps[i + 1] + 1e-9 for i in range(len(sps) - 1))},
        "alpha0_approx_sign": {"alpha0_ndcg": a0["ndcg@10"], "sign_ndcg": sign_ndcg, "pass": bool(abs(a0["ndcg@10"] - sign_ndcg) <= 0.02)},
        "baseline_ballpark": {"value": F, "range": [baseline_range[0], baseline_range[1]], "pass": bool(baseline_range[0] <= F <= baseline_range[1])},
    }
    verdict = "PRINCIPLED_THRESHOLD_NEAR_OPTIMAL" if (g1 and g2) else ("PRINCIPLED_THRESHOLD_SUBOPTIMAL" if not g1 else "NULL_inconclusive")
    return {
        "k_primary": K_PRIMARY, "n_queries_scored": len(query_ids), "dim": int(dim),
        "float_full_ndcg@10": F, "sign_ndcg@10": sign_ndcg, "production_alpha": prod_alpha,
        "points": points, "single_stage_retention_escape_alpha": any_escape,
        "gates": gates, "sanity": sanity, "verdict": verdict,
    }


# --- E5(a): vectorized ternary IVF speedup at scale ---

SCALE_NPROBE_GRID = [1, 2, 4, 8, 16, 32, 64, 128]
SCALE_RECALL_FIDELITY = 0.95
SCALE_SPEEDUP_GATE = 2.0
SCALE_RECOVERY_GATE = 0.95
RECALL_K = 100


def run_scaling_matrix(
    q_emb: np.ndarray,
    c_emb: np.ndarray,
    query_ids: list[str],
    corpus_ids: list[str],
    qrels: dict[str, dict[str, int]],
    scales: list[int],
    baseline_range: tuple[float, float] = (0.50, 0.95),
    index_factory=None,
    win_label: str = "SPEEDUP_AT_SCALE",
    lose_label: str = "NO_SPEEDUP",
    equivalence_ref=None,
) -> dict:
    if index_factory is None:
        index_factory = scaling.VectorizedTernaryIVF
    q_trits, _ = quantizers.ternary_encode_batch(q_emb)
    q_float = q_emb.astype(np.float64)
    full_n = c_emb.shape[0]
    scales = [s for s in scales if s <= full_n]
    if full_n not in scales:
        scales.append(full_n)
    scales = sorted(set(scales))

    per_scale = {}
    for S in scales:
        c_sub_emb = c_emb[:S]
        c_sub_ids = corpus_ids[:S]
        c_sub_trits, _ = quantizers.ternary_encode_batch(c_sub_emb)
        K = max(1, round(math.sqrt(S)))

        bf_rank, bf_ms = scaling.brute_force_search(q_trits, c_sub_trits, query_ids, c_sub_ids, RECALL_K)
        exact_recall = metrics.mean_metric(bf_rank, qrels, metrics.recall_at_k, RECALL_K)

        index = index_factory(n_cells=K).build(c_sub_trits, c_sub_ids)
        nprobes = [p for p in SCALE_NPROBE_GRID if p <= K] or [K]
        sweep = {}
        op_nprobe, op_ms, op_recall = None, None, None
        for npb in nprobes:
            ivf_rank, ivf_ms = index.search(q_trits, query_ids, nprobe=npb, n=RECALL_K)
            rec = metrics.mean_metric(ivf_rank, qrels, metrics.recall_at_k, RECALL_K)
            fidelity = rec / exact_recall if exact_recall > 0 else 0.0
            sweep[str(npb)] = {"nprobe": npb, "ivf_recall@100": rec, "fidelity": fidelity, "mean_query_ms": ivf_ms}
            if op_nprobe is None and fidelity >= SCALE_RECALL_FIDELITY:
                op_nprobe, op_ms, op_recall = npb, ivf_ms, rec
        speedup = (bf_ms / op_ms) if op_ms else None
        per_scale[str(S)] = {
            "n": S, "k_cells": K, "brute_force_ms": bf_ms, "exact_recall@100": exact_recall,
            "operating_nprobe": op_nprobe, "operating_ivf_ms": op_ms, "operating_recall@100": op_recall,
            "speedup_at_operating": speedup, "sweep": sweep,
        }

    # Full-scale gates + two-stage recovery at operating point.
    full = per_scale[str(full_n)]
    g1 = bool(full["speedup_at_operating"] is not None and full["speedup_at_operating"] >= SCALE_SPEEDUP_GATE)
    g2 = bool(full["operating_nprobe"] is not None)

    recovery = None
    equivalence = None
    if g2:
        c_trits_full, _ = quantizers.ternary_encode_batch(c_emb)
        idx_full = index_factory(n_cells=full["k_cells"]).build(c_trits_full, corpus_ids)
        ivf_rank, _ = idx_full.search(q_trits, query_ids, nprobe=full["operating_nprobe"], n=RECALL_K)
        reranked = rerank.float_rerank(ivf_rank, q_float, c_emb.astype(np.float64), query_ids, corpus_ids)
        F = float(metrics.per_query_ndcg(
            rank.rank_all(q_float, c_emb.astype(np.float64), query_ids, corpus_ids, top_k=RECALL_K), qrels, K_PRIMARY,
        ).mean())
        ndcg = float(metrics.per_query_ndcg(reranked, qrels, K_PRIMARY).mean())
        recovery = ndcg / F if F > 0 else 0.0
        # optional retrieval-equivalence check vs a reference index (E5a-2)
        if equivalence_ref is not None:
            ref = equivalence_ref(n_cells=full["k_cells"]).build(c_trits_full, corpus_ids)
            ref_rank, _ = ref.search(q_trits, query_ids, nprobe=full["operating_nprobe"], n=RECALL_K)
            cf_norm = idx_full.cf_sorted if hasattr(idx_full, "cf_sorted") else None
            # score-multiset equivalence per query (tie-robust)
            sims = packed_ternary._trit_cosine(q_trits, c_trits_full)
            cid_row = {c: i for i, c in enumerate(corpus_ids)}
            ok = True
            for qi, q in enumerate(query_ids):
                a = sorted(sims[qi, cid_row[d]] for d in ivf_rank[q])
                b = sorted(sims[qi, cid_row[d]] for d in ref_rank[q])
                if len(a) != len(b) or not np.allclose(a, b, atol=1e-9):
                    ok = False
                    break
            equivalence = ok
    else:
        F = None

    gates = {
        "G1_speedup_at_scale": {"full_n": full_n, "speedup": full["speedup_at_operating"], "threshold": SCALE_SPEEDUP_GATE, "pass": g1},
        "G2_recall_retained": {"operating_nprobe": full["operating_nprobe"], "k_cells": full["k_cells"], "pass": g2},
        "G3_win_holds_at_scale": {"recovery": recovery, "threshold": SCALE_RECOVERY_GATE, "pass": bool(recovery is not None and recovery >= SCALE_RECOVERY_GATE)},
    }

    sml = scales[0]
    sanity = {
        "ivf_le_exact_recall": {"pass": all(
            cell["ivf_recall@100"] <= per_scale[str(S)]["exact_recall@100"] + 1e-6
            for S in scales for cell in per_scale[str(S)]["sweep"].values()
        )},
        "brute_force_scales": {
            "small_ms": per_scale[str(sml)]["brute_force_ms"], "full_ms": full["brute_force_ms"],
            "ratio": full["brute_force_ms"] / per_scale[str(sml)]["brute_force_ms"] if per_scale[str(sml)]["brute_force_ms"] > 0 else None,
            "n_ratio": full_n / sml,
            "pass": bool(full["brute_force_ms"] >= 5.0 * per_scale[str(sml)]["brute_force_ms"] * 0.5),  # >=~2.5x for 10x N (loose, timing slop)
        },
        "baseline_ballpark": {"value": F, "range": [baseline_range[0], baseline_range[1]], "pass": bool(F is not None and baseline_range[0] <= F <= baseline_range[1])},
    }
    if equivalence_ref is not None:
        sanity["retrieval_equivalence_vs_ref"] = {"pass": bool(equivalence)}

    equiv_ok = (equivalence_ref is None) or bool(equivalence)
    verdict = (
        win_label if (g1 and g2 and equiv_ok)
        else (lose_label if (full["speedup_at_operating"] is not None and full["speedup_at_operating"] < 1.0) else "NULL_inconclusive")
    )
    return {
        "k_primary": K_PRIMARY, "n_queries_scored": len(query_ids), "dim": int(c_emb.shape[1]),
        "full_corpus_n": full_n, "scales": scales, "float_full_ndcg@10": F,
        "packed_bytes_per_vector": packed_ternary.packed_bytes_per_vector(c_emb.shape[1]),
        "per_scale": per_scale, "gates": gates, "sanity": sanity, "verdict": verdict,
    }
