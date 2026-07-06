# Preregistration E4: Does the Two-Stage WIN Survive a Real ANN Index?

Status: **FROZEN before any E4 run.** Frozen 2026-06-18. SHA256 in `prereg.sha256`.

## 1. Motivation

E2/E3 proved TSQ→float-rerank recovers float-equivalent nDCG@10 — but under
**brute-force exact** first-stage ranking. Every prior claim boundary carries the
"exact ranking" caveat. E4 removes it: replace the first stage with a real
approximate-nearest-neighbor index (faiss HNSW) and test whether the WIN survives.

## 2. Object under test

Pipeline `faiss-HNSW first-stage top-N → float32 rerank`, per representation fed
to HNSW: {float, tsq (ternary trits), int8 (dequant), sign (±1)}. Dataset:
SciFact (cached potion-base-8M embeddings, 5183 docs / 300 test queries).
faiss `IndexHNSWFlat`, METRIC_INNER_PRODUCT on L2-normalized vectors,
M=32, efConstruction=200, efSearch=64. N ∈ {50, 100}.

## 3. Hypotheses

- **H0:** Approximate HNSW search degrades TSQ's first-stage recall enough that
  the two-stage recovery drops below the WIN bar, OR HNSW gives no latency
  benefit worth the recall loss.
- **H1:** TSQ→float-rerank under HNSW still recovers ≥95% of float-full nDCG@10,
  and HNSW first-stage recall stays ≥95% of exact, at a query-latency speedup
  over brute force.

## 4. Metrics

- **Primary:** end-to-end **nDCG@10** after float rerank of HNSW top-N; recovery
  = / float-full nDCG@10 (0.5064 from E1).
- **Recall fidelity:** HNSW first-stage Recall@N vs **exact** first-stage
  Recall@N (from the E2 harness).
- **Latency (descriptive):** mean & median per-query search time, HNSW vs exact
  brute force; index build time. Absolute ms are environment-dependent; the
  **speedup ratio** is the reported figure.

## 5. Frozen decision rule

- **G1 WIN-survives:** `∃N≤100 : R_tsq_hnsw(N) / float_full ≥ 0.95`.
- **G2 recall-fidelity:** at that N, `HNSW Recall@N(tsq) ≥ 0.95 × exact Recall@N(tsq)`.
- **G3 latency (DESCRIPTIVE, non-gating):** report HNSW mean-query speedup vs
  brute force; no threshold.

**Verdict (frozen):**
- **ANN_SURVIVES** ⟺ G1 ∧ G2.
- **ANN_BREAKS_TSQ** ⟺ `R_tsq_hnsw(100) / float_full < 0.90`.
- **NULL** otherwise.

## 6. Sanity checks (all must pass before verdict)

1. **ANN ≤ exact recall:** for every representation, HNSW first-stage Recall@N ≤
   exact Recall@N + tol (an approximate index cannot exceed exact recall).
2. **float-full ballpark:** float-full nDCG@10 ∈ [0.45, 0.80] (SciFact).
3. **HNSW returns N:** every query gets N candidates from the index.

## 7. Honest memory note (frozen into the claim boundary)

`IndexHNSWFlat` stores **float32 internally for all representations** — so this
experiment does NOT realize TSQ's 20× representation-level memory advantage (a
storage property measured in E1). E4 measures **search quality + latency under
ANN**, not index memory. faiss ships real compressed indexes for int8
(`IndexScalarQuantizer` SQ8, 4×) and 1-bit (`IndexBinaryFlat`, 32×) but **no
native ternary index**; a compressed ternary ANN index is out of scope (future
E5). A measured int8/sign/float compressed-index memory table is reported as a
secondary descriptive artifact, not gated.

## 8. Claim boundary (frozen)

A statement about whether the two-stage TSQ WIN survives faiss-HNSW approximate
first-stage search on SciFact / potion-base-8M, plus a descriptive latency
figure. No representation-level index-memory claim (§7). No generalization to
other datasets/embedders/ANN configs. No bearing on cognition-layer agent
outcomes (CLAIMS.md B6).
