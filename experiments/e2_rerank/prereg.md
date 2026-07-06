# Preregistration: TSQ as a First-Stage Recall Filter + Float Rerank

Status: **FROZEN before any rerank run.** Frozen 2026-06-18.
Builds on `prereg.md` / `report.md` (E1: single-stage TSQ verdict NULL; strongest
regime predicted to be first-stage recall). SHA256 in `prereg_rerank.sha256`.

## 1. Motivation (from E1)

Single-stage TSQ retains only 88% of float32 nDCG@10 but loses just 2.4pp of
Recall@100 at 20× compression. Hypothesis: a two-stage pipeline — TSQ retrieves
top-N candidates from a 20×-compressed resident index, then float32 reranks only
those N — **recovers near-float nDCG@10** because reranking repairs ordering
among recalled docs, while the resident index stays 20× smaller.

## 2. Object under test

Pipeline `TSQ-top-N → float32 rerank`. The resident (compressed) index is the
first-stage representation; full float vectors are used only to rescore N
candidates per query (cheap; may live on disk / be recomputed).

## 3. Hypotheses

- **H0:** TSQ first-stage does not recover near-float end-to-end nDCG@10 (its
  recall@N ceiling caps the rerank), OR it offers no memory advantage over a
  cheaper first stage that recovers equally.
- **H1:** TSQ→float-rerank recovers ≥95% of float-full nDCG@10 at N ≤ 200, at a
  resident index ≤ 0.25× float bytes, Pareto-dominating int8 on the memory axis
  at iso-recovery.

## 4. Metrics

- **Primary:** end-to-end **nDCG@10** after float rerank of first-stage top-N.
- **Secondary:** Recall@10 (end-to-end), first-stage Recall@N (the rerank ceiling).
- **Cost:** resident first-stage bytes/vector.
- N ∈ {50, 100, 200}. First stages compared: {float (=ceiling, no-op rerank),
  **tsq** (under test), int8, sign (adversarial)} — all feeding the *same* float
  reranker.

Let `F = nDCG@10(float full)`; `R_x(N) = nDCG@10(first-stage x → float rerank @ N)`.

## 5. Frozen decision rule

- **G1 recovery:** `∃ N ≤ 200 : R_tsq(N) / F ≥ 0.95`.
- **G2 materiality:** TSQ resident bytes/vec `≤ 0.25 × float` bytes/vec.
- **G3 Pareto vs int8:** at the smallest N where G1 holds, TSQ resident bytes
  `<` int8 resident bytes (52 < 260 by construction) **and** `R_tsq(N) ≥
  R_int8(N) − 0.01` (TSQ not meaningfully worse in quality at that N).

**Verdict (frozen):**
- **WINS** ⟺ G1 ∧ G2 ∧ G3.
- **LOSES** ⟺ even at N=200, `R_tsq(200) / F < 0.90` (recall ceiling defeats rerank).
- **NULL** otherwise.

Uncertainty: 95% bootstrap CI on `R_tsq(N)` and paired CI on `R_tsq(N) −
R_int8(N)` (10000 resamples, seed 20260618).

## 6. Sanity checks (all must pass before verdict)

1. **Rerank monotonicity:** `R_x(N)` is non-decreasing in N for every first stage
   (more candidates can only help an exact reranker). Violation → rerank bug.
2. **Ceiling identity:** `float` first stage → float rerank @ N=corpus equals
   float-full nDCG@10 exactly (no-op rerank sanity).
3. **Rerank ≤ first-stage-recall bound:** end-to-end Recall@10 ≤ first-stage
   Recall@N for every (x, N).
4. **Reuses E1 sanity:** same cached embeddings; float-full nDCG@10 = 0.506
   (ballpark) and TSQ sparsity 0.234 unchanged.

## 7. Claim boundary (frozen)

A statement about whether a TSQ first-stage + float rerank pipeline recovers
near-float nDCG@10 at a 20× resident index **on SciFact, potion-base-8M, exact
ranking**. No generalization to other embedders/datasets/ANN. No latency claim
(compute cost of rerank not measured here, only quality/memory). No bearing on
cognition-layer agent outcomes (CLAIMS.md B6).
