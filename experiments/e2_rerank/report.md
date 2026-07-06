# Report: TSQ First-Stage Recall Filter + Float Rerank

Run date: 2026-06-18. Prereg: `prereg_rerank.md` (SHA256 in
`prereg_rerank.sha256`, frozen before this run). Machine-readable:
`results_rerank.json`. Same cached embeddings as E1 (SciFact, potion-base-8M).

## Setup

Two-stage pipeline: first stage retrieves top-N candidates from a compressed
resident index; float32 reranks those N by exact cosine. End-to-end nDCG@10
measured on the reranked list. First stages compared (all feeding the same float
reranker): `{float (ceiling), tsq (under test), int8, sign (adversarial)}`,
N ∈ {50, 100, 200}. n = 300 queries. Sanity gates all PASS (monotonic in N,
float-full ballpark 0.506, end-to-end recall ≤ first-stage recall).

## Results — end-to-end nDCG@10 (recovery = / float-full 0.5064)

| First stage | bytes/vec | N=50 | N=100 | N=200 | first-stage Recall@N (50/100/200) |
|---|---|---|---|---|---|
| float (ceiling) | 1024 | 0.5064 | 0.5064 | 0.5064 | .807 / .859 / .882 |
| **tsq** (under test) | **52** | **0.5065** | 0.5066 | 0.5074 | .769 / .835 / .879 |
| int8 | 260 | 0.5064 | 0.5064 | 0.5064 | .807 / .859 / .882 |
| sign | 32 | 0.4989 | 0.5026 | 0.5083 | .712 / .768 / .835 |

TSQ recovery: N=50 → **100.0%**, N=100 → 100.1%, N=200 → 100.2%.

## Verdict: **TSQ_RERANK_WINS** (frozen rule)

| Gate | Result | Pass |
|---|---|---|
| **G1 recovery** `∃N≤200: R_tsq/F ≥ 0.95` | first passing **N=50** (1.0002) | ✅ |
| **G2 materiality** `bytes ≤ 0.25× float` | 52/1024 = 0.051 (**20×**) | ✅ |
| **G3 Pareto vs int8** `bytes < int8 ∧ R_tsq ≥ R_int8−0.01` @N=50 | 52 < 260; diff +0.00008, CI [−0.0094, +0.0091] | ✅ |

## What this establishes (and the honest caveats)

1. **The reframe is confirmed.** TSQ is a poor single-stage float replacement
   (E1: 88% nDCG retention) but, as a 20×-compressed first-stage recall filter
   feeding a float reranker, it **fully recovers float-equivalent nDCG@10 at
   N=50**. The only thing that mattered was getting relevant docs into the
   candidate set, and TSQ's
   Recall@50 = 0.769 is enough. Reranking repairs the ordering E1 showed TSQ
   degrading.
2. **Recovery slightly above 100% is within noise, not a real "beats float."**
   The +0.0001–0.0019 is a candidate-set filtering artifact (the rerank set
   excludes a few float-high-but-irrelevant distractors). Honest claim:
   **float-equivalent**, not superior.
3. **TSQ wins on memory, ties on quality vs int8.** Reranked quality is
   statistically indistinguishable from int8 (diff CI straddles 0). TSQ's
   advantage is the resident index: **52 bytes vs int8's 260 (5× smaller)** for
   the same recovered quality. TSQ Pareto-dominates int8 on the memory axis.
4. **The zero band buys a smaller rerank set.** TSQ recovers at N=50; sign-1bit
   needs N=200 to catch up (and still lags at N=50/100). The IB zero band's
   recall advantage (E1) translates into a cheaper rerank stage.

## Claim boundary (frozen, not exceeded)

SciFact, potion-base-8M, exact ranking, quality + memory axes only. **No latency/
compute claim** (float rerank of N candidates has compute cost not measured here).
No generalization to other embedders/datasets/ANN. No SDR "1/24" claim. No bearing
on cognition-layer agent outcomes (CLAIMS.md B6).

## Proposed CLAIMS.md entry (add only with this artifact committed)

> **E2** — On SciFact with potion-base-8M under exact ranking, a TSQ first-stage
> recall filter (52 bytes/vec, 20× float compression) + float32 rerank recovers
> float-equivalent end-to-end nDCG@10 at N=50 (recovery 1.0002; float-full
> 0.5064), statistically tied with an int8 first stage (diff CI [−0.009, +0.009])
> at 5× smaller resident index. Verdict WINS per `prereg_rerank.md`. Boundary:
> single dataset/embedder/exact-ranking, quality+memory only (no latency).
> Evidence: `experiments/e2_rerank/results.json` + `report.md`.

## Bottom line

E1 (single-stage) = NULL: TSQ trades real quality for memory and int8 beats it.
E2 (two-stage) = WIN: as a compressed recall filter, TSQ recovers full float
quality at a 20× index and a 5×-smaller footprint than int8. **The deployable
direction for TSQ is two-stage retrieval, not single-stage embedding swap.**
