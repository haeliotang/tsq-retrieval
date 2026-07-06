# Report: Is TSQ's Ternary Zero Band Worth Its Keep for Compressed Retrieval?

Run date: 2026-06-18. Prereg: `prereg.md` (SHA256 in `prereg.sha256`, frozen
before this run). Machine-readable: `results.json`. Verdict logic and gates are
exactly those frozen in the prereg — no post-hoc thresholds.

## Setup

- **Dataset:** BEIR SciFact — 5,183 corpus docs, 300 test queries, graded qrels.
- **Embedder:** `model2vec` static `minishlab/potion-base-8M`, 256-dim, L2-normalized (no torch).
- **Ranking:** brute-force exact cosine top-100 (no ANN — isolates quantization loss).
- **Sanity gates (both PASS → verdict interpretable):** float32 nDCG@10 = 0.506 ∈ [0.45, 0.80] ✓; TSQ mean sparsity = 0.234 ∈ [0.10, 0.30] ✓.
- **Parity:** Python ternary port byte-identical to the real TS encoder (live `bun` + committed goldens). ✓

## Results (n = 300 queries)

| Method | nDCG@10 [95% CI] | Recall@10 | Recall@100 | bytes/vec | vs float |
|---|---|---|---|---|---|
| **float32** (ceiling) | 0.5064 [0.458, 0.555] | 0.662 | 0.859 | 1024 | 1× |
| **int8** (control) | 0.5059 [0.458, 0.554] | 0.655 | 0.859 | 260 | 3.9× smaller |
| **TSQ-ternary** (under test) | 0.4456 [0.398, 0.494] | 0.591 | 0.835 | 52 | **20× smaller** |
| **sign-1bit** (adversarial control) | 0.4070 [0.360, 0.456] | 0.539 | 0.768 | 32 | 32× smaller |

## Verdict: **NULL / inconclusive** (frozen rule)

| Gate | Result | Pass |
|---|---|---|
| **G1 retention** `T/N ≥ 0.95` | 0.4456 / 0.5064 = **0.880** | ❌ |
| **G2 beat-sign** `T−S ≥ 0.01 ∧ CI_lo > 0` | diff **+0.0385**, CI [**+0.0146**, +0.0630] | ✅ |
| **G3 materiality** `bytes ≤ 0.25× float` | 52/1024 = **0.051** (20×) | ✅ |

Not a WIN (G1 fails), not a LOSS (the zero band clears the must-beat-sign bar).

## What this actually establishes

1. **The IB zero band is NOT cosmetic.** TSQ beats trivial 1-bit sign
   binarization by **+3.9 nDCG@10 points**, paired-bootstrap CI excludes zero
   (+0.015 to +0.063), at only 20 extra bytes/vector. The `(2/9)σ` silence band
   earns its keep *relative to the cheapest baseline* — the headline adversarial
   question the artifact was built to answer comes back **yes**.
2. **But TSQ is not a drop-in for float quality.** It loses ~12% of float32
   nDCG@10 (retention 0.88, short of the 0.95 bar). As a single-stage ranker it
   trades real quality for memory.
3. **int8 dominates TSQ on the quality axis.** int8 is near-lossless (0.5059 vs
   0.5064, retention 0.999) at 260 bytes. TSQ and int8 sit on different points of
   the memory/quality Pareto frontier: int8 when 4× compression suffices, TSQ
   when 20× is the constraint.
4. **The recall story is TSQ's strongest.** Recall@100 drops only 0.859 → 0.835
   (−2.4 pp) at 20× compression — materially better than sign (0.768). This is
   the regime where TSQ is genuinely attractive: a **first-stage recall filter**
   that shrinks the index 20× and surfaces 83.5% of relevant docs in the top-100,
   to be reranked by a float/cross-encoder stage.

## Claim boundary (frozen, not exceeded)

Single dataset (SciFact), single static embedder (potion-base-8M), brute-force
exact ranking. **No** generalization to other embedders/datasets/ANN regimes.
**No** claim about the source header's SDR "1/24" framing (that is a baud
transmission ratio, not the 20× storage ratio measured here). **No** bearing on
the cognition layer's agent-outcome effect (governed by CLAIMS.md B6).

## Proposed CLAIMS.md entry (add only with this artifact committed)

> **E1** — On SciFact with potion-base-8M static embeddings under exact ranking,
> TSQ ternary quantization (a) beats 1-bit sign binarization on nDCG@10 by
> +0.039 (paired-bootstrap 95% CI [+0.015, +0.063]) at 20× float32 compression,
> and (b) retains 88% of float32 nDCG@10 (fails a 95% retention bar; int8 is
> near-lossless at 4×). Verdict NULL per prereg. Recall@100 retention 97.2%.
> Evidence: `experiments/e1_single_stage/results.json` + `report.md`, prereg SHA256 in
> `prereg.sha256`. Boundary: single dataset/embedder/exact-ranking; no SDR claim.

## Next experiment (pre-suggested, not run)

Test TSQ as a **first-stage recall filter**: TSQ top-N retrieval → float rerank,
measured as end-to-end nDCG@10 vs latency/memory, against an int8 first stage.
The recall@100 result above predicts this is where TSQ's 20× compression pays
off without the single-stage quality penalty. Preregister before running.
