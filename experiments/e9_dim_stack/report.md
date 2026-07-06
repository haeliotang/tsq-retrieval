# Report E9: Does TSQ Compose with Dimension Reduction? (stacked compression)

Run date: 2026-06-18. Prereg: `prereg.md` (SHA256 in `prereg.sha256`, frozen
before run). Machine-readable: `results.json`. SciFact, potion-base-8M (256-dim).
PCA fit on corpus (sklearn), then ternary-quantize; rerank = full float.

Sanity PASS: raw-ternary @256 reproduces E2 (recovery 1.000); float-full 0.506 ∈
[0.45, 0.80]; recovery monotone non-increasing as PCA dim shrinks; PCA explained
variance recorded.

## Frontier (two-stage recovery@50 = nDCG@10 / float-full 0.5064)

| scheme | expl.var | single nDCG@10 | **2-stage recovery** | first-stage Recall@50 | asymptotic compression* | SciFact-scale compression** |
|---|---|---|---|---|---|---|
| raw-ternary @256 (E2) | — | 0.446 | **1.000** | 0.769 | 20× | 20× |
| PCA-128 + ternary | 0.891 | 0.410 | **0.973** | 0.694 | **39×** | 20.0× |
| PCA-96 + ternary | 0.824 | 0.322 | 0.919 | 0.639 | 51× | 26× |
| PCA-64 + ternary | 0.722 | 0.252 | 0.829 | 0.536 | 79× | 40× |
| PCA-48 + ternary | 0.649 | 0.196 | 0.749 | 0.481 | 102× | 53× |
| PCA-32 + ternary | 0.550 | 0.153 | 0.665 | 0.407 | 146× | 77× |

\* **asymptotic** = packed trits only (1024 / ⌈d'/5⌉) — the resident cost at large
corpus, where the PCA projection matrix amortizes to ~0.
\*\* **SciFact-scale** includes the PCA matrix (256·d'·4 bytes ÷ 5183 docs), which
is large at this tiny corpus.

## Verdict: **COMPRESSION_STACKS** (frozen rule) — but read the two regimes

G1 passes via **PCA-128**: SciFact-scale compression 20.0× (> baseline 19.7×) at
recovery 0.973 ≥ 0.95. But this is a *borderline* pass at SciFact's tiny scale.
The substantive result is the two-regime picture:

1. **Asymptotically (large corpus, PCA matrix overhead → 0), stacking is real:**
   PCA-128 + ternary reaches **39× compression at recovery 0.973** — roughly
   **double** ternary-alone's 20×, for a **2.7 pp** recovery cost. So you *can*
   meaningfully stack the two axes: halve the dimension, then ternary-quantize,
   and the two-stage WIN mostly survives.
2. **But it breaks quickly past that:** PCA-96 (51×) already drops to 0.919
   (< 0.95), and PCA-64 (79×) to 0.829. **The recall filter degrades once PCA
   discards too much variance** (first-stage Recall@50 falls 0.77 → 0.54). The
   usable stacked frontier at recovery ≥ 0.95 tops out around **PCA-128 / ~39×**.
3. **At small corpus the PCA matrix overhead erases the benefit** (PCA-256 costs
   10× not 20× because the 256×256 matrix dominates 5183 docs). Stacking only pays
   when the corpus is large enough to amortize the projection — exactly the regime
   where compression matters.

## What this establishes

TSQ composes with dimension reduction, but **modestly and with a hard ceiling**:
~2× extra compression (20× → ~39×) at a few points of recovery, beyond which the
recall filter collapses. Combined with the rest of the line, the deployable
envelope is now mapped: **ternary alone = 20× at full quality; +PCA-128 ≈ 39× at
97% recovery; past ~40× the two-stage WIN no longer holds.**

## Honest caveats

- Single embedder, single dataset, exact ranking. PCA fit on the corpus (adds a
  fit step + a stored projection matrix; negligible only at large corpus).
- The "COMPRESSION_STACKS" verdict is driven by a borderline SciFact-scale point;
  the honest headline is the **asymptotic 39× @ 0.973**, with the **~40× ceiling**.
- Recovery numbers are point estimates; the 1.000 → 0.973 → 0.919 trend is
  monotone and well outside noise across the steep part of the curve.

## Claim boundary (frozen)

PCA dimension reduction stacks with ternary quantization to ~39× resident
compression at ≥0.95 two-stage recovery (asymptotic), with a hard ceiling near
40×, on SciFact/potion-base-8M. No generalization beyond this dataset/embedder.
No bearing on cognition-layer agent outcomes (CLAIMS.md B6).

## Proposed CLAIMS.md entry

> **E9** — TSQ composes with PCA dimension reduction: PCA-128 + ternary reaches
> ~39× asymptotic compression (vs ternary-alone 20×) at two-stage recovery 0.973
> on SciFact/potion-base-8M, with a hard ceiling near 40× (PCA-96/51× drops to
> 0.919). Stacking is real but modest; the recall filter collapses once PCA
> discards too much variance, and the PCA matrix overhead negates the benefit at
> small corpus. Evidence: `experiments/e9_dim_stack/{results.json,report.md}`.
