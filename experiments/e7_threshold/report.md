# Report E7: Is TSQ's (2/9)σ Threshold Empirically Optimal?

Run date: 2026-06-18. Prereg: `prereg.md` (SHA256 in `prereg.sha256`, frozen
before run). Machine-readable: `results.json`. SciFact, potion-base-8M (256-dim).
Sweeps the silence-band threshold `θ = α·σ`; production TSQ fixes α = 2/9 ≈ 0.222.

Sanity PASS: sparsity monotonic in α; α=0 nDCG (0.4062) ≈ sign-1bit (0.4062);
α=2/9 reproduces E1's TSQ (0.4456); float-full 0.506 ∈ [0.45, 0.80].

## The frontier (n=300)

| α | nDCG@10 [95% CI] | retention | sparsity | sparse B/vec | two-stage recovery@50 |
|---|---|---|---|---|---|
| 0.00 (=sign) | 0.4062 [.359,.455] | 0.802 | 0.00 | 288 | 0.985 |
| 0.05 | 0.4179 | 0.825 | 0.05 | 273 | 0.999 |
| 0.10 | 0.4341 | 0.857 | 0.11 | 258 | 0.985 |
| 0.15 | 0.4344 | 0.858 | 0.16 | 242 | 1.001 |
| **0.222 (2/9, prod)** | **0.4456 [.398,.494]** | **0.880** | **0.23** | **221** | **1.000** |
| 0.30 | 0.4573 [.410,.505] | 0.903 | 0.31 | 200 | 1.012 |
| 0.40 | 0.4486 | 0.886 | 0.40 | 173 | 1.009 |
| 0.55 | 0.4411 | 0.871 | 0.52 | 139 | 0.999 |
| 0.75 | 0.4302 | 0.849 | 0.65 | 102 | 1.008 |
| 1.00 | 0.3858 | 0.762 | 0.76 | 69 | 0.964 |

## Verdict: **PRINCIPLED_THRESHOLD_SUBOPTIMAL** (frozen rule) — but read the caveat

The frozen point-estimate gates fire SUBOPTIMAL: G1 fails (production 0.4456 is
2.6% below the swept best at α=0.30, 0.4573); G2 fails (α=0.30 and 0.40 have both
higher nDCG@10 *and* smaller sparse storage than production → Pareto-dominate it on
point estimates).

**Crucial honesty caveat:** the nDCG gap is **+0.0117, well inside the bootstrap
CI half-width (~0.048)** — the CIs of production and the "dominators" overlap
heavily. So the domination is a **point-estimate trend, not a statistically
significant difference.** My prereg's gates used point estimates without requiring
CI separation; a stricter rule would return NULL. Honest reading: **(2/9)σ is not
provably suboptimal — it sits on a broad optimal plateau, just left of the
point-estimate peak.**

## What is robust (beyond noise) — the real findings

1. **A clear plateau-and-decline shape.** Single-stage nDCG@10 rises from sign
   (α=0) to a broad plateau at **α ≈ 0.15–0.40**, then declines. The principled
   (2/9 ≈ 0.222) lands squarely **on the plateau**. The BFT-derived constant is
   empirically reasonable, even if not the exact point-estimate optimum.
2. **No threshold rescues the single-stage NULL.** The best retention anywhere is
   0.903 (α=0.30), still short of the 0.95 bar. **Ternary's single-stage quality
   gap is fundamental, not a threshold artifact** — this strengthens E1's NULL.
3. **The threshold is nearly irrelevant for the deployable use case.** Two-stage
   recovery is ≈1.00 across the entire α∈[0.05, 0.75] range (0.96–1.01). For TSQ's
   actual winning shape (compressed recall filter + float rerank), **the float
   reranker washes out the threshold choice entirely.**
4. **Storage shrinks monotonically with α** (288→69 B/vec), so if one wanted to
   tune for storage at fixed two-stage quality, a *higher* α (e.g. 0.40, 173 B,
   recovery 1.009) is attractive — but this is a deployment knob, not evidence
   against (2/9).

## Bottom line

TSQ's "zero-magic-number" (2/9)σ threshold is **honest and empirically fine** —
on the optimal plateau for single-stage quality, and immaterial for the two-stage
deployment where TSQ actually wins. It is **not** the exact point-estimate optimum
(α≈0.30 trends higher), but that difference is within noise. The deeper, robust
result is that **the single-stage limitation is intrinsic to ternary (no threshold
escapes it), while the two-stage WIN is threshold-insensitive** — which makes the
production choice safe.

## Honest note on the decision rule

The frozen G1/G2 gates compared point estimates without a significance test, so
they label a within-noise trend "SUBOPTIMAL." Future threshold-comparison preregs
should require the dominating α's paired-bootstrap CI on the nDCG difference to
exclude 0 (cf. the must-beat-sign G2 in E1). The verdict above is reported as the
frozen rule produced it, with this caveat foregrounded.

## Claim boundary (frozen)

Threshold characterization on SciFact/potion-base-8M, single static embedder.
Swept α≠2/9 points are research probes, not the production encoder. No
generalization beyond this dataset/embedder. No bearing on cognition-layer agent
outcomes (CLAIMS.md B6).

## Proposed CLAIMS.md entry

> **E7** — Sweeping TSQ's threshold θ=α·σ on SciFact/potion-base-8M: single-stage
> nDCG@10 forms a plateau over α≈0.15–0.40 with the production (2/9≈0.222) on it;
> the point-estimate peak (α=0.30, +0.012 nDCG, −21 B storage) Pareto-dominates
> production but **within bootstrap noise** (CI overlap), so (2/9) is *not provably*
> suboptimal. Robust: no α reaches 0.95 single-stage retention (ternary's gap is
> intrinsic), and two-stage recovery is ≈1.0 across all α (threshold-insensitive
> for the deployable use case). Evidence: `experiments/e7_threshold/{results.json,
> report.md}`.
