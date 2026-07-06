# Preregistration E7: Is TSQ's Principled (2/9)σ Threshold Empirically Optimal?

Status: **FROZEN before any E7 run.** Frozen 2026-06-18. SHA256 in `prereg.sha256`.
A **depth** study (not breadth): it interrogates TSQ's single distinctive design
choice — the parameter-free quantization threshold.

## 1. The design claim under test

TSQ (`src/routing/ternary-semantic.ts`) sets its silence-band threshold to
`θ = BFT_VARIANCE_PRIOR · σ = (2/9)σ ≈ 0.222σ`, advertised as "zero magic
numbers" — derived from the BFT fault fraction f=1/3, not tuned. The zero band
is TSQ's only structural feature vs sign binarization.

**"Principled" does not imply "empirically good."** E7 turns the fixed threshold
into a swept knob `θ = α·σ` and asks: is the production α=2/9 actually a good
operating point on the storage↔quality frontier, or is it arbitrary?

The production encoder is unchanged; the parity test still pins α=2/9 to the TS
source. The sweep is a research probe of the design space *around* the fixed
threshold (Python `theta_mult` param; default = 2/9 = the real encoder).

## 2. Object & setup

Single-stage and two-stage retrieval on SciFact (potion-base-8M, 256-dim, the
E1/E2 setup), sweeping `α ∈ {0.0, 0.05, 0.10, 0.15, 2/9≈0.222, 0.30, 0.40, 0.55,
0.75, 1.0}`. α=0 ≈ sign binarization (no zero band); larger α → more zeros →
sparser → smaller sparse-index storage but more information loss.

Per α, measure: single-stage nDCG@10 (+95% CI), sparsity, sparse-index
bytes/vec, two-stage recovery (TSQ→float rerank, N=50).

## 3. Frozen decision rule

Let `best = max over swept α of single-stage nDCG@10`; `prod = nDCG@10 at α=2/9`.

- **G1 near-optimal:** `prod ≥ 0.99 × best` (production within 1% of the best
  swept threshold for single-stage quality).
- **G2 not Pareto-dominated:** no swept α has *both* higher nDCG@10 *and* ≤ the
  sparse-storage bytes of production (α=2/9).

**Verdict (frozen):**
- **PRINCIPLED_THRESHOLD_NEAR_OPTIMAL** ⟺ G1 ∧ G2.
- **PRINCIPLED_THRESHOLD_SUBOPTIMAL** ⟺ some α beats production single-stage
  nDCG@10 by > 1% (G1 fails) — report the dominating α.
- **NULL** otherwise (e.g. dominated only on storage, not quality).

Descriptive (non-gating): the full storage↔quality Pareto curve with production
marked; and whether ANY α achieves single-stage retention ≥0.95 vs float (i.e.
whether tuning the threshold can escape E1's single-stage NULL).

## 4. Sanity checks (all must pass)

1. **Sparsity monotonic in α:** higher threshold ⇒ ≥ as many zeros (sound;
   catches an encoder bug).
2. **α=0 ≈ sign:** at α=0, sparsity ≈ 0 and nDCG@10 ≈ the E1 sign-1bit value
   (±tolerance) — anchors the sweep to a known baseline.
3. **α=2/9 reproduces E1 TSQ:** single-stage nDCG@10 at production α equals E1's
   TSQ value (0.4456) within tolerance — the sweep's production point is the real
   encoder.
4. **float-full ballpark:** float-full nDCG@10 ∈ [0.45, 0.80].

## 5. Claim boundary (frozen)

A statement about whether TSQ's (2/9)σ threshold is near-optimal / Pareto-undominated
for single-stage quality on SciFact/potion-base-8M, and what the threshold↔storage↔
quality frontier looks like. No generalization beyond this dataset/embedder. The
swept α≠2/9 points are research probes, NOT the production encoder. No bearing on
cognition-layer agent outcomes (CLAIMS.md B6).
