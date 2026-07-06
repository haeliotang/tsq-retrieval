# Preregistration E9: Does TSQ Compose with Dimension Reduction? (stacked compression)

Status: **FROZEN before any E9 run.** Frozen 2026-06-18. SHA256 in `prereg.sha256`.
A **depth** study: ternary quantization (E1–E8) is one compression axis; dimension
reduction is an orthogonal one. Do they **stack** — i.e. PCA-reduce *then*
ternary-quantize — to push the resident index below ternary's 20× while keeping
the two-stage WIN?

## 1. Motivation

E2–E6 fixed the index at "ternary, full dim" (20× storage). Dimension reduction
(PCA; Matryoshka-style truncation in spirit) is a second, independent lever. E9
asks how far the two compress axes stack before the two-stage recall filter fails
— i.e. the real lower bound on resident index size.

## 2. Object & setup

SciFact, potion-base-8M (256-dim). PCA is fit on the corpus (sklearn, no torch),
queries+corpus projected to `d'`, then ternary-quantized. First stage = PCA-d'
-ternary index; rerank = **full original float** (256-dim, on-disk/recomputed).

Schemes: raw-ternary @256 (the E2 baseline, 20×) + PCA-then-ternary at
`d' ∈ {256, 128, 96, 64, 48, 32}`. Metrics per scheme: single-stage nDCG@10,
two-stage recovery@50 (vs float-full), first-stage Recall@50, packed storage
bytes/vec (and PCA-matrix overhead amortized over N), combined compression vs float.

## 3. Frozen decision rule

`float-full nDCG@10 = F`. recovery(scheme) = two-stage nDCG@10 / F. Combined
compression = float bytes/vec (1024) ÷ scheme resident bytes/vec (packed trits of
d' + amortized PCA matrix).

- **G1 stacks usefully:** ∃ `d' < 256` with combined compression `> 20×` (beats
  ternary-only) **and** two-stage recovery `≥ 0.95`.
- **G2 monotone safety:** recovery is non-increasing as d' shrinks (a sound
  degradation shape; a non-monotone jump would signal a PCA/index bug — sanity,
  see §4).

**Verdict (frozen):**
- **COMPRESSION_STACKS** ⟺ G1 (dim-reduction buys extra compression at retained
  two-stage quality). Report the max compression at recovery ≥ 0.95.
- **TERNARY_ALONE_BEST** ⟺ no `d' < 256` reaches recovery ≥ 0.95 at > 20×
  compression (PCA hurts more than it saves).
- **NULL** otherwise.

## 4. Sanity checks (all must pass)

1. **Raw-ternary @256 reproduces E2:** two-stage recovery ≈ 1.0 (±0.02) — the
   baseline point matches the committed E2 result.
2. **PCA variance captured reported:** explained-variance ratio per d' recorded
   (descriptive; ensures PCA fit is real).
3. **Recovery monotone non-increasing in d'** (within bootstrap slop) across the
   PCA points — degradation, not noise.
4. **float-full ballpark:** nDCG@10 ∈ [0.45, 0.80].

Note: PCA at d'=256 is a centering+rotation, so PCA-256-ternary ≠ raw-256-ternary
(per-vector quantization sees rotated coordinates). The raw-ternary @256 baseline
is reported separately; PCA points are the stacked-compression candidates.

## 5. Claim boundary (frozen)

Whether PCA dimension reduction stacks with ternary quantization to push the
resident index below 20× at retained two-stage recovery, on SciFact/potion-base-8M.
Single embedder, single dataset, exact ranking. PCA matrix overhead is amortized
(negligible at large corpus; reported at SciFact scale). No bearing on
cognition-layer agent outcomes (CLAIMS.md B6).
