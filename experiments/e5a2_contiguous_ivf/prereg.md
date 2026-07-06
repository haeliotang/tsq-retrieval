# Preregistration E5(a-2): Contiguous-Cell-Layout Ternary IVF

Status: **FROZEN before any E5(a-2) run.** Frozen 2026-06-18. SHA256 in `prereg.sha256`.

## 1. Motivation + explicit prediction (preregistered BEFORE running)

E5(a) found NO_SPEEDUP for a numpy ternary IVF, and **diagnosed the cause**: the
candidate-scoring matmul was already **3.4× faster** than brute force (real FLOP
pruning), but a non-contiguous fancy-index gather (`cf_norm[rows]`, ~74 MB copy/
query) cost **9.9× the matmul** and destroyed the win. That is an implementation
artifact, not a property of ternary IVF.

**Preregistered prediction:** sorting the corpus by cell at build time (so each
cell is a contiguous slice and scoring scans views, never materializing a gathered
copy) will eliminate the dominant cost and flip the result to a **speedup
(≥2×)** at 523k docs, at the same recall-faithful operating nprobe. Stating this
prediction up front is what distinguishes a principled retest from
implementation-fishing.

## 2. Object under test

`ContiguousTernaryIVF`: at build, k-means assigns cells, the corpus is permuted so
cell members are contiguous (`cf_sorted`), and per-cell `[start,end)` ranges are
stored. Search scores each probed cell as a contiguous-slice matmul (a view, no
copy) and merges top-N. Loop over queries; inner loop over the `nprobe` probed
cells (small). Same dataset/embedder/operating-point rule as E5(a): Quora 522,931
docs, 200 test queries, model2vec potion-base-8M, int8-trit compute form.

## 3. Frozen decision rule (identical gates to E5a)

Operating point per scale = smallest nprobe with IVF Recall@100 ≥ 0.95× exact.

- **G1 speedup-at-scale:** at full Quora, ContiguousIVF mean query latency `≤ 0.5×`
  brute-force latency (≥2×) at the operating nprobe.
- **G2 recall-retained:** operating nprobe exists at full scale (unchanged from E5a
  — same IVF recall, only the layout/timing differs).
- **G3 WIN-holds-at-scale:** two-stage recovery at operating point ≥ 0.95.
- **Equivalence check (must hold):** ContiguousIVF returns the **same candidate
  sets** as the E5(a) gather-based IVF at equal (nprobe, N) — the layout change is
  a pure latency optimization, identical retrieval. (Score-multiset identity per
  query, tie-robust.)

**Verdict (frozen):**
- **CONTIGUOUS_SPEEDUP** ⟺ G1 ∧ G2 ∧ equivalence holds.
- **STILL_NO_SPEEDUP** ⟺ full-scale speedup `< 1.0×` despite contiguous layout
  (would refute the E5a diagnosis).
- **NULL** otherwise.

## 4. Sanity checks (all must pass)

1. **Retrieval equivalence:** ContiguousIVF candidate sets == E5a IVF at equal
   (nprobe, N), score-multiset level.
2. **IVF ≤ exact recall** at every (scale, nprobe).
3. **float-full ballpark:** Quora float-full nDCG@10 ∈ [0.50, 0.95].

## 5. Claim boundary (frozen)

A latency statement for the contiguous-layout ternary IVF on Quora/potion-base-8M:
whether eliminating the gather copy yields ≥2× speedup vs BLAS brute force at 523k,
at retained recall and a held two-stage WIN. Absolute ms environment-dependent;
speedup ratio is the claim. No generalization beyond this dataset/embedder/host.
No bearing on cognition-layer agent outcomes (CLAIMS.md B6).
