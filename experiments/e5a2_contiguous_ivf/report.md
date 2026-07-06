# Report E5(a-2): Contiguous-Cell-Layout Ternary IVF

Run date: 2026-06-18. Prereg: `prereg.md` (SHA256 in `prereg.sha256`, frozen
before run, with an **explicit prediction**). Machine-readable: `results.json`.
Dataset: Quora 522,931 docs / 200 test queries, model2vec potion-base-8M.

Sanity PASS: IVF ≤ exact recall; brute-force scales with N; float-full nDCG@10 =
0.726 ∈ [0.50, 0.95]; **retrieval equivalence vs E5(a) gather IVF = True**.

## Verdict: **CONTIGUOUS_SPEEDUP** (frozen rule) — prediction confirmed

| Gate | Result | Pass |
|---|---|---|
| G1 speedup-at-scale `IVF ≤ 0.5× brute` | full-scale **2.38×** faster | ✅ |
| G2 recall-retained (operating nprobe=64/723) | ≥95% recall fidelity | ✅ |
| G3 WIN-holds (two-stage recovery) | **0.974** | ✅ |
| Equivalence vs gather IVF (identical retrieval) | score-multiset identical | ✅ |

## Scaling curve (operating nprobe = ≥95% recall fidelity)

| corpus N | brute ms/q | op nprobe | contiguous IVF ms/q | speedup | (E5a gather IVF) |
|---|---|---|---|---|---|
| 50,000 | 0.618 | 16 | 0.219 | **2.82×** | 0.68× |
| 100,000 | 1.185 | 32 | 0.575 | **2.06×** | 0.25× |
| 250,000 | 2.841 | 64 | 1.617 | **1.76×** | 0.30× |
| 522,931 | 5.257 | 64 | 2.211 | **2.38×** | 0.30× |

## What this establishes — the E5(a) diagnosis was exactly right

At 522,931 docs the **only** change from E5(a) is the corpus layout (sort by cell
→ contiguous slices → scan views, no gather copy). Same k-means, same nprobe,
same retrieval (equivalence gate PASS), same recall, same two-stage WIN. Result:

> **17.7 ms/query (E5a, 0.30×) → 2.21 ms/query (E5a-2, 2.38×)** — an **8× latency
> improvement from the layout fix alone**, confirming that E5(a)'s loss was the
> non-contiguous gather copy, not the algorithm.

The latency gap — the last open item in the whole TSQ line — is now closed: a
vectorized ternary IVF with contiguous cell storage beats numpy-BLAS brute force
by ~2.4× at half-a-million docs, while retaining recall and the two-stage WIN.

Speedup is non-monotonic across N (2.82× → 1.76× → 2.38×) because the operating
nprobe jumps with K (16→32→64) and timing has host slop; the claim is the ≥2×
band at scale, not a smooth curve.

## Honest caveats

- Single host, numpy BLAS, 200 queries; absolute ms are environment-dependent —
  the **speedup ratio** is the claim. A C/SIMD index (faiss) would shift both
  baselines; this shows the *algorithmic* pruning is realizable in vectorized
  numpy once the layout artifact is removed.
- Compute form is int8 trits (1 byte/dim); at-rest storage is the E5(b) packed
  20× form. The 2.4× speedup and the 20× storage are both real, on their
  respective representations.

## Claim boundary (frozen)

A latency statement for the contiguous-layout ternary IVF on Quora/potion-base-8M:
≥2× faster than BLAS brute force at 523k docs, retrieval-equivalent to the gather
IVF, recall retained, two-stage WIN held. No generalization beyond this
dataset/embedder/host. No bearing on cognition-layer agent outcomes (CLAIMS.md B6).

## Proposed CLAIMS.md entry

> **E5a2** — A contiguous-cell-layout vectorized ternary IVF beats numpy-BLAS
> brute force by 2.38× at 523k docs (Quora/potion-base-8M) at the recall-faithful
> operating point, retrieval-equivalent to the E5(a) gather IVF (so a pure latency
> optimization), with recall retained and two-stage recovery 0.974. Confirms the
> E5(a) diagnosis (gather copy, not algorithm). Evidence:
> `experiments/e5a2_contiguous_ivf/{results.json,report.md}`.
