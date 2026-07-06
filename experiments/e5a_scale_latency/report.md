# Report E5(a): Vectorized Ternary IVF — Speedup at Scale?

Run date: 2026-06-18. Prereg: `prereg.md` (SHA256 in `prereg.sha256`, frozen
before run). Machine-readable: `results.json`. Dataset: BEIR Quora — 522,931
corpus docs, 200 test queries. Embedder: model2vec potion-base-8M. Single host,
numpy BLAS.

Sanity PASS: IVF ≤ exact recall; brute-force latency scales with N; float-full
nDCG@10 = 0.726 ∈ [0.50, 0.95].

## Verdict: **NO_SPEEDUP** (frozen rule) — honest negative

| Gate | Result | Pass |
|---|---|---|
| G1 speedup-at-scale `IVF ≤ 0.5× brute @ operating nprobe` | full-scale speedup **0.30×** (3.3× slower) | ❌ |
| G2 recall-retained (operating nprobe exists) | nprobe=64/723 hits ≥95% recall fidelity | ✅ |
| G3 WIN-holds-at-scale | two-stage recovery **0.974** | ✅ |

## Scaling curve (operating nprobe = smallest with ≥95% recall fidelity)

| corpus N | K cells | brute ms/q | op nprobe | IVF ms/q | speedup |
|---|---|---|---|---|---|
| 50,000 | 224 | 0.623 | 16 | 0.917 | 0.68× |
| 100,000 | 316 | 1.087 | 32 | 4.312 | 0.25× |
| 250,000 | 500 | 2.984 | 64 | 10.01 | 0.30× |
| 522,931 | 723 | 5.268 | 64 | 17.74 | 0.30× |

The pure-numpy ternary IVF is **slower than brute force at every scale**.

## Why it lost (decisive diagnosis — the loss is NOT algorithmic)

Decomposing one query at full scale, nprobe=64 (≈72,636 candidates):

| step | time | note |
|---|---|---|
| IVF candidate **matmul** (score 72k cands) | **1.56 ms** | already **3.4× faster** than brute force's 5.27 ms |
| IVF candidate **gather** (`cf_norm[rows]`, 74 MB copy) | **15.4 ms** | **9.9× the matmul** — dominates everything |

**The FLOP-level pruning works** — scoring only ~14% of the corpus is 3.4× fewer
multiplies than brute force, and the matmul reflects that. The speedup is
destroyed entirely by the **non-contiguous fancy-index gather**: `cf_norm[rows]`
copies a fresh ~74 MB array per query because cell members are scattered across
the corpus. This is an **implementation artifact, not a property of ternary IVF.**

Two compounding factors also raise the required nprobe: ternary vectors have
coarse geometry (heavy cosine ties, low resolution), so k-means cells are less
discriminative → ≥95% recall needs nprobe=64/723 (≈9% of cells), limiting pruning.
But even at that nprobe the matmul already beats brute force; the gather is the
killer.

## What this establishes

- **Latency claim, as preregistered (numpy IVF with on-demand gather): FAILS.**
  numpy BLAS brute force is a very strong baseline at ≤5×10⁵ docs.
- **But the FLOP pruning is real** (matmul 3.4× faster), and the loss is a
  specific, fixable layout artifact: scattered cell members → giant per-query
  copy. The clean test of whether ternary IVF *can* win is a **contiguous
  cell-layout index** (sort corpus by cell once at build; gather becomes a slice,
  no copy) — preregistered separately as **E5(a-2)**, not run here (changing the
  implementation post-hoc to flip a verdict would be implementation-fishing).
- The two-stage WIN and recall still hold at 523k (G2, G3) — only latency fails.

## Claim boundary (frozen, not exceeded)

A latency statement for the **preregistered numpy-IVF-with-gather** implementation
on Quora/potion-base-8M: no speedup vs BLAS brute force up to 523k docs. Absolute
ms are environment-dependent; the speedup ratio is the figure. The diagnosis
(gather-copy dominates, matmul prunes) is measured, not claimed beyond this host.
No bearing on cognition-layer agent outcomes (CLAIMS.md B6).

## Proposed CLAIMS.md entry

> **E5a** — A vectorized numpy ternary IVF does NOT beat numpy-BLAS brute force on
> Quora/potion-base-8M up to 523k docs (operating-point speedup 0.30×); verdict
> NO_SPEEDUP. Diagnosis: the FLOP pruning is real (candidate matmul 3.4× faster
> than brute), but a non-contiguous candidate-gather copy (9.9× the matmul)
> dominates — an implementation artifact. Recall and the two-stage WIN still hold
> at scale (recovery 0.974). A contiguous-cell-layout index is the proper retest
> (→ E5a-2). Evidence: `experiments/e5a_scale_latency/{results.json,report.md}`.
