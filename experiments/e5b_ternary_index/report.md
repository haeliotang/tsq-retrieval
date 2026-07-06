# Report E5(b): A Storage-Realized, Queryable Ternary Index

Run date: 2026-06-18. Prereg: `prereg.md` (SHA256 in `prereg.sha256`, frozen
before run). Machine-readable: `results.json`. Dataset: SciFact (cached
potion-base-8M, 5183 docs / 300 queries). Index: packed-trit IVF (5 trits/byte;
k-means K=72 cells; exact ternary cosine within probed cells).

Sanity PASS: pack round-trip lossless; packed size = 52 B = ceil(256/5); IVF
recall ≤ exact; float-full nDCG@10 = 0.506 ∈ [0.45, 0.80].

## Verdict: **TERNARY_INDEX_REALIZED** (frozen rule)

| Gate | Result | Pass |
|---|---|---|
| G1 storage-realized `≤ 0.25× float` | **66.2 B/vec** (codes 52 + centroids 14.2) vs float 1024 → **15.5×**; packed codes alone = 52 B → **20×** | ✅ |
| G2 search-correct (exact mode == TSQ ranking, score-level, top-100) | faithful | ✅ |
| G3 WIN-holds `∃(nprobe,N): recovery ≥ 0.95` | best **1.0005** @ (nprobe=72, N=100) | ✅ |

## nprobe sweep (N=100) — the recall/recovery/latency frontier

| nprobe (of 72) | recovery | IVF Recall@100 | mean query |
|---|---|---|---|
| 1 | 0.377 | 0.263 | 0.20 ms |
| 4 | 0.702 | 0.527 | 0.70 ms |
| 8 | 0.865 | 0.662 | 1.33 ms |
| 16 | **0.959** | 0.755 | 2.60 ms |
| 32 | 0.998 | 0.808 | 5.29 ms |
| 72 (exact) | 1.0005 | 0.835 | 10.76 ms |

Recovery first clears the 0.95 WIN bar at **nprobe=16**; at full probe it matches
E2's exact-ranking recovery (~1.000), confirming the storage-realized index loses
nothing in quality.

## What this establishes

**The 20× storage number from E1 is now a real, queryable, search-faithful
index.** The gap E4 exposed — "off-the-shelf compressed ANN exists for int8 (4×)
and 1-bit (32×) but not ternary" — is closed at the storage + correctness level:

1. **Storage realized.** Corpus lives as packed trits: 52 B/vec (20×) for the
   codes; 66 B/vec (15.5×) including amortized k-means centroids. Both ≪ float's
   1024 B. The resident index never materializes float32.
2. **Search faithful.** Exact mode (probe all cells) reproduces E1's TSQ cosine
   ranking at the score level (lossless base-3 packing + integer dot products).
3. **The two-stage WIN holds on it.** Ternary-IVF first stage → float rerank
   recovers float-equivalent nDCG@10 (1.0005 at full probe; ≥0.95 from
   nprobe=16). The E2/E3/E4 WIN now stands on an index that *actually* stores
   ternary at 20×.

## The honest latency caveat

This is a **pure-numpy reference IVF** (Python per-query/per-cell loop with
transient unpacking), not an optimized index. At full probe it takes ~10.8 ms/query
— **slower** than E4's vectorized brute force (~0.09 ms) on this 5k corpus. So
E5(b) realizes **storage and correctness**, not speed. Speed needs (a) a large
corpus where IVF's candidate pruning pays off (E5(a)) and (b) a vectorized/native
implementation (popcount-style trit dot products on packed codes, batched cell
scans). The latency frontier above is descriptive, not a deployment figure.

## Claim boundary (frozen, not exceeded)

TSQ's ternary representation is storable in a queryable index at ~20× packed
size; exact search over it is faithful to E1's TSQ ranking; the two-stage WIN
holds on it — on SciFact / potion-base-8M. Latency is descriptive only (pure-numpy
reference, small corpus); no speed claim. No generalization beyond this
dataset/embedder. No bearing on cognition-layer agent outcomes (CLAIMS.md B6).

## Proposed CLAIMS.md entry

> **E5b** — A packed-trit IVF index (5 trits/byte) realizes TSQ's storage as a
> queryable index: resident 52 B/vec codes (20×) / 66 B/vec with centroids
> (15.5×) vs float 1024 B; exact mode is score-faithful to E1's TSQ ranking; and
> the two-stage TSQ→float-rerank WIN holds on it (recovery 1.0005 at full probe,
> ≥0.95 from nprobe=16) on SciFact/potion-base-8M. Latency is descriptive only
> (pure-numpy reference, ~10.8 ms/query at 5k docs — no speed claim; → E5a).
> Evidence: `experiments/e5b_ternary_index/{results.json,report.md}`.
