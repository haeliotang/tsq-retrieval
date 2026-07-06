# Report E4: Does the Two-Stage WIN Survive a Real ANN Index?

Run date: 2026-06-18. Prereg: `prereg.md` (SHA256 in `prereg.sha256`, frozen
before run). Machine-readable: `results.json`. Dataset: SciFact (cached
potion-base-8M, 5183 docs / 300 queries). Index: faiss `IndexHNSWFlat`, IP on
L2-normalized, M=32 / efConstruction=200 / efSearch=64, single-thread.

Sanity PASS: ANN recall ≤ exact recall (all stages); float-full nDCG@10 = 0.506 ∈ [0.45, 0.80].

## Results — HNSW first stage → float rerank (n=300)

| First stage | N=50 nDCG@10 (recovery) | N=100 nDCG@10 | ANN/exact Recall@50 | mean query |
|---|---|---|---|---|
| float | 0.5039 (0.995) | 0.5039 | 0.784 / 0.807 | 0.062 ms |
| **tsq** | **0.4992 (0.986)** | 0.4950 (0.978) | 0.767 / 0.769 | 0.071 ms |
| int8 | 0.5039 (0.995) | 0.5039 | 0.784 / 0.807 | 0.060 ms |
| sign | 0.4911 (0.970) | 0.4946 | 0.699 / 0.712 | 0.073 ms |

float-full (exact, full corpus) nDCG@10 = 0.5064.

## Verdict: **ANN_SURVIVES** (frozen rule)

| Gate | Result | Pass |
|---|---|---|
| G1 win-survives `∃N≤100: recovery ≥ 0.95` | N=50 → 0.9857 | ✅ |
| G2 recall-fidelity `ANN Recall@N ≥ 0.95× exact` | 0.767/0.769 = **0.998** | ✅ |
| G3 latency (descriptive, non-gating) | HNSW 0.085 ms vs brute 0.088 ms → **1.0×** | — |

## What this establishes

**The two-stage TSQ WIN is ANN-hardened.** Replacing exact brute-force with
approximate HNSW search costs TSQ only ~1.4% recovery (100.0% exact → 98.6% HNSW)
and preserves 99.8% of its exact first-stage recall. The "exact ranking" caveat
carried in every prior claim boundary (E1–E3) is **removed for SciFact**: TSQ as
a compressed first-stage recall filter still recovers near-float nDCG@10 when the
first stage is a real ANN index.

## The honest null: no latency speedup at this scale (G3)

HNSW gave **1.0× speedup** — i.e. none — over brute force. This is expected and
truthful: at 5,183 docs, exact brute force (5k×256 dot products) is already
~0.09 ms/query, below HNSW's graph-traversal overhead. **ANN's latency advantage
only materializes at large corpus scale (≫10⁵–10⁶ vectors).** This experiment
therefore validates the *quality* survival of the two-stage WIN under ANN, but
**does not** demonstrate a latency benefit — that needs a large-corpus follow-up.

## Memory reality under real compressed indexes (descriptive, prereg §7)

`IndexHNSWFlat` stores float32 for all four representations, so it does NOT
realize TSQ's 20× representation memory. Measured byte cost of faiss indexes that
*do* compress natively:

| repr | faiss index | bytes/vec | vs float |
|---|---|---|---|
| float | IndexFlatIP | 1024 | 1× |
| int8 | IndexScalarQuantizer SQ8 | 256 | 4× |
| sign | IndexBinaryFlat | 32 | 32× |
| **ternary (TSQ)** | **none exists** | — | (packed ~52 B = 20× if one existed) |

**Key deployment finding:** off-the-shelf compressed ANN indexes exist for int8
(4×) and 1-bit (32×) — but **not for ternary**. TSQ's measured 20× storage
advantage (E1) has no native ANN index to realize it. Closing that gap (a
ternary/packed-trit compressed ANN index, or PQ with a ternary codebook) is the
natural E5.

## Claim boundary (frozen, not exceeded)

Quality survival of the two-stage WIN under faiss-HNSW on SciFact / potion-base-8M.
**No latency-benefit claim** (none observed at this scale; large-corpus follow-up
needed). No representation-level index-memory claim (HNSWFlat is float32; native
ternary index does not exist). No generalization beyond this dataset/embedder/ANN
config. No bearing on cognition-layer agent outcomes (CLAIMS.md B6).

## Proposed CLAIMS.md entry

> **E4** — The two-stage TSQ→float-rerank WIN survives an approximate faiss-HNSW
> first stage on SciFact/potion-base-8M: recovery 0.986 at N=50 (vs 1.000 exact),
> ANN recall fidelity 0.998. No latency speedup at 5k-doc scale (HNSW 1.0× vs
> brute force) — ANN latency benefit requires large corpora (→ E5). Off-the-shelf
> compressed ANN exists for int8 (4×) and 1-bit (32×) but not ternary, so TSQ's
> 20× storage advantage is not yet index-realizable. Evidence:
> `experiments/e4_ann/{results.json,report.md}`. Boundary: quality only, single
> dataset/embedder/ANN config, no latency/index-memory claim.
