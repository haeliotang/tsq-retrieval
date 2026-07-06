# TSQ Retrieval — Results Ledger

Central progress tracker for the TSQ-for-retrieval research line. Each experiment
lives in `experiments/<id>/` with a frozen `prereg.md` (+ `prereg.sha256`),
machine-readable `results.json`, and a `report.md`. Mirrors the `wutai_clinic`
CLAIMS.md discipline: a claim enters this ledger only with a committed evidence
artifact; verdicts use the decision rule frozen in that experiment's prereg.

Question under investigation: **is the TSQ ternary zero band (`θ=(2/9)σ`,
`src/routing/ternary-semantic.ts`) useful for compressed vector retrieval, and
in what deployment shape?**

## Scope & maturity (read first — corrections, 2026-06-18)

Two premises must NOT be misread when planning on top of this line:

1. **Retrieval integration is greenfield — zero production consumers.**
   `ternary-semantic.ts` is a standalone, isolated encoder class. Per
   `models/cognition_ablation_v1/tsq_scope_correction.md` (2026-06-12): memory
   retrieval uses a **separate** provider stack (`memory-tool.ts` →
   `manager.ts` → `embeddings-{openai,gemini,...}`), stores vectors as **Float32**
   in `chunks_vec`, and never touches TSQ. TSQ's only production consumer is the
   (default-off) oracle/cognition stack, now on the `DELETION_REVIEW.md` list.
   So this line is **not "closed-loop"** — it is greenfield: no index-side
   consumer, no BitNet pipeline, no production benchmark. The E1–E9 experiments
   are exactly that — a fresh standalone port tested from zero.

2. **"20×" is this subproject's measured packed figure, not the source's.**
   Production `encode()` emits unpacked `Int8Array` (1 byte/trit → only **4×** vs
   Float32). The ~20× compression is realized by bit-packing (5 trits/byte) that
   **this subproject implements** (`src/tsq_retrieval/packed_ternary.py`) and
   measures — NOT the source. The source comment's `1/24` is an **SDR 1200bps
   transmission/baud** figure (`calculateSdrBandwidthGain`), never a storage
   ratio; it is not used here.

Also: the cognition-layer ablation (P7) was a **global NULL** (McNemar p=0.052,
H0 not rejected), not a clean refutation; the only confirmed effect was a
mechanism-level bug (the DIVERGENT gate destroying correct answers under TSQ).
This line is independent of that result by construction.

## Experiment ledger

| ID | Question | Dataset / embedder | Verdict | Evidence |
|----|----------|--------------------|---------|----------|
| **E1** | Single-stage: does TSQ replace float embeddings for retrieval? | SciFact / potion-base-8M | **NULL** — beats 1-bit sign (+0.039 nDCG@10, CI excl. 0) at 20× compression, but retains only 88% of float nDCG@10; int8 near-lossless at 4×. | [e1_single_stage/](experiments/e1_single_stage/) |
| **E2** | Two-stage: TSQ recall filter (top-N) + float rerank? | SciFact / potion-base-8M | **WIN** — recovers float-equivalent nDCG@10 at N=50 (recovery 1.0002), 20× index, 5× smaller than int8 at tied quality. | [e2_rerank/](experiments/e2_rerank/) |
| **E3** | Cross-dataset replication of E1+E2 | NFCorpus / potion-base-8M | **REPLICATES** — single-stage NULL (TSQ beats sign +0.019, retains 92% of float); two-stage WIN (recovery 1.0026 @N=50, tied with int8 at 5× less memory). | [e3_nfcorpus/](experiments/e3_nfcorpus/) |
| **E4** | Does the two-stage WIN survive a real ANN (faiss-HNSW) index? | SciFact / potion-base-8M | **ANN_SURVIVES (quality) / latency null** — WIN holds under HNSW (recovery 0.986, recall fidelity 0.998); but 1.0× speedup at 5k-doc scale (ANN latency needs large corpora); no native ternary compressed index exists. | [e4_ann/](experiments/e4_ann/) |
| **E5b** | Build a storage-realized, queryable ternary index (close E4's gap) | SciFact / potion-base-8M | **TERNARY_INDEX_REALIZED** — packed-trit IVF stores 52 B/vec codes (20×) / 66 B with centroids (15.5×), search faithful to E1 ranking, two-stage WIN holds (recovery 1.0005). Latency descriptive only (pure-numpy, no speed claim). | [e5b_ternary_index/](experiments/e5b_ternary_index/) |
| **E5a** | Does a vectorized ternary IVF beat brute force at large scale? | Quora 523k / potion-base-8M | **NO_SPEEDUP** (honest negative) — 0.30× at 523k; diagnosed: FLOP pruning real (matmul 3.4× faster) but non-contiguous gather copy (9.9× the matmul) dominates. WIN+recall still hold. | [e5a_scale_latency/](experiments/e5a_scale_latency/) |
| **E5a2** | Does fixing the gather (contiguous cell layout) flip it? | Quora 523k / potion-base-8M | **CONTIGUOUS_SPEEDUP** — 2.38× faster than brute @ 523k, retrieval-equivalent to E5a (pure latency fix, 8× faster than E5a's gather IVF), recall + WIN retained. | [e5a2_contiguous_ivf/](experiments/e5a2_contiguous_ivf/) |
| **E6** | Do E1/E2 hold on a different embedder? | SciFact / potion-retrieval-32M (retrieval-tuned, 512-dim) | **REPLICATES** — single-stage NULL (beats sign +0.051; retention 0.945), two-stage WIN (recovery 0.997); TSQ quantizer confirmed dimension-agnostic. | [e6_embedder/](experiments/e6_embedder/) |
| **E7** | Is the principled (2/9)σ threshold empirically optimal? (depth) | SciFact / potion-base-8M | **SUBOPTIMAL (point-estimate; within noise)** — (2/9) sits on a broad optimal plateau; peak α≈0.30 trends +0.012 nDCG / −21B but inside CI. Robust: no α escapes single-stage NULL (intrinsic ternary gap); two-stage recovery ≈1.0 for ALL α (threshold-insensitive where it matters). | [e7_threshold/](experiments/e7_threshold/) |
| **E8** | Can a float query (asymmetric/ADC) rescue single-stage TSQ? (depth) | SciFact / potion-base-8M | **NO_ASYMMETRIC_BENEFIT** — +0.014 nDCG over symmetric but within noise (CI straddles 0), retention 0.908 < 0.95. With E7, confirms the single-stage gap is intrinsic to ternary; two-stage unaffected. | [e8_asymmetric/](experiments/e8_asymmetric/) |
| **E9** | Does TSQ stack with dim-reduction (PCA + ternary)? (depth) | SciFact / potion-base-8M | **COMPRESSION_STACKS (modest)** — PCA-128+ternary ≈39× asymptotic @ recovery 0.973 (vs ternary-alone 20×), but hard ceiling near 40× (PCA-96/51× → 0.919); recall filter collapses past it. | [e9_dim_stack/](experiments/e9_dim_stack/) |

Amendments: [amendment_A_rerank_sanity.md](experiments/amendment_A_rerank_sanity.md) — corrected an unsound two-stage sanity check (reranked-nDCG monotonicity → first-stage-recall monotonicity); gates/verdicts unaffected.

## Headline numbers (SciFact, n=300, exact ranking)

```
                 single-stage nDCG@10   |  2-stage (TSQ→float rerank) nDCG@10   | bytes/vec
float32  (ceil)        0.5064           |        0.5064 (N=50)                  |   1024
int8                   0.5059           |        0.5064 (N=50)                  |    260
TSQ-ternary            0.4456  (NULL)   |        0.5065 (N=50)  (WIN)           |     52
sign-1bit              0.4070           |        0.4989 (N=50)                  |     32
```

## Standing conclusions

1. TSQ's IB zero band is **not cosmetic** — it beats trivial 1-bit binarization
   on recall and on reranked quality (E1, E2).
2. TSQ is a **poor single-stage float replacement** (E1, NULL) but an
   **excellent compressed first-stage recall filter** (E2, WIN): the deployable
   shape is two-stage retrieval, not embedding swap. The single-stage gap is
   **intrinsic to ternary** — neither threshold tuning (E7) nor a full-precision
   asymmetric query (E8) escapes it; and the two-stage WIN is threshold- and
   scheme-insensitive, so the production (2/9)σ symmetric choice is safe.
3. The two-stage quality WIN is **ANN-hardened** (E4: survives faiss-HNSW,
   recovery 0.986) and replicated across **two datasets** (SciFact, NFCorpus)
   **and two embedders** (256-dim general + 512-dim retrieval-tuned; E6) —
   the TSQ quantizer is also dimension-agnostic.
4. TSQ's 20× storage is now a **real queryable index** (E5b: packed-trit IVF,
   search faithful, two-stage WIN holds) — closing E4's "no ternary index" gap.
5. **Speed is now realized too** (E5a2): a contiguous-layout ternary IVF beats
   BLAS brute force by 2.4× at 523k docs, recall + WIN retained. The honest
   detour (E5a NO_SPEEDUP) diagnosed the exact fix (gather copy → contiguous
   slices), which E5a2 confirmed. Quality (E2/E3), ANN-robustness (E4), 20×
   storage (E5b), and ≥2× latency at scale (E5a2) are all in hand.
6. **Compression envelope mapped** (E9): ternary alone = 20× at full quality;
   +PCA-128 ≈ 39× at 97% two-stage recovery; past ~40× the recall filter collapses.
7. Remaining boundary: two static embedders, two retrieval datasets, single host
   (speedup is a ratio, not absolute ms); a C/SIMD/native index is the next lever.

## What is NOT claimed (carried from every prereg)

- No generalization across embedders/datasets/ANN regimes beyond what an
  experiment row above explicitly tested.
- No claim about the source header's SDR "1/24" baud figure (≠ the measured
  storage ratio).
- No bearing on the cognition layer's agent-outcome effect (governed by
  `Wutai_observatory/CLAIMS.md` B6). This line is about TSQ as a standalone
  compressor, independent of the (falsified-as-beneficial) EFE cognition stack.
