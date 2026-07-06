# Preregistration E5(a): Vectorized Ternary IVF — Speedup at Large Corpus Scale

Status: **FROZEN before any E5(a) run.** Frozen 2026-06-18. SHA256 in `prereg.sha256`.

## 1. Motivation (the only open gap)

E5(b) realized TSQ's 20× storage as a queryable, search-faithful index on which
the two-stage WIN holds — but the pure-numpy reference IVF was *slower* than
brute force at 5k docs. E4 likewise found no ANN latency benefit at 5k scale.
Both pointed to the same open question: **does a vectorized ternary IVF beat
brute force at large corpus scale, and where is the crossover?** E5(a) answers it.

## 2. Object under test

A **vectorized** ternary IVF search (no per-cell / per-vector Python loops;
batched int8-trit matrix dot products; loop only over queries, as faiss does in
C). Corpus held as an int8-trit matrix for fast compute (1 byte/dim); the at-rest
20× packed storage is the E5(b) representation (reported, not the compute form).

Dataset: **BEIR Quora** — 522,931 corpus docs (short duplicate-question texts),
test queries subsampled to 200 (with qrels) for timing. Embedder: model2vec
potion-base-8M. IVF coarse quantizer: MiniBatchKMeans, `K=round(sqrt(N))` per scale.

## 3. Hypotheses

- **H0:** Vectorized ternary IVF gives no meaningful latency advantage over
  brute force at scale (at an nprobe that retains recall), OR recall is not
  retained.
- **H1:** At large N, vectorized IVF achieves ≥2× lower mean query latency than
  brute force at an nprobe retaining ≥95% of exact Recall@100, and the speedup
  grows with corpus size.

## 4. Frozen decision rule

Operating point: at each scale, pick the **smallest nprobe whose IVF Recall@100
≥ 0.95 × exact Recall@100** (the recall-faithful operating point); report its
latency.

- **G1 speedup-at-scale:** at the largest corpus (full Quora), IVF mean query
  latency `≤ 0.5 ×` brute-force mean query latency (≥2× speedup) at that operating
  nprobe.
- **G2 recall-retained:** at full scale, the operating nprobe exists (IVF Recall@100
  ≥ 0.95 × exact Recall@100 is achievable at nprobe < K).
- **G3 WIN-holds-at-scale (descriptive + checked):** two-stage IVF→float-rerank
  recovery at the operating point ≥ 0.95 of float-full nDCG@10.

**Verdict (frozen):**
- **SPEEDUP_AT_SCALE** ⟺ G1 ∧ G2.
- **NO_SPEEDUP** ⟺ at full scale, best speedup at the operating nprobe `< 1.0×`.
- **NULL** otherwise.

Scaling curve (descriptive): brute-force and IVF latency + speedup at corpus
sizes {50k, 100k, 250k, full}, to locate the crossover.

## 5. Sanity checks (all must pass before verdict)

1. **IVF ≤ exact recall** at every (scale, nprobe).
2. **Brute force scales ~linearly:** brute-force mean latency at full ≥ 5× that at
   50k (≈ N ratio 10×, within timing slop) — confirms the timing harness measures
   real work, not fixed overhead.
3. **Vectorized == reference ranking:** vectorized brute-force top-N set equals
   the E5(b) score-faithful ternary ranking on a 5k check (no vectorization bug).
4. **float-full ballpark:** Quora float-full nDCG@10 ∈ [0.50, 0.95].

## 6. Claim boundary (frozen)

A latency/recall statement: a vectorized ternary IVF beats brute force by ≥2× at
~5×10⁵-doc scale while retaining recall and the two-stage WIN, on Quora /
potion-base-8M. Absolute ms are environment-dependent (single host, numpy BLAS);
the **speedup ratio** and **scaling trend** are the claims, not absolute latency.
Int8-trit is the compute representation; 20× packed is the at-rest storage
(E5b). No generalization beyond this dataset/embedder. No bearing on
cognition-layer agent outcomes (CLAIMS.md B6).
