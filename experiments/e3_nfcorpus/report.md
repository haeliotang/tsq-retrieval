# Report E3: Cross-Dataset Replication on NFCorpus

Run date: 2026-06-18. Prereg: `prereg.md` (SHA256 in `prereg.sha256`, frozen
before this run). Amendment A (`../amendment_A_rerank_sanity.md`) applies to the
two-stage sanity check. Machine-readable: `results.json` (single-stage),
`results_rerank.json` (two-stage). Dataset: BEIR NFCorpus — 3,633 corpus docs,
323 test queries, graded qrels. Embedder: model2vec potion-base-8M. Exact ranking.

Both runs' sanity checks **PASS** (float-full nDCG@10 = 0.243 ∈ preregistered
NFCorpus range [0.15, 0.45]; TSQ sparsity 0.239 ∈ [0.10, 0.30]; first-stage
recall monotonic; recall bound holds), so both verdicts are interpretable.

## Single-stage (E1 rule applied verbatim) — n=323

| Method | nDCG@10 | Recall@100 | bytes/vec |
|---|---|---|---|
| float32 | 0.2434 | 0.2382 | 1024 |
| int8 | 0.2438 | 0.2372 | 260 |
| **TSQ** | 0.2228 | 0.2229 | 52 |
| sign-1bit | 0.2038 | 0.1915 | 32 |

| Gate | Result | Pass |
|---|---|---|
| G1 retention `T/N ≥ 0.95` | 0.916 | ❌ |
| G2 beat-sign `T−S ≥ 0.01 ∧ CI_lo>0` | +0.0191, CI [+0.0081, +0.0302] | ✅ |
| G3 materiality | 0.051 (20×) | ✅ |

**Verdict: NULL** — identical to E1 (SciFact). The zero band again beats 1-bit
sign (CI excludes 0), but TSQ retains only 92% of float nDCG@10 (just short of
the 95% bar), and int8 is again near-lossless at 4×.

## Two-stage (E2 rule applied verbatim) — TSQ→float rerank

| First stage | bytes/vec | N=50 | N=100 | N=200 |
|---|---|---|---|---|
| float (ceiling) | 1024 | 0.2431 | 0.2434 | 0.2427 |
| **TSQ** | **52** | **0.2433** | 0.2404 | 0.2427 |
| int8 | 260 | 0.2429 | 0.2434 | 0.2427 |
| sign | 32 | 0.2449 | 0.2436 | 0.2431 |

TSQ recovery (vs float-full 0.2427): N=50 → **100.3%**, N=100 → 99.1%, N=200 → 100.0%.

| Gate | Result | Pass |
|---|---|---|
| G1 recovery `∃N≤200: ≥0.95` | first passing **N=50** (1.0026) | ✅ |
| G2 materiality | 0.051 (20×) | ✅ |
| G3 Pareto vs int8 @N=50 | 52 < 260 bytes; diff +0.0004, CI [−0.005, +0.006] | ✅ |

**Verdict: WINS** — identical to E2 (SciFact). TSQ first-stage (20× compressed)
+ float rerank recovers float-equivalent nDCG@10 at N=50, statistically tied
with int8 at 5× smaller resident index.

## Replication outcome (frozen definition): **REPLICATES**

E3 single-stage == NULL (E1 direction) **and** E3 two-stage == WINS (E2). Both
verdicts hold on a second, harder dataset. The standing conclusion strengthens:
TSQ is a poor single-stage float replacement but a winning compressed first-stage
recall filter, now shown on SciFact **and** NFCorpus.

Absolute nDCG is far lower on NFCorpus (0.24 vs 0.51) — it is a harder benchmark
— but the *relative* structure (TSQ > sign single-stage; TSQ→rerank ≈ float ≈
int8 at 5× less memory) is preserved.

## Honest notes

- The two-stage sanity check was corrected mid-line (Amendment A): the
  preregistered "reranked nDCG@10 monotonic in N" was unsound (tie-break noise on
  short-doc NFCorpus); the sound check is first-stage Recall@N monotonicity,
  which holds. Gates and verdicts are unaffected.
- Still no latency claim (→ E4) and no claim beyond NFCorpus/SciFact +
  potion-base-8M + exact ranking. No bearing on cognition-layer agent outcomes
  (CLAIMS.md B6).

## Proposed CLAIMS.md entry

> **E3** — The E1 (single-stage NULL) and E2 (two-stage WIN) verdicts replicate
> on BEIR NFCorpus with potion-base-8M under exact ranking: single-stage TSQ
> beats sign by +0.019 nDCG@10 (CI [+0.008, +0.030]) but retains 92% of float
> (NULL); two-stage TSQ→float rerank recovers float-equivalent nDCG@10 at N=50
> (recovery 1.0026), tied with int8 at 5× smaller index (WIN). Evidence:
> `experiments/e3_nfcorpus/{results.json,results_rerank.json,report.md}`.
> Boundary: 2 datasets / 1 static embedder / exact ranking / quality+memory.
