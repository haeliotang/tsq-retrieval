# Report E6: Embedder Generality (retrieval-tuned, 512-dim)

Run date: 2026-06-18. Prereg: `prereg.md` (SHA256 in `prereg.sha256`, frozen
before run). Machine-readable: `results.json` (single-stage),
`results_rerank.json` (two-stage). Embedder: model2vec
`minishlab/potion-retrieval-32M` (retrieval-tuned, **512-dim**). Dataset: SciFact.

Sanity PASS: float-full nDCG@10 = 0.633 ∈ preregistered [0.50, 0.90]; TSQ sparsity
0.213 ∈ [0.10, 0.30]; first-stage recall monotonic; recall bound holds.

## Single-stage (E1 rule applied verbatim) — n=300

| Method | nDCG@10 | Recall@100 | bytes/vec |
|---|---|---|---|
| float32 | 0.6331 | 0.9342 | 2048 |
| int8 | 0.6330 | 0.9342 | 516 |
| **TSQ** | 0.5983 | 0.8987 | 103 |
| sign-1bit | 0.5471 | 0.8697 | 64 |

| Gate | Result | Pass |
|---|---|---|
| G1 retention `T/N ≥ 0.95` | 0.945 | ❌ |
| G2 beat-sign | +0.0512, CI [+0.0288, +0.0738] | ✅ |
| G3 materiality | 0.050 (20×) | ✅ |

**Verdict: NULL** — same as E1/E3. Zero band beats sign cleanly (CI excludes 0);
TSQ retains 94.5% of float (just under the 95% bar); int8 near-lossless at 4×.

## Two-stage (E2 rule applied verbatim) — TSQ→float rerank

| | bytes/vec | N=50 nDCG@10 | recovery |
|---|---|---|---|
| float (ceiling) | 2048 | 0.6331 | 1.000 |
| **TSQ** | **103** | 0.6312 | **0.997** |

| Gate | Result | Pass |
|---|---|---|
| G1 recovery | N=50 → 0.997 | ✅ |
| G2 materiality | 0.050 (20×) | ✅ |
| G3 Pareto vs int8 @N=50 | 103 < 516 bytes; diff −0.0019, CI [−0.0075, +0.003] | ✅ |

**Verdict: WINS** — same as E2/E3. TSQ first stage (20× compressed) + float rerank
recovers float-equivalent nDCG@10 at N=50, statistically tied with int8 (CI
straddles 0) at 5× smaller resident index.

## Replication outcome (frozen definition): **REPLICATES**

E6 single-stage == NULL **and** E6 two-stage == WIN, on a **retrieval-tuned,
512-dim** embedder — a genuinely different model from the general-purpose 256-dim
potion-base-8M used in E1–E5. The core TSQ story now holds across:

- **2 embedders** (general 256-dim; retrieval-tuned 512-dim)
- **2 datasets** (SciFact, NFCorpus)

The 512-dim run also confirms TSQ's parameter-free `(2/9)σ` quantizer is
dimension-agnostic (sparsity 0.213, packed 103 B = ceil(512/5), 20× vs float's
2048 B). Higher-dim retrieval-tuned embeddings give higher absolute nDCG (0.63 vs
0.51) but the same relative structure: TSQ > sign single-stage; TSQ→rerank ≈ float
≈ int8 at 5× less memory.

## Claim boundary (frozen)

Adds potion-retrieval-32M (512-dim) on SciFact. Quality + memory only. No
generalization beyond the now-two embedders / two datasets. No bearing on
cognition-layer agent outcomes (CLAIMS.md B6).

## Proposed CLAIMS.md entry

> **E6** — E1/E2 verdicts replicate on a second embedder
> (`potion-retrieval-32M`, retrieval-tuned, 512-dim) on SciFact: single-stage NULL
> (TSQ beats sign +0.051, CI [+0.029, +0.074]; retention 0.945), two-stage WIN
> (recovery 0.997 at N=50, tied with int8 at 5× smaller index). TSQ quantizer
> confirmed dimension-agnostic. Evidence:
> `experiments/e6_embedder/{results.json,results_rerank.json,report.md}`.
> Boundary: 2 embedders / 2 datasets / exact + quality+memory.
