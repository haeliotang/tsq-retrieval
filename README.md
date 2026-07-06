# tsq-retrieval

Is a Ternary Semantic Quantization (TSQ) encoder — specifically its `(2/9)σ`
zero band — useful for **compressed vector retrieval**, and in what deployment
shape?

> **Origin.** Extracted from a private research monorepo. The reference TS
> encoder (`TernarySemanticEncoder`) lives in that private codebase; this repo
> carries a byte-faithful Python port pinned to it by committed golden vectors
> (`tests/fixtures/golden_ternary.json`), so everything here — code,
> preregistered experiments, results — is self-contained and reproducible
> without the private code.

A preregistration-first research line: per-experiment decision rules frozen
*before* the run (`experiments/<id>/prereg.md` + `prereg.sha256`), adversarial
baselines, sanity gates that gate interpretation, explicit claim boundaries, and
a byte-faithful Python port pinned to the TS source by a parity test.

## Progress → see [RESULTS.md](RESULTS.md) (the ledger)

- **E1** single-stage — **NULL** (TSQ trades real quality for memory; int8 wins).
- **E2** two-stage recall-filter + float rerank — **WIN** (float-equivalent
  nDCG@10 at 20× index, 5× smaller than int8).
- **E3** NFCorpus cross-dataset replication — **REPLICATES** (single-stage NULL, two-stage WIN on a 2nd dataset).
- **E4** real ANN (faiss-HNSW) first stage — **WIN SURVIVES** on quality (recovery 0.986); latency null at 5k scale.
- **E5b** storage-realized packed-trit ternary index — **REALIZED** (20× queryable index, search faithful, WIN holds).
- **E5a** vectorized ternary IVF speedup at 523k — **NO_SPEEDUP** (honest negative; diagnosed gather-copy artifact).
- **E5a2** contiguous-layout ternary IVF — **CONTIGUOUS_SPEEDUP** (2.4× faster than brute @ 523k; recall + WIN retained).
- **E6** second embedder (potion-retrieval-32M, 512-dim) — **REPLICATES** (single NULL, two-stage WIN; dimension-agnostic).
- **E7** (depth) threshold Pareto sweep — (2/9)σ is on the optimal plateau (point-estimate peak α≈0.3 within noise); single-stage gap intrinsic; two-stage threshold-insensitive.
- **E8** (depth) asymmetric float-query scoring — **NO_ASYMMETRIC_BENEFIT** (lift within noise, retention 0.91<0.95); with E7, single-stage gap confirmed intrinsic.
- **E9** (depth) PCA + ternary stacked compression — **COMPRESSION_STACKS (modest)** (~39× @ 0.973 recovery; hard ceiling near 40×).

## Production integration (the deployment answer)

The research answers the opening question — **deployment shape = two-stage
compressed recall filter**, not a single-stage embedding swap. That recipe has
been wired into the private product's memory retrieval behind a default-off
flag (ternary first-stage recall → Float32 rerank; offline recovery gate
≥ 0.95 vs float). The production code is not part of this repo; this repo is
the preregistered evidence base that integration points back to. One item
remains open there: switching the primary vector table to packed ternary for
the full resident-scan saving (real-store recovery margin measured ~0.95 on
SciFact embeddings — borderline).

## Layout

```
RESULTS.md                  the ledger: every experiment, verdict, evidence link
experiments/<id>/           one folder per experiment:
  prereg.md / prereg.sha256    frozen hypotheses + decision rule (+ integrity hash)
  results.json                 machine-readable metrics, gates, verdict
  report.md                    post-run verdict + honest interpretation
src/tsq_retrieval/          SHARED infrastructure (used by all experiments):
  quantizers · storage · metrics · rank · rerank · beir_io · embed · fixture · harness
scripts/
  run_experiment.py         single-stage matrix     -> experiments/e1_single_stage/
  run_rerank.py             two-stage rerank matrix  -> experiments/e2_rerank/
  parity_emit.ts            invokes the REAL TS encoder for parity
  gen_golden.py             regenerate golden vectors from the TS encoder
tests/                      pytest: parity, quantizers, metrics, sigma-cancel,
                            storage, rerank, ann, packed-ternary, scaling,
                            threshold, asymmetric, dim-stack, e2e, sanity (50 tests)
```

Per-experiment artifacts go under `experiments/<id>/`; code/tests are shared and
stay at top level. A new dataset/question = a new `experiments/<id>/` with its own
frozen prereg, pointed to via `--exp-dir`.

## Run

```bash
python3 -m pytest -q                                   # golden-vector parity always; live TS parity only with TSQ_TS_ENCODER set

python3 scripts/run_experiment.py --fixture            # offline smoke, no downloads
python3 scripts/run_experiment.py --dataset scifact    # E1 (downloads SciFact + model2vec)
python3 scripts/run_rerank.py    --dataset scifact     # E2
python3 scripts/run_ann.py       --dataset scifact     # E4 (needs faiss-cpu)
python3 scripts/run_ternary_index.py --dataset scifact # E5b (packed-trit IVF; numpy+sklearn)
python3 scripts/run_scaling.py --dataset quora          # E5a (vectorized IVF speedup @523k)
python3 scripts/run_scaling.py --contiguous --dataset quora  # E5a2 (contiguous-layout IVF)
python3 scripts/run_threshold.py --dataset scifact     # E7 (threshold Pareto sweep)
python3 scripts/run_asymmetric.py --dataset scifact    # E8 (asymmetric float-query scoring)
python3 scripts/run_dim_stack.py --dataset scifact     # E9 (PCA + ternary stacked compression)

# new dataset into its own experiment folder:
python3 scripts/run_experiment.py --dataset nfcorpus --exp-dir experiments/e3_nfcorpus
python3 scripts/run_rerank.py    --dataset nfcorpus --exp-dir experiments/e3_nfcorpus
```

Dependencies: numpy + scikit-learn (core); `model2vec` for real embedding runs,
`faiss-cpu` for E4 ANN (both no-torch, work on Python 3.14).

Data: nothing to download manually — BEIR corpora (scifact / nfcorpus / quora)
are fetched automatically into `data/` on first use, and embeddings are
generated and cached there by `model2vec`. `data/` is gitignored.

If the reference TS encoder changes, rerun
`TSQ_TS_ENCODER=/path/to/encoder.ts python3 scripts/gen_golden.py` to refresh
`tests/fixtures/golden_ternary.json` (requires access to the private codebase).

## License

MIT
