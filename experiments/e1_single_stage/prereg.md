# Preregistration: Is TSQ Useful for Compressed Vector Retrieval?

Status: **FROZEN before any eval run.** Frozen 2026-06-18.
Discipline mirrors `Wutai_observatory/wutai_clinic/`: the decision rule below is
fixed before data is seen; the claim boundary is fixed; results may not exceed it.

A SHA256 of this file is recorded in `prereg.sha256` at freeze time. Any edit
after freeze invalidates the preregistration and must be logged in `report.md`.

---

## 1. Object under test

`src/routing/ternary-semantic.ts` — `TernarySemanticEncoder.encode()`. A
parameter-free Information-Bottleneck quantizer mapping a float embedding to a
ternary `{-1,0,+1}` vector: per vector, `θ = (2/9)·std(x)`; centered value
`> +θ → +1`, `< −θ → −1`, else `0`. The zero band is its only structural
difference from trivial sign binarization. **The experiment exists to measure
whether that zero band earns its keep for compressed retrieval.**

## 2. Hypotheses

- **H0 (null):** TSQ does not retain acceptable retrieval quality, OR its
  quality is indistinguishable from cheaper trivial baselines.
- **H1 (claim under test):** TSQ retains acceptable quality at materially lower
  memory than float32 AND its zero band beats sign-binary.

## 3. Metrics

- **Primary:** nDCG@10 on held-out test queries.
- **Secondary:** Recall@10, Recall@100.
- **Cost:** honest packed bytes/vector (NOT the source header's "1/24" SDR baud
  figure, which is a transmission ratio, not a storage ratio).

Let `N = nDCG@10(float32)`, `T = nDCG@10(TSQ)`, `S = nDCG@10(sign-1bit)`.

## 4. Frozen decision rule

Three gates, all numbers fixed here:

- **G1 Retention (vs ceiling):** `T / N ≥ 0.95`.
- **G2 Must-beat-sign (the crux):** `T − S ≥ 0.01` absolute nDCG@10 **AND** the
  paired-bootstrap 95% CI lower bound of `T − S` is `> 0`.
- **G3 Materiality (memory):** TSQ packed bytes/vector `≤ 0.25 ×` float32
  bytes/vector (≥4× reduction).

**Verdict mapping (frozen):**

- **TSQ WINS** ⟺ G1 ∧ G2 ∧ G3.
- **TSQ LOSES (negative)** ⟺ `T − S < 0.01` (zero band adds nothing over
  sign-binary), *regardless* of retention. This is the headline adversarial
  outcome the artifact is built to expose.
- **NULL / inconclusive** otherwise.

Uncertainty: 95% bootstrap CIs over per-query nDCG@10 for N, T, S; paired
bootstrap CI for `T − S` (10000 resamples, seed 20260618).

## 5. Sanity / manipulation checks (ALL must pass before the verdict is read)

1. **Parity:** Python ternary port is byte-identical to the TS encoder on a
   shared vector set (fixture goldens + sampled real embeddings). Gate: 0
   mismatching trits.
2. **Baseline ballpark:** float32 nDCG@10 must land in a sane range for the
   model+dataset; assert `0.45 ≤ N ≤ 0.80`. Outside → pipeline broken, halt.
3. **Sparsity sanity:** mean TSQ zero-fraction ∈ `[0.10, 0.30]` (Gaussian
   expectation for θ=(2/9)σ ≈ 0.176). Outside → flag, do not silently proceed.
4. **σ-cancellation:** decode(σ)-cosine ranking == raw-trit-cosine ranking
   (identical top-100 order). Asserted by unit test.
5. **Determinism:** fixture-mode harness produces byte-identical `results.json`
   across two runs.

## 6. Dataset & embedder (frozen choices)

- **Dataset:** BEIR SciFact (~5,183 corpus docs, 300 test queries, qrels).
  Obtained as raw `corpus.jsonl` / `queries.jsonl` / `qrels/test.tsv` (no `beir`
  package). Fallback: NFCorpus.
- **Embedder:** `model2vec` static `minishlab/potion-base-8M` (numpy+tokenizers,
  no torch). Embeddings L2-normalized, cached to `.npz`.
- **Always-runnable fixture:** a tiny seeded synthetic corpus/queries/qrels so
  the harness + all tests run end-to-end with zero downloads. CI exercises
  fixture mode; the SciFact run is the headline.

## 7. Method matrix

`{float32 (ceiling), TSQ-ternary (under test), sign-1bit (adversarial control),
int8 (control)}` × `{nDCG@10, Recall@10, Recall@100, packed bytes/vector,
sparsity}`. Ranking: brute-force exact dot product (no ANN, to avoid conflating
ANN recall loss with quantization loss).

## 8. Claim boundary (frozen)

Allowed: a statement about whether TSQ's zero band earns its keep for
compressed retrieval **on this single dataset, this single static embedder,
under brute-force exact ranking**.

NOT allowed: generalization to other embedders, other datasets, ANN regimes, or
any claim about the SDR/baud "1/24" framing; no claim about the cognition layer's
agent-outcome effect (that remains governed by CLAIMS.md B6).
