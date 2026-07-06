# Amendment A: correction of an unsound rerank sanity check

Date: 2026-06-18. Applies to: `e2_rerank/prereg.md` §6.1 and (inherited)
`e3_nfcorpus/prereg.md` §2. The frozen preregs and their SHA256s are **left
untouched**; this amendment records a correction to a sanity check and is itself
hashed in `amendment_A_rerank_sanity.sha256`.

## What was wrong

The E2 prereg §6.1 declared a REQUIRED sanity check:

> "Rerank monotonicity: `R_x(N)` (reranked nDCG@10) is non-decreasing in N for
> every first stage."

This premise is **theoretically unsound.** The reranked metric is nDCG@10 of the
top-10 after float-reranking the first-stage top-N candidate set. When cosine
scores have ties (frequent on short-document corpora), enlarging N changes which
tied candidates are present and their order, which changes tie-break outcomes in
the reranked top-10. So reranked nDCG@10 is **not** guaranteed monotonic in N.

It happened to hold on SciFact (E2, fewer ties) and **failed on NFCorpus** (E3),
where the dips were ~0.001–0.003 nDCG — about **10× smaller than the bootstrap
CI half-width (~0.030)**, i.e. pure tie-break noise, not a real anomaly.

## Correct check

The quantity that **must** be monotonic in N is **first-stage Recall@N** (more
candidates can only retrieve more relevant docs). It was already recorded and
**did hold** for every stage on both SciFact and NFCorpus.

## Correction applied (code: `src/tsq_retrieval/harness.py`)

- **REQUIRED (gating interpretation):** `first_stage_recall_monotonic` — Recall@N
  non-decreasing in N for every first stage. Sound; catches a real pipeline bug
  if ever violated.
- **ADVISORY (non-gating):** `reranked_ndcg_monotonic_advisory` — reranked nDCG@10
  non-decreasing within a tolerance equal to the largest per-cell bootstrap CI
  half-width. Informational only.

## Effect on verdicts

**None.** The decision-rule gates (G1 recovery, G2 materiality, G3 Pareto-vs-int8)
are unchanged. E2 (SciFact) and E3 (NFCorpus) two-stage verdicts remain
`TSQ_RERANK_WINS`. E2/E3 results.json were regenerated under the corrected sanity
block; gate values and verdicts are byte-identical to the pre-amendment run.

This amendment is logged because the discipline requires that a flawed
preregistered check be corrected transparently, not silently overridden.
