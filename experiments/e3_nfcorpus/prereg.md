# Preregistration E3: Cross-Dataset Replication on NFCorpus

Status: **FROZEN before any E3 run.** Frozen 2026-06-18.
SHA256 in `prereg.sha256`. This is a **replication**: it re-applies the E1
(single-stage) and E2 (two-stage rerank) decision rules — unchanged — to a
second, harder dataset, to test whether the verdicts hold beyond SciFact.

## 1. Object & question

Same TSQ encoder (`src/routing/ternary-semantic.ts`), same embedder
(`model2vec` potion-base-8M), same exact-ranking harness, same shared code as
E1/E2. New dataset: **BEIR NFCorpus** (~3,633 corpus docs, 323 test queries,
graded qrels) — a harder medical-IR benchmark than SciFact.

Question: do E1's verdict (single-stage NULL: zero band beats sign but doesn't
retain 95% of float) and E2's verdict (two-stage WIN: TSQ recall filter + float
rerank recovers float-equivalent nDCG@10 at small N, dominating int8 on memory)
**replicate** on NFCorpus?

## 2. Inherited decision rules (verbatim, NOT re-tuned)

- **Single-stage (E1 rule):** G1 retention `T/N ≥ 0.95`; G2 must-beat-sign
  `T−S ≥ 0.01 ∧ paired-CI_lo > 0`; G3 materiality `TSQ bytes ≤ 0.25× float`.
  Verdict WIN/LOSE/NULL mapping identical to `e1_single_stage/prereg.md`.
- **Two-stage (E2 rule):** G1 recovery `∃N≤200: R_tsq(N)/F ≥ 0.95`; G2
  materiality `≤0.25×`; G3 Pareto-vs-int8 `bytes < int8 ∧ R_tsq ≥ R_int8−0.01`.
  Verdict WIN/LOSE/NULL mapping identical to `e2_rerank/prereg.md`.

## 3. The ONE preregistered change (dataset-specific sanity range)

E1/E2's `baseline_ballpark` sanity range [0.45, 0.80] was SciFact-calibrated.
NFCorpus is harder; static-embedding nDCG@10 is expected lower. To keep the
sanity gate's purpose ("is the pipeline working, or broken/near-random?") valid,
the working-pipeline bracket for NFCorpus is preregistered here as:

> **NFCorpus baseline_ballpark range: [0.15, 0.45]** (passed via
> `--baseline-lo 0.15 --baseline-hi 0.45`).

Floor 0.15 sits well above a degenerate/near-random pipeline; ceiling 0.45 above
the best plausible static-embedding NFCorpus nDCG@10. Frozen before the run. No
other threshold changes.

## 4. Replication outcome definitions (frozen)

- **REPLICATES** ⟺ E3 single-stage verdict == NULL (or LOSES) **and** E3
  two-stage verdict == WIN. (Direction-preserving: TSQ is not a single-stage
  float replacement, but is a winning compressed recall filter.)
- **PARTIAL** ⟺ exactly one of the two verdicts matches its E1/E2 direction.
- **FAILS TO REPLICATE** ⟺ neither matches (e.g. two-stage does not WIN on
  NFCorpus), which would bound E2's claim to SciFact.

All gated on both runs' sanity checks passing.

## 5. Claim boundary (frozen)

Adds NFCorpus + potion-base-8M + exact-ranking, quality+memory only, to the
evidence base. Still no latency claim (→ E4), no ANN claim, no other embedders,
no SDR "1/24" claim, no bearing on cognition-layer agent outcomes (CLAIMS.md B6).
