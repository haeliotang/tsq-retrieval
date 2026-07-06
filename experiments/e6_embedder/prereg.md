# Preregistration E6: Embedder Generality (retrieval-tuned, 512-dim)

Status: **FROZEN before any E6 run.** Frozen 2026-06-18. SHA256 in `prereg.sha256`.
A **replication** of E1 (single-stage) + E2 (two-stage rerank) on a second,
different embedder — attacking the "single static embedder" caveat carried in
every prior claim boundary.

## 1. Object & question

Same TSQ encoder, same exact-ranking harness, same decision rules as E1/E2. New
embedder: **model2vec `minishlab/potion-retrieval-32M`** — retrieval-TUNED (vs
E1–E5's general-purpose `potion-base-8M`) and **512-dim** (vs 256). Dataset:
SciFact. The dim change also tests TSQ's parameter-free quantizer on a different
dimensionality.

Question: do E1's verdict (single-stage NULL: zero band beats sign but sub-95%
float retention) and E2's verdict (two-stage WIN) replicate on a different,
retrieval-tuned, higher-dim embedder?

## 2. Inherited decision rules (verbatim, NOT re-tuned)

- **Single-stage (E1):** G1 `T/N ≥ 0.95`; G2 `T−S ≥ 0.01 ∧ paired-CI_lo>0`;
  G3 `TSQ bytes ≤ 0.25× float`. Verdict mapping identical to E1.
- **Two-stage (E2):** G1 `∃N≤200: R_tsq(N)/F ≥ 0.95`; G2 materiality;
  G3 Pareto-vs-int8. Verdict mapping identical to E2 (+ Amendment A sanity).

## 3. The ONE preregistered change (embedder-specific sanity range)

`baseline_ballpark` range for potion-retrieval-32M on SciFact is preregistered as
**[0.50, 0.90]** (a retrieval-tuned model should match-or-exceed potion-base-8M's
0.51; ceiling below 1.0). Passed via `--baseline-lo 0.50 --baseline-hi 0.90`.
No other threshold changes.

## 4. Replication outcome definitions (frozen)

- **REPLICATES** ⟺ E6 single-stage == NULL (or LOSES direction) **and** E6
  two-stage == WIN.
- **PARTIAL** ⟺ exactly one matches.
- **FAILS TO REPLICATE** ⟺ neither (would bound the TSQ claims to potion-base-8M).

All gated on both runs' sanity checks passing.

## 5. Claim boundary (frozen)

Adds a second embedder (retrieval-tuned, 512-dim) on SciFact to the evidence base.
Quality + memory only (latency/index claims live in E4/E5). No generalization
beyond the now-two embedders / two datasets tested. No bearing on cognition-layer
agent outcomes (CLAIMS.md B6).
