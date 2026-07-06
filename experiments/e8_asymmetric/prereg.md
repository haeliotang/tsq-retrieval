# Preregistration E8: Asymmetric Quantization — Can a Float Query Rescue Single-Stage TSQ?

Status: **FROZEN before any E8 run.** Frozen 2026-06-18. SHA256 in `prereg.sha256`.
A **depth** study: does the standard asymmetric-distance trick (ADC) — keep the
query full-precision, quantize only the corpus — close E1's single-stage NULL?

## 1. Motivation

E1–E7 ranked by cosine between a **ternary query and ternary corpus**
(symmetric). But in retrieval only the **corpus** is stored at scale; the query
is computed fresh at search time, so there is no reason to quantize it. Asymmetric
distance computation (ADC, standard in PQ literature) uses `cosine(float_query,
ternary_corpus)` — full query information, **identical storage** (corpus still
ternary 20×; the query is ephemeral). E8 asks whether this free upgrade rescues
single-stage TSQ.

## 2. Object & setup

SciFact, potion-base-8M (256-dim, the E1 setup). Schemes compared, all on the
**same ternary corpus** (so identical 20× storage):

- `float` (ceiling), `int8` (control)
- `tsq_sym`   — cosine(ternary_q, ternary_c)   [= E1's TSQ]
- `tsq_asym`  — cosine(float_q,  ternary_c)     [the upgrade under test]
- `sign_sym`, `sign_asym` — same for 1-bit sign (adversarial reference)

Metrics: single-stage nDCG@10 (+95% CI), Recall@10/100, retention vs float;
two-stage recovery (each first stage → float rerank, N=50).

## 3. Frozen decision rule

Let `A = nDCG@10(tsq_asym)`, `S = nDCG@10(tsq_sym)`, `N = nDCG@10(float)`.

- **G1 asymmetric helps:** paired-bootstrap 95% CI of per-query `(A − S)` excludes
  0 (asymmetric significantly beats symmetric).
- **G2 escapes NULL:** retention `A / N ≥ 0.95` (asymmetric single-stage reaches
  near-float quality — no rerank needed).

**Verdict (frozen):**
- **ASYMMETRIC_RESCUES_SINGLE_STAGE** ⟺ G1 ∧ G2.
- **ASYMMETRIC_HELPS_INSUFFICIENT** ⟺ G1 ∧ ¬G2 (significantly better, still <0.95).
- **NO_ASYMMETRIC_BENEFIT** ⟺ ¬G1.

Descriptive: asym vs int8; whether asymmetric also lifts sign-1bit; two-stage
recovery (expected ≈1.0 regardless, per E7).

## 4. Sanity checks (all must pass)

1. **Symmetric reproduces E1:** `tsq_sym` nDCG@10 = 0.4456 ± tol (same encoder/data).
2. **Asymmetric ≥ symmetric (point estimate):** A ≥ S − tol (more query info cannot
   hurt in expectation; a large negative gap would signal a bug).
3. **float-full ballpark:** nDCG@10 ∈ [0.45, 0.80].
4. **Storage unchanged:** corpus representation identical to E1 (ternary, 20×); the
   only change is the query side at search time.

## 5. Claim boundary (frozen)

Whether asymmetric (float-query) scoring over a ternary corpus rescues single-stage
TSQ on SciFact/potion-base-8M, at unchanged 20× corpus storage. Single embedder,
single dataset, exact ranking. The asymmetric query is ephemeral (not a storage
claim). No bearing on cognition-layer agent outcomes (CLAIMS.md B6).
