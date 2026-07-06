# Report E8: Can a Float Query (Asymmetric Scoring) Rescue Single-Stage TSQ?

Run date: 2026-06-18. Prereg: `prereg.md` (SHA256 in `prereg.sha256`, frozen
before run). Machine-readable: `results.json`. SciFact, potion-base-8M (256-dim).

Sanity PASS: symmetric reproduces E1 (0.4456); asymmetric ≥ symmetric; float-full
0.506 ∈ [0.45, 0.80].

## Results (n=300) — all TSQ schemes share the SAME 20× ternary corpus

| scheme | nDCG@10 [95% CI] | retention | Recall@100 | corpus bytes/vec | two-stage rec |
|---|---|---|---|---|---|
| float (ceiling) | 0.5064 | 1.000 | 0.859 | 1024 | 1.000 |
| int8_asym | 0.5057 | 0.999 | 0.859 | 260 | 1.000 |
| **tsq_asym** | **0.4598** [.412,.508] | **0.908** | 0.844 | **52** | 1.002 |
| tsq_sym (=E1) | 0.4456 [.398,.494] | 0.880 | 0.835 | 52 | 1.000 |
| sign_asym | 0.4460 | 0.881 | 0.813 | 32 | 0.993 |
| sign_sym | 0.4070 | 0.804 | 0.768 | 32 | 0.988 |

## Verdict: **NO_ASYMMETRIC_BENEFIT** (frozen rule)

| Gate | Result | Pass |
|---|---|---|
| G1 asym > sym (CI excludes 0) | diff +0.0142, CI [−0.006, +0.034] | ❌ |
| G2 escapes NULL (retention ≥ 0.95) | 0.908 | ❌ |

Asymmetric scoring (float query × ternary corpus) lifts single-stage TSQ on the
point estimate (+0.014 nDCG, retention 0.88 → 0.91) **at zero extra storage** —
but the lift is **within bootstrap noise** (CI straddles 0), and even with it TSQ
stays well short of the 0.95 retention bar.

## What this establishes — the single-stage NULL is now doubly robust

Together with E7, two plausible "fixes" for single-stage TSQ have now been
preregistered and tested, and **both fail**:

- **E7 (tune the threshold):** no α escapes 0.95 retention.
- **E8 (full-precision query / ADC):** no significant lift; still 0.91 < 0.95.

So ternary's single-stage quality gap is **fundamental, not a tuning or
scoring-scheme artifact.** This forecloses the two most obvious objections to E1's
NULL and reinforces the central conclusion: **the two-stage architecture isn't a
workaround for a fixable deficiency — it's the correct way to deploy TSQ.**

## Secondary observations (descriptive)

- **Asymmetric helps sign-1bit more than TSQ** (sign +0.039 vs TSQ +0.014).
  Intuition: sign throws away more information symmetrically (no zero band), so
  restoring a full-precision query recovers more. After ADC, tsq_asym (0.460) and
  sign_asym (0.446) are close — **the zero band's single-stage advantage shrinks
  when the query is full precision.** (It still helps recall@100: 0.844 vs 0.813.)
- **int8 remains near-lossless single-stage** (0.999) at 260 B — still the better
  single-stage choice when 4× compression suffices.
- **Two-stage recovery ≈ 1.0 for every scheme** (consistent with E7): the float
  reranker washes out query-side quantization entirely.

## Claim boundary (frozen)

Asymmetric (float-query) scoring over a ternary corpus does not rescue
single-stage TSQ on SciFact/potion-base-8M. Single embedder, single dataset,
exact ranking; the asymmetric query is ephemeral (storage unchanged at 20×). No
bearing on cognition-layer agent outcomes (CLAIMS.md B6).

## Proposed CLAIMS.md entry

> **E8** — Asymmetric scoring (float query × ternary corpus, ADC; zero extra
> storage) does not rescue single-stage TSQ on SciFact/potion-base-8M: +0.014
> nDCG@10 over symmetric but within bootstrap noise (CI [−0.006, +0.034]), and
> retention 0.908 < 0.95. With E7 (threshold sweep), confirms the single-stage gap
> is intrinsic to ternary. Two-stage recovery ≈1.0 regardless. Evidence:
> `experiments/e8_asymmetric/{results.json,report.md}`.
