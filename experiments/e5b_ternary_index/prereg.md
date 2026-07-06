# Preregistration E5(b): A Storage-Realized, Queryable Ternary Index

Status: **FROZEN before any E5(b) run.** Frozen 2026-06-18. SHA256 in `prereg.sha256`.

## 1. Motivation (the gap E4 exposed)

E4 showed off-the-shelf compressed ANN indexes exist for int8 (4×) and 1-bit
(32×) but **not for ternary** — so TSQ's measured 20× storage advantage (E1) had
no queryable index to realize it. E5(b) builds one: a packed-trit IVF index that
(a) stores corpus vectors as packed ternary codes (~1.6 bit/dim) and (b) searches
over those codes, then tests whether the two-stage WIN holds on it.

## 2. Object under test

`PackedTernaryIVFIndex`: corpus stored as **base-3 packed trits, 5 trits/byte**
(`ceil(dim/5)` bytes/vector). Coarse quantizer = k-means (`K=round(sqrt(N))`
cells) on the ternary vectors; search probes the `nprobe` nearest cells and
computes exact ternary cosine (integer dot products on unpacked trits) within
them. Query vectors are TSQ-encoded trits (same encoder). Dataset: SciFact
(cached potion-base-8M, 5183 docs / 300 queries).

Resident storage = packed codes + float centroids (`K×dim`, negligible). Trits
are unpacked transiently per probed cell at query time (resident memory stays
packed — honest storage claim).

## 3. Hypotheses

- **H0:** Packing/IVF either fails to realize materially smaller storage, or its
  search is not faithful to exact TSQ ranking, or the two-stage WIN does not hold.
- **H1:** The index stores ≤0.25× float memory, its exact mode reproduces E1's
  TSQ ranking bit-for-bit, and IVF first-stage→float-rerank recovers
  float-equivalent nDCG@10.

## 4. Frozen decision rule

- **G1 storage-realized:** MEASURED resident bytes/vector (packed codes) `≤ 0.25
  ×` float32 bytes/vector. (Expect ~20×.)
- **G2 search-correct (lossless parity):** with `nprobe = K` (all cells), the
  index's integer dot-product scores equal the direct-trit scores exactly, and
  the top-100 candidate **set** per query equals `rank_all` over TSQ trits
  (packing is lossless → identical retrieval).
- **G3 WIN-holds:** `∃ nprobe ≤ K, N ≤ 100 : recovery = nDCG@10(ternary-IVF
  top-N → float rerank) / float_full ≥ 0.95`.

**Verdict (frozen):**
- **TERNARY_INDEX_REALIZED** ⟺ G1 ∧ G2 ∧ G3.
- **FAILS** ⟺ G2 fails (search not faithful) OR no (nprobe,N) reaches recovery 0.90.
- **NULL** otherwise.

Descriptive (non-gating): IVF first-stage recall vs nprobe; mean query latency
vs nprobe; storage breakdown (codes vs centroids).

## 5. Sanity checks (all must pass before verdict)

1. **Pack round-trip lossless:** unpack(pack(trits)) == trits for all corpus vecs.
2. **Packed size exact:** bytes/vector == `ceil(dim/5)`.
3. **IVF ≤ exact recall:** IVF first-stage Recall@N ≤ exact (nprobe=K) Recall@N.
4. **float-full ballpark:** float-full nDCG@10 ∈ [0.45, 0.80] (SciFact).

## 6. Claim boundary (frozen)

A statement that TSQ's ternary representation can be stored in a queryable index
at its ~20× packed size, that exact search over it is faithful to E1's TSQ
ranking, and that the two-stage WIN holds on it — on SciFact / potion-base-8M.
Latency is descriptive (small-corpus; absolute ms environment-dependent; the
large-corpus latency benefit remains E5(a)). No generalization beyond this
dataset/embedder. No bearing on cognition-layer agent outcomes (CLAIMS.md B6).
