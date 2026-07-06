#!/usr/bin/env python3
"""E4: two-stage WIN under a real faiss-HNSW first stage + latency.

Usage:
  python scripts/run_ann.py                  # SciFact (reuses cached embeddings)
  python scripts/run_ann.py --fixture        # offline deterministic
"""

from __future__ import annotations

import argparse
import json
import os
import sys

THIS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS)
sys.path.insert(0, os.path.join(ROOT, "src"))

from tsq_retrieval import beir_io, embed, harness  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--exp-dir", default=os.path.join(ROOT, "experiments", "e4_ann"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--baseline-lo", type=float, default=0.45)
    ap.add_argument("--baseline-hi", type=float, default=0.80)
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(args.exp_dir, "results.json")

    if args.fixture:
        from tsq_retrieval.fixture import build_fixture

        cids, ctxt, qids, qtxt, qrels = build_fixture()
        c_emb = embed.embed_texts(ctxt, use_fixture=True)
        q_emb = embed.embed_texts(qtxt, use_fixture=True)
        source = "fixture"
    else:
        root = beir_io.download_beir(args.dataset, args.data_dir)
        cids, _ctxt = beir_io.load_corpus(root)
        all_qids, all_qtxt = beir_io.load_queries(root)
        qrels = beir_io.load_qrels(root, "test")
        keep = [i for i, q in enumerate(all_qids) if q in qrels and qrels[q]]
        qids = [all_qids[i] for i in keep]
        emb_dir = os.path.join(args.data_dir, "embeddings")
        c_emb = embed.embed_texts(_ctxt, cache_path=os.path.join(emb_dir, f"{args.dataset}_corpus.npz"))
        q_emb = embed.embed_texts([all_qtxt[i] for i in keep], cache_path=os.path.join(emb_dir, f"{args.dataset}_queries.npz"))
        source = f"beir/{args.dataset} via model2vec potion-base-8M"

    print(f"[ann] source={source} corpus={len(cids)} queries={len(qids)} dim={c_emb.shape[1]}")
    out = harness.run_ann_matrix(q_emb, c_emb, qids, cids, qrels, baseline_range=(args.baseline_lo, args.baseline_hi))
    out["source"] = source
    out["dataset"] = "fixture" if args.fixture else args.dataset
    prereg_hash = os.path.join(args.exp_dir, "prereg.sha256")
    out["prereg_sha256"] = open(prereg_hash).read().strip() if os.path.isfile(prereg_hash) else "UNREGISTERED"

    os.makedirs(args.exp_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)

    F = out["float_full_ndcg@10"]
    print(f"[ann] float-full nDCG@10 = {F:.4f}   verdict = {out['verdict']}")
    for s, r in out["stages"].items():
        row = "  ".join(
            f"N={n}:nDCG={r['by_n'][str(n)]['ndcg@10']:.4f}(rec_ann={r['by_n'][str(n)]['ann_first_stage_recall@n']:.3f}/exact={r['by_n'][str(n)]['exact_first_stage_recall@n']:.3f},{r['by_n'][str(n)]['mean_query_ms']:.3f}ms)"
            for n in out["ann_ns"]
        )
        print(f"  {s:6s} build={r['build_ms']:.0f}ms  {row}")
    g = out["gates"]
    print(f"  G1 win-survives: {g['G1_win_survives']['pass']} (recovery {json.dumps({k: round(v,4) for k,v in g['G1_win_survives']['recovery_by_n'].items()})})")
    print(f"  G2 recall-fidelity: {g['G2_recall_fidelity']['pass']} (ann/exact={g['G2_recall_fidelity']['ann_over_exact']})")
    print(f"  G3 latency: HNSW {g['G3_latency_descriptive']['hnsw_mean_query_ms']:.3f}ms vs brute {g['G3_latency_descriptive']['brute_force_mean_query_ms']:.3f}ms -> {g['G3_latency_descriptive']['speedup']:.1f}x")
    print(f"  sanity: {json.dumps({k: v.get('pass') for k, v in out['sanity'].items()})}")
    print(f"  compressed index bytes/vec: {json.dumps(out['compressed_index_bytes_per_vec'])}")
    print(f"[ann] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
