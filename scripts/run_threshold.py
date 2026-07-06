#!/usr/bin/env python3
"""E7: threshold Pareto sweep — is TSQ's (2/9)sigma empirically optimal?

Usage:
  python scripts/run_threshold.py                  # SciFact (potion-base-8M)
  python scripts/run_threshold.py --fixture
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
    ap.add_argument("--exp-dir", default=os.path.join(ROOT, "experiments", "e7_threshold"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=embed.DEFAULT_MODEL)
    ap.add_argument("--baseline-lo", type=float, default=0.45)
    ap.add_argument("--baseline-hi", type=float, default=0.80)
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(args.exp_dir, "results.json")
    mtag = args.model.split("/")[-1]

    if args.fixture:
        from tsq_retrieval.fixture import build_fixture

        cids, ctxt, qids, qtxt, qrels = build_fixture()
        c_emb = embed.embed_texts(ctxt, use_fixture=True)
        q_emb = embed.embed_texts(qtxt, use_fixture=True)
        source = "fixture"
    else:
        root = beir_io.download_beir(args.dataset, args.data_dir)
        cids, ctxt = beir_io.load_corpus(root)
        all_qids, all_qtxt = beir_io.load_queries(root)
        qrels = beir_io.load_qrels(root, "test")
        keep = [i for i, q in enumerate(all_qids) if q in qrels and qrels[q]]
        qids = [all_qids[i] for i in keep]
        emb_dir = os.path.join(args.data_dir, "embeddings")
        c_emb = embed.embed_texts(ctxt, cache_path=os.path.join(emb_dir, f"{args.dataset}_corpus_{mtag}.npz"), model_name=args.model)
        q_emb = embed.embed_texts([all_qtxt[i] for i in keep], cache_path=os.path.join(emb_dir, f"{args.dataset}_queries_{mtag}.npz"), model_name=args.model)
        source = f"beir/{args.dataset} via model2vec {mtag}"

    print(f"[theta] source={source} corpus={len(cids)} queries={len(qids)} dim={c_emb.shape[1]}")
    out = harness.run_threshold_sweep(q_emb, c_emb, qids, cids, qrels, baseline_range=(args.baseline_lo, args.baseline_hi))
    out["source"] = source
    prereg_hash = os.path.join(args.exp_dir, "prereg.sha256")
    out["prereg_sha256"] = open(prereg_hash).read().strip() if os.path.isfile(prereg_hash) else "UNREGISTERED"

    os.makedirs(args.exp_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)

    print(f"[theta] verdict = {out['verdict']}  float-full={out['float_full_ndcg@10']:.4f}  sign={out['sign_ndcg@10']:.4f}")
    print("  alpha    nDCG@10  retention  sparsity  sparse_B  2stage_rec  prod?")
    for p in out["points"]:
        mark = " <== (2/9)" if p["is_production"] else ""
        print(f"   {p['alpha']:.3f}   {p['ndcg@10']:.4f}   {p['retention']:.3f}     {p['sparsity']:.3f}    {p['sparse_bytes_per_vec']:>4d}     {p['two_stage_recovery@50']:.4f}{mark}")
    g = out["gates"]
    print(f"  G1 near-optimal: {g['G1_near_optimal']['pass']} (prod {g['G1_near_optimal']['prod_ndcg']:.4f} vs best {g['G1_near_optimal']['best_ndcg']:.4f} @alpha={g['G1_near_optimal']['best_alpha']})")
    print(f"  G2 not-dominated: {g['G2_not_dominated']['pass']} (dominators={g['G2_not_dominated']['dominator_alphas']})")
    print(f"  any alpha escapes single-stage NULL (retention>=0.95)? {out['single_stage_retention_escape_alpha']}")
    print(f"  sanity: {json.dumps({k: v.get('pass') for k, v in out['sanity'].items()})}")
    print(f"[theta] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
