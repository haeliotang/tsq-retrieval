#!/usr/bin/env python3
"""E9: stacked compression — PCA dim-reduction + ternary.

Usage:
  python scripts/run_dim_stack.py                 # SciFact (potion-base-8M)
  python scripts/run_dim_stack.py --fixture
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
    ap.add_argument("--exp-dir", default=os.path.join(ROOT, "experiments", "e9_dim_stack"))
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

    print(f"[stack] source={source} corpus={len(cids)} queries={len(qids)} dim={c_emb.shape[1]}")
    out = harness.run_dim_stack_matrix(q_emb, c_emb, qids, cids, qrels, baseline_range=(args.baseline_lo, args.baseline_hi))
    out["source"] = source
    prereg_hash = os.path.join(args.exp_dir, "prereg.sha256")
    out["prereg_sha256"] = open(prereg_hash).read().strip() if os.path.isfile(prereg_hash) else "UNREGISTERED"

    os.makedirs(args.exp_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)

    b = out["baseline_raw_ternary"]
    print(f"[stack] verdict = {out['verdict']}  float-full = {out['float_full_ndcg@10']:.4f}")
    print(f"  baseline raw-ternary @{b['dim']}: 2stage_rec={b['two_stage_recovery@50']:.4f}  {b['compression_x']:.1f}x  ({b['bytes_per_vec']}B)")
    print("  PCA dim  expl.var  single  2stage_rec  fs_recall@50  resident_B  compression")
    for p in out["pca_points"]:
        print(f"    {p['dim']:>4d}    {p['explained_variance']:.3f}   {p['single_ndcg@10']:.4f}   {p['two_stage_recovery@50']:.4f}      {p['first_stage_recall@50']:.3f}       {p['resident_bytes_per_vec']:.1f}     {p['compression_x']:.1f}x")
    g = out["gates"]
    print(f"  G1 stacks usefully: {g['G1_stacks_usefully']['pass']} (best dim={g['G1_stacks_usefully']['best_stack_dim']}, {g['G1_stacks_usefully']['best_stack_compression_x']}x)")
    print(f"  max compression at recovery>=0.95: {out['max_compression_at_recovery_0.95']}")
    print(f"  sanity: {json.dumps({k: v.get('pass') for k, v in out['sanity'].items()})}")
    print(f"[stack] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
