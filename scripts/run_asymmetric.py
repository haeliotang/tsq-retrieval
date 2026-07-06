#!/usr/bin/env python3
"""E8: asymmetric quantization — can a float query rescue single-stage TSQ?

Usage:
  python scripts/run_asymmetric.py                 # SciFact (potion-base-8M)
  python scripts/run_asymmetric.py --fixture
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
    ap.add_argument("--exp-dir", default=os.path.join(ROOT, "experiments", "e8_asymmetric"))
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

    print(f"[asym] source={source} corpus={len(cids)} queries={len(qids)} dim={c_emb.shape[1]}")
    out = harness.run_asymmetric_matrix(q_emb, c_emb, qids, cids, qrels, baseline_range=(args.baseline_lo, args.baseline_hi))
    out["source"] = source
    prereg_hash = os.path.join(args.exp_dir, "prereg.sha256")
    out["prereg_sha256"] = open(prereg_hash).read().strip() if os.path.isfile(prereg_hash) else "UNREGISTERED"

    os.makedirs(args.exp_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)

    print(f"[asym] verdict = {out['verdict']}  float-full = {out['float_full_ndcg@10']:.4f}")
    print("  scheme       nDCG@10  retention  R@100   bytes  2stage_rec")
    for name, m in out["methods"].items():
        print(f"   {name:10s}  {m['ndcg@10']:.4f}   {m['retention']:.3f}     {m['recall@100']:.3f}  {m['bytes_per_vector']:>5d}   {m['two_stage_recovery@50']:.4f}")
    g = out["gates"]
    print(f"  G1 asym>sym: {g['G1_asym_helps']['pass']} (diff +{g['G1_asym_helps']['diff_point']:.4f}, CI {[round(x,4) for x in g['G1_asym_helps']['diff_ci95']]})")
    print(f"  G2 escapes NULL (retention>=0.95): {g['G2_escapes_null']['pass']} ({g['G2_escapes_null']['retention']:.3f})")
    print(f"  sanity: {json.dumps({k: v.get('pass') for k, v in out['sanity'].items()})}")
    print(f"[asym] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
