#!/usr/bin/env python3
"""Two-stage rerank experiment: first-stage {float,tsq,int8,sign} -> float rerank.

Usage:
  python scripts/run_rerank.py                 # SciFact (reuses cached embeddings)
  python scripts/run_rerank.py --fixture       # offline deterministic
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
    ap.add_argument(
        "--exp-dir",
        default=os.path.join(ROOT, "experiments", "e2_rerank"),
        help="experiment folder: holds prereg.sha256 (frozen) and receives results.json",
    )
    ap.add_argument("--out", default=None)
    ap.add_argument("--baseline-lo", type=float, default=0.45, help="preregistered ballpark sanity floor")
    ap.add_argument("--baseline-hi", type=float, default=0.80, help="preregistered ballpark sanity ceiling")
    ap.add_argument("--model", default=embed.DEFAULT_MODEL, help="model2vec model name")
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
        cids, _ctxt = beir_io.load_corpus(root)
        all_qids, all_qtxt = beir_io.load_queries(root)
        qrels = beir_io.load_qrels(root, "test")
        keep = [i for i, q in enumerate(all_qids) if q in qrels and qrels[q]]
        qids = [all_qids[i] for i in keep]
        emb_dir = os.path.join(args.data_dir, "embeddings")
        c_emb = embed.embed_texts(_ctxt, cache_path=os.path.join(emb_dir, f"{args.dataset}_corpus_{mtag}.npz"), model_name=args.model)
        # queries cache was built over the same kept order in run_experiment
        q_emb = embed.embed_texts(
            [all_qtxt[i] for i in keep],
            cache_path=os.path.join(emb_dir, f"{args.dataset}_queries_{mtag}.npz"),
            model_name=args.model,
        )
        source = f"beir/{args.dataset} via model2vec {mtag}"

    print(f"[rerank] source={source} corpus={len(cids)} queries={len(qids)} dim={c_emb.shape[1]}")
    out = harness.run_rerank_matrix(
        q_emb, c_emb, qids, cids, qrels, baseline_range=(args.baseline_lo, args.baseline_hi)
    )
    out["source"] = source
    out["dataset"] = "fixture" if args.fixture else args.dataset
    prereg_hash = os.path.join(args.exp_dir, "prereg.sha256")
    out["prereg_sha256"] = open(prereg_hash).read().strip() if os.path.isfile(prereg_hash) else "UNREGISTERED"

    os.makedirs(args.exp_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)

    F = out["float_full_ndcg@10"]
    print(f"[rerank] float-full nDCG@10 = {F:.4f}   verdict = {out['verdict']}")
    for s, r in out["stages"].items():
        row = "  ".join(
            f"N={n}:{r['by_n'][str(n)]['ndcg@10']:.4f}(rec@n={r['by_n'][str(n)]['first_stage_recall@n']:.3f})"
            for n in out["rerank_ns"]
        )
        print(f"  {s:6s} bytes={r['bytes_per_vector']:5d}  {row}")
    print(f"  gates: {json.dumps({k: v.get('pass') for k, v in out['gates'].items()})}")
    print(f"  sanity: {json.dumps({k: v.get('pass') for k, v in out['sanity'].items()})}")
    print(f"  G1 recovery by N: {json.dumps({k: round(v,4) for k,v in out['gates']['G1_recovery']['recovery_by_n'].items()})}")
    print(f"[rerank] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
