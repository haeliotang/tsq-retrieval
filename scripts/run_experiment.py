#!/usr/bin/env python3
"""Headline experiment entrypoint: SciFact (or fixture) -> verdict -> results.json.

Usage:
  python scripts/run_experiment.py                 # real SciFact via model2vec
  python scripts/run_experiment.py --fixture       # offline deterministic fixture
  python scripts/run_experiment.py --dataset nfcorpus

Sanity gates that guard interpretation (baseline ballpark, sparsity) are
evaluated and written into results.json; the verdict is only meaningful when
they pass. Parity is verified separately by pytest (test_parity_ts_python.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

THIS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS)
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

from tsq_retrieval import beir_io, embed, harness  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--fixture", action="store_true", help="offline synthetic data")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument(
        "--exp-dir",
        default=os.path.join(ROOT, "experiments", "e1_single_stage"),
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

        corpus_ids, corpus_txt, query_ids, query_txt, qrels = build_fixture()
        c_emb = embed.embed_texts(corpus_txt, use_fixture=True)
        q_emb = embed.embed_texts(query_txt, use_fixture=True)
        source = "fixture"
    else:
        root = beir_io.download_beir(args.dataset, args.data_dir)
        corpus_ids, corpus_txt = beir_io.load_corpus(root)
        query_ids, query_txt = beir_io.load_queries(root)
        qrels = beir_io.load_qrels(root, "test")
        # keep only queries that have qrels (BEIR queries.jsonl includes train/dev)
        keep = [i for i, q in enumerate(query_ids) if q in qrels and qrels[q]]
        query_ids = [query_ids[i] for i in keep]
        query_txt = [query_txt[i] for i in keep]

        emb_dir = os.path.join(args.data_dir, "embeddings")
        c_emb = embed.embed_texts(
            corpus_txt, cache_path=os.path.join(emb_dir, f"{args.dataset}_corpus_{mtag}.npz"), model_name=args.model
        )
        q_emb = embed.embed_texts(
            query_txt, cache_path=os.path.join(emb_dir, f"{args.dataset}_queries_{mtag}.npz"), model_name=args.model
        )
        source = f"beir/{args.dataset} via model2vec {mtag}"

    print(f"[run] source={source} corpus={len(corpus_ids)} queries={len(query_ids)} dim={c_emb.shape[1]}")

    out = harness.run_matrix(
        q_emb, c_emb, query_ids, corpus_ids, qrels, baseline_range=(args.baseline_lo, args.baseline_hi)
    )
    out["source"] = source
    out["dataset"] = "fixture" if args.fixture else args.dataset
    prereg_hash = os.path.join(args.exp_dir, "prereg.sha256")
    out["prereg_sha256"] = open(prereg_hash).read().strip() if os.path.isfile(prereg_hash) else "UNREGISTERED"

    os.makedirs(args.exp_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)

    print(f"[run] verdict = {out['verdict']}")
    for m, r in out["methods"].items():
        print(f"  {m:8s} nDCG@10={r['ndcg@10']:.4f}  R@100={r['recall@100']:.4f}  bytes/vec={r['bytes_per_vector']}")
    print(f"  gates: {json.dumps({k: v.get('pass') for k, v in out['gates'].items()})}")
    print(f"  sanity: {json.dumps({k: v.get('pass') for k, v in out['sanity'].items()})}")
    print(f"[run] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
