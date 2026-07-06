#!/usr/bin/env python3
"""E5(b): storage-realized, queryable packed-ternary IVF index.

Usage:
  python scripts/run_ternary_index.py                 # SciFact (cached embeddings)
  python scripts/run_ternary_index.py --fixture       # offline deterministic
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
    ap.add_argument("--exp-dir", default=os.path.join(ROOT, "experiments", "e5b_ternary_index"))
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

    print(f"[tidx] source={source} corpus={len(cids)} queries={len(qids)} dim={c_emb.shape[1]}")
    out = harness.run_ternary_index_matrix(q_emb, c_emb, qids, cids, qrels, baseline_range=(args.baseline_lo, args.baseline_hi))
    out["source"] = source
    out["dataset"] = "fixture" if args.fixture else args.dataset
    prereg_hash = os.path.join(args.exp_dir, "prereg.sha256")
    out["prereg_sha256"] = open(prereg_hash).read().strip() if os.path.isfile(prereg_hash) else "UNREGISTERED"

    os.makedirs(args.exp_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)

    g = out["gates"]
    print(f"[tidx] float-full nDCG@10 = {out['float_full_ndcg@10']:.4f}  K_cells={out['k_cells']}  verdict = {out['verdict']}")
    print(f"  G1 storage: {g['G1_storage_realized']['resident_bytes_per_vector']:.1f} B/vec vs float {g['G1_storage_realized']['float_bytes_per_vector']} -> {g['G1_storage_realized']['compression_x']:.1f}x  pass={g['G1_storage_realized']['pass']}")
    print(f"  G2 search-correct (exact mode == TSQ ranking, top-{g['G2_search_correct']['parity_topn']}): {g['G2_search_correct']['pass']}")
    print(f"  G3 win-holds: best recovery {g['G3_win_holds']['best_recovery']:.4f} @ (nprobe,N)={g['G3_win_holds']['best_nprobe_n']}  pass={g['G3_win_holds']['pass']}")
    print("  recovery / recall by nprobe (N=100):")
    for npb in out["nprobes"]:
        cell = out["sweep"][str(npb)]["by_n"]["100"]
        print(f"    nprobe={npb:3d}: recovery={cell['recovery']:.4f} ivf_recall@100={cell['ivf_first_stage_recall@n']:.3f} {cell['mean_query_ms']:.3f}ms")
    print(f"  sanity: {json.dumps({k: v.get('pass') for k, v in out['sanity'].items()})}")
    print(f"[tidx] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
