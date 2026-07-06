#!/usr/bin/env python3
"""E5(a): vectorized ternary IVF speedup at large corpus scale (Quora).

Usage:
  python scripts/run_scaling.py                    # Quora (downloads + embeds ~523k docs)
  python scripts/run_scaling.py --fixture          # offline tiny smoke
  python scripts/run_scaling.py --max-queries 200
"""

from __future__ import annotations

import argparse
import json
import os
import sys

THIS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS)
sys.path.insert(0, os.path.join(ROOT, "src"))

from tsq_retrieval import beir_io, embed, harness, scaling  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="quora")
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--exp-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-queries", type=int, default=200)
    ap.add_argument("--scales", default="50000,100000,250000")
    ap.add_argument("--contiguous", action="store_true", help="E5a-2: contiguous-cell-layout IVF")
    args = ap.parse_args()
    if args.exp_dir is None:
        args.exp_dir = os.path.join(ROOT, "experiments", "e5a2_contiguous_ivf" if args.contiguous else "e5a_scale_latency")
    if args.out is None:
        args.out = os.path.join(args.exp_dir, "results.json")
    kwargs = {}
    if args.contiguous:
        kwargs = dict(
            index_factory=scaling.ContiguousTernaryIVF,
            win_label="CONTIGUOUS_SPEEDUP",
            lose_label="STILL_NO_SPEEDUP",
            equivalence_ref=scaling.VectorizedTernaryIVF,
        )

    if args.fixture:
        from tsq_retrieval.fixture import build_fixture

        cids, ctxt, qids, qtxt, qrels = build_fixture()
        c_emb = embed.embed_texts(ctxt, use_fixture=True)
        q_emb = embed.embed_texts(qtxt, use_fixture=True)
        scales = [10, 20]
        source = "fixture"
    else:
        root = beir_io.download_beir(args.dataset, args.data_dir)
        cids, ctxt = beir_io.load_corpus(root)
        all_qids, all_qtxt = beir_io.load_queries(root)
        qrels = beir_io.load_qrels(root, "test")
        keep = [i for i, q in enumerate(all_qids) if q in qrels and qrels[q]][: args.max_queries]
        qids = [all_qids[i] for i in keep]
        qtxt = [all_qtxt[i] for i in keep]
        emb_dir = os.path.join(args.data_dir, "embeddings")
        c_emb = embed.embed_texts(ctxt, cache_path=os.path.join(emb_dir, f"{args.dataset}_corpus.npz"))
        q_emb = embed.embed_texts(qtxt, cache_path=os.path.join(emb_dir, f"{args.dataset}_q{args.max_queries}.npz"))
        scales = [int(s) for s in args.scales.split(",")]
        source = f"beir/{args.dataset} via model2vec potion-base-8M"

    mode = "contiguous-IVF (E5a-2)" if args.contiguous else "gather-IVF (E5a)"
    print(f"[scale] {mode}  source={source} corpus={len(cids)} queries={len(qids)} dim={c_emb.shape[1]}")
    out = harness.run_scaling_matrix(q_emb, c_emb, qids, cids, qrels, scales=scales, **kwargs)
    out["source"] = source
    out["dataset"] = "fixture" if args.fixture else args.dataset
    prereg_hash = os.path.join(args.exp_dir, "prereg.sha256")
    out["prereg_sha256"] = open(prereg_hash).read().strip() if os.path.isfile(prereg_hash) else "UNREGISTERED"

    os.makedirs(args.exp_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)

    print(f"[scale] verdict = {out['verdict']}  float-full nDCG@10 = {out['float_full_ndcg@10']}")
    print("  corpus-size scaling (operating nprobe = smallest with >=95% recall fidelity):")
    for S in out["scales"]:
        ps = out["per_scale"][str(S)]
        sp = ps["speedup_at_operating"]
        print(f"    N={S:>7d} K={ps['k_cells']:>4d}  brute={ps['brute_force_ms']:.3f}ms  op_nprobe={ps['operating_nprobe']}  ivf={ps['operating_ivf_ms']}ms  speedup={sp:.2f}x" if sp else f"    N={S:>7d} K={ps['k_cells']:>4d}  brute={ps['brute_force_ms']:.3f}ms  op_nprobe=None (recall target unmet)")
    g = out["gates"]
    print(f"  G1 speedup@scale: {g['G1_speedup_at_scale']['pass']} ({g['G1_speedup_at_scale']['speedup']}x)")
    print(f"  G2 recall-retained: {g['G2_recall_retained']['pass']} (op_nprobe={g['G2_recall_retained']['operating_nprobe']}/K={g['G2_recall_retained']['k_cells']})")
    print(f"  G3 win-holds: {g['G3_win_holds_at_scale']['pass']} (recovery={g['G3_win_holds_at_scale']['recovery']})")
    print(f"  sanity: {json.dumps({k: v.get('pass') for k, v in out['sanity'].items()})}")
    print(f"[scale] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
