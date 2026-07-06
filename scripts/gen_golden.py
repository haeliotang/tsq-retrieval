#!/usr/bin/env python3
"""Generate tests/fixtures/golden_ternary.json from the REAL TS encoder.

Vectors must match tests/test_parity_ts_python.py::_vectors (seed 20260618).
Run once (and whenever the TS encoder changes): commits the source-of-truth goldens.
"""

import json
import os
import shutil
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EMIT_TS = os.path.join(ROOT, "scripts", "parity_emit.ts")
OUT = os.path.join(ROOT, "tests", "fixtures", "golden_ternary.json")


def main() -> int:
    if not os.environ.get("TSQ_TS_ENCODER"):
        print("TSQ_TS_ENCODER must point at the reference TS encoder (private codebase)")
        return 1
    rng = np.random.default_rng(20260618)
    vecs = rng.standard_normal((64, 96)).astype(np.float32)
    runtime = ["bun", "run", EMIT_TS] if shutil.which("bun") else ["npx", "tsx", EMIT_TS]
    proc = subprocess.run(
        runtime,
        input=json.dumps({"vectors": vecs.tolist()}),
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
    )
    if proc.returncode != 0:
        print(proc.stderr[-3000:])
        return 1
    results = json.loads(proc.stdout)["results"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump({"vectors": vecs.tolist(), "results": results}, f)
    print(f"wrote {OUT}  ({len(results)} golden vectors via {runtime[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
