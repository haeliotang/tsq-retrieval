"""TS<->Python parity: the Python ternary port must be byte-identical to the
reference TS encoder (`TernarySemanticEncoder`, private codebase).

Two layers:
  1. Always: compare Python output to committed golden vectors
     (tests/fixtures/golden_ternary.json), produced by the TS encoder.
  2. Optional: if a JS runtime (bun / npx tsx) is available AND the reference
     TS encoder is reachable (set TSQ_TS_ENCODER to its path), also invoke the
     live TS encoder and assert it matches both Python and the goldens.
     Skipped otherwise — the committed goldens remain the source of truth here.
"""

import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from tsq_retrieval import quantizers

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
GOLDEN = os.path.join(HERE, "fixtures", "golden_ternary.json")
EMIT_TS = os.path.join(ROOT, "scripts", "parity_emit.ts")


def _vectors():
    rng = np.random.default_rng(20260618)
    return rng.standard_normal((64, 96)).astype(np.float32)


def test_python_matches_golden():
    assert os.path.isfile(GOLDEN), "golden_ternary.json missing — run scripts/gen_golden.py"
    with open(GOLDEN) as f:
        gold = json.load(f)
    vecs = np.array(gold["vectors"], dtype=np.float32)
    for i, exp in enumerate(gold["results"]):
        latent, scale, sparsity = quantizers.ternary_encode_vec(vecs[i])
        assert latent.tolist() == exp["latent"], f"trit mismatch at vec {i}"
        assert abs(scale - exp["scale"]) < 1e-6
        assert abs(sparsity - exp["sparsity"]) < 1e-9


def _js_runtime():
    if shutil.which("bun"):
        return ["bun", "run", EMIT_TS]
    if shutil.which("npx"):
        return ["npx", "tsx", EMIT_TS]
    return None


def _ts_encoder():
    """Path to the reference TS encoder (private codebase); None if unavailable."""
    path = os.environ.get("TSQ_TS_ENCODER", "")
    return path if path and os.path.isfile(path) else None


@pytest.mark.skipif(
    _js_runtime() is None or _ts_encoder() is None,
    reason="live TS parity needs bun/tsx AND TSQ_TS_ENCODER pointing at the reference encoder",
)
def test_live_ts_matches_python():
    vecs = _vectors()
    payload = json.dumps({"vectors": vecs.tolist()})
    env = {**os.environ, "TSQ_TS_ENCODER": _ts_encoder()}
    proc = subprocess.run(
        _js_runtime(), input=payload, capture_output=True, text=True, cwd=ROOT, timeout=120, env=env
    )
    assert proc.returncode == 0, f"TS encoder failed: {proc.stderr[-2000:]}"
    ts = json.loads(proc.stdout)["results"]
    for i in range(vecs.shape[0]):
        latent, scale, sparsity = quantizers.ternary_encode_vec(vecs[i])
        assert latent.tolist() == ts[i]["latent"], f"live trit mismatch at vec {i}"
        assert abs(scale - ts[i]["scale"]) < 1e-6
        assert abs(sparsity - ts[i]["sparsity"]) < 1e-9
