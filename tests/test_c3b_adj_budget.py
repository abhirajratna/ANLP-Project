"""Conformal budgets for C3b with a neighbour cost (deviation 32, Guarantee)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import add_crc_budgets as A
import c3b_adj_budget as J
import c3b_budget_transfer as T
from c3.crc import budget_loss_matrix, crc_threshold
from c3.decode.policies import C3b, StepContext
from c3.provenance import sha256_file
from test_c3b_fit import _run, _trace

BETAS = np.geomspace(.01, 8, 25)


def _states(rng, n_docs=12):
    """Rows of a few states per document, positions with gaps, ties in p."""
    out = {k: [] for k in ("p", "y", "s", "d", "pos")}
    for d in range(n_docs):
        for s in range(3):
            n = int(rng.integers(1, 14))
            p = np.round(rng.beta(4, 1, n), 2)
            for k, v in (("p", p), ("y", (rng.random(n) < p).astype(float)), ("s", np.full(n, s)),
                         ("d", np.full(n, d)), ("pos", np.sort(rng.choice(32, n, replace=False)))):
                out[k].append(v)
    return [np.concatenate(out[k]) for k in ("p", "y", "s", "d", "pos")]


class _Cal:
    used, feature_ranges = (), {}

    def predict_arrays(self, ell, feats):
        return ell


@pytest.mark.parametrize("adj", [2.0, 8.0])
def test_the_loss_replays_what_the_decoder_commits(adj):
    rng = np.random.default_rng(3)
    p, y, s, d, pos = _states(rng)
    L, docs = budget_loss_matrix(p, y, s, d, BETAS, adj=adj, position=pos)
    want = np.zeros_like(L)
    for i, doc in enumerate(docs):
        for j, b in enumerate(BETAS):
            for st in range(3):
                m = (d == doc) & (s == st)
                order, n = C3b(beta=b, calibrator=_Cal(), adj=adj).select(
                    {"ell": p[m]}, StepContext(step=0, positions=pos[m]))[:2]
                want[i, j] += (1 - y[m][order[:n]]).sum() / m.sum() / 3
    assert np.allclose(L, want) and (np.diff(L, axis=1) >= -1e-12).all()
    crc_threshold(L, BETAS, .2)                          # accepts it: monotone in beta
    mix = rng.permutation(p.size)                        # the order of the trace's rows is no matter
    assert np.allclose(budget_loss_matrix(p[mix], y[mix], s[mix], d[mix], BETAS, adj=adj, position=pos[mix])[0], L)
    assert not np.allclose(budget_loss_matrix(p, y, s, d, BETAS)[0], L)


def test_a_neighbour_cost_needs_positions():
    with pytest.raises(ValueError, match="positions"):
        budget_loss_matrix([.5], [1], [0], [0], BETAS, adj=2.0)


def test_from_the_fit_to_the_sweep_grid(tmp_path):
    df, path, man = _trace(tmp_path)
    tm, mm = path.with_suffix(".meta.json"), man.with_suffix(".meta.json")

    def name(task):
        tm.write_text(json.dumps({"dataset": task, "model": "m",
                                  "config": {"block_length": 32, "decoder_k": [2, 4], "min_masked": 1}}))
        mm.write_text(json.dumps({"task": task}))

    name("gsm8k-train")
    fit = tmp_path / "fit.json"
    r = _run(path, man, fit, "--active-block-only", "--crc-alphas", "0.2", "0.4")
    assert r.returncode == 0, r.stderr
    args = ["--fit", str(fit), "--traces", str(path), "--manifest", str(man)]
    J.main([*args, "--adj", "2", "--out", str(tmp_path / "adj.json")])
    a, f = json.loads((tmp_path / "adj.json").read_text()), json.loads(fit.read_text())
    assert [x["alpha"] for x in a["crc"]["levels"]] == [.2, .4] and a["crc"]["grid"][:60] == f["crc"]["grid"]
    assert 12 <= a["crc"]["grid"][-1] < 12 * 1.13
    assert [x["n_units"] for x in a["crc"]["levels"]] == [x["n_units"] for x in f["crc"]["levels"]]
    assert a["crc"]["levels"][0]["risk_curve"][:60] != f["crc"]["levels"][0]["risk_curve"]
    assert a["crc"]["levels"][1]["lambda"] > 4.0         # beyond the plain grid
    with pytest.raises(SystemExit, match="own budgets"):
        J.main([*args, "--adj", "0", "--out", str(tmp_path / "x.json")])

    # A fit whose budgets are not those of this data is refused.
    f["crc"]["levels"][0]["lambda"] *= 1.2
    (tmp_path / "bad.json").write_text(json.dumps(f))
    with pytest.raises(SystemExit, match="the plain budget comes out as"):
        J.main(["--fit", str(tmp_path / "bad.json"), *args[2:], "--adj", "2", "--out", str(tmp_path / "x.json")])

    # The calibration half alone decides: other documents may hold anything.
    from c3.frame import hash_halves
    even = np.array(sorted(x for x in df["doc_id"].unique() if x % 2 == 0))
    calib = set(even[hash_halves(even, 2) == 1].tolist())
    other = df.copy()
    other.loc[~other["doc_id"].isin(calib), "agree"] = 0
    other.to_parquet(path, index=False)
    g = json.loads(fit.read_text())
    g["traces"]["sha256"] = sha256_file(path)
    (tmp_path / "fit2.json").write_text(json.dumps(g))
    J.main(["--fit", str(tmp_path / "fit2.json"), *args[2:], "--adj", "2", "--out", str(tmp_path / "adj2.json")])
    assert json.loads((tmp_path / "adj2.json").read_text())["crc"]["levels"] == a["crc"]["levels"]
    df.to_parquet(path, index=False)

    name("gsm8k")                                        # the same rows as the test task's split 0
    targs = [*args, "--n-boot", "100", "--budgets", str(tmp_path / "adj.json")]
    T.main([*targs, "--out", str(tmp_path / "t.json")])
    t = json.loads((tmp_path / "t.json").read_text())
    assert t["adj"] == 2.0 and [x["train"]["beta_hat"] for x in t["levels"]] == [x["lambda"] for x in a["crc"]["levels"]]
    with pytest.raises(SystemExit, match="another fit"):
        T.main(["--fit", str(tmp_path / "bad.json"), *targs[2:], "--out", str(tmp_path / "x.json")])

    grid = {"task": "gsm8k-train", "configs": [{"policy": "c3b", "beta": 1.0, "adj": 2.0}],
            "calibration": {"calibrator_sha256_by_kind": {A.KIND: sha256_file(fit)}}}
    got = A.add_budgets(grid, t, {})
    new = [c for c in got["configs"][1:]]
    assert new and all(c["adj"] == 2.0 for c in new)
    for key in (r["config_key"] for r in got["crc_budgets"]["levels"] if r["config_key"]):
        assert key in {A.config_key(c) for c in got["configs"]}
    with pytest.raises(SystemExit, match="another rule"):
        A.add_budgets({**grid, "configs": [{"policy": "c3b", "beta": 1.0, "adj": 0.0}]}, t, {})
    with pytest.raises(SystemExit, match="another rule"):
        A.add_budgets(grid, {**t, "adj": 0.0}, {})
