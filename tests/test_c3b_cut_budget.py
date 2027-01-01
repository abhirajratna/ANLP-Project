"""Conformal cutoffs for C3b (deviation 35), from the two fits to the sweep's grid."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import add_crc_budgets as A
import c3b_budget_transfer as T
import c3b_cut_budget as C
import fit_c3b_strict as S
import run_t12
from c3.crc import budget_loss_matrix, crc_threshold, cutoff
from c3.decode.policies import C3bCut, StepContext
from c3.frame import hash_halves
from c3.provenance import sha256_file
from test_c3b_adj_budget import _Cal, _states
from test_fit_c3b_strict import made  # noqa: F401  (a fixture)


def test_the_loss_replays_what_the_decoder_commits():
    p, y, s, d, pos = _states(np.random.default_rng(3))             # p has two decimals, so ties and exact hits
    grid = np.array([.02, .1, .25, .5, .75, .95])
    L, docs = budget_loss_matrix(p, y, s, d, grid, cut=True)
    want = np.zeros_like(L)
    for i, doc in enumerate(docs):
        for j, lam in enumerate(grid):
            for st in range(3):
                m = (d == doc) & (s == st)
                order, n = C3bCut(tau=cutoff(lam), calibrator=_Cal()).select({"ell": p[m]}, StepContext(step=0, positions=pos[m]))
                want[i, j] += (1 - y[m][order[:n]]).sum() / m.sum() / 3
    assert np.allclose(L, want) and (np.diff(L, axis=1) >= -1e-12).all() and L[:, -1].sum() > L[:, 0].sum()
    crc_threshold(L, grid, .2)                                      # accepts it: monotone
    assert not np.allclose(L, budget_loss_matrix(p, y, s, d, grid)[0])
    with pytest.raises(ValueError, match="no neighbour cost"):
        budget_loss_matrix(p, y, s, d, grid, adj=2.0, position=pos, cut=True)


def test_the_grid_is_cautious_to_bold():
    assert (np.diff(C.GRID) > 0).all() and cutoff(C.GRID[0]) == pytest.approx(.999) and cutoff(C.GRID[-1]) == pytest.approx(.005)


@pytest.mark.parametrize("strict", [False, True])
def test_from_the_fits_to_the_sweep_grid(made, tmp_path, strict):  # noqa: F811
    tmp, args = made
    data = args[:4]                                                 # --traces, --manifest
    c3b, other = tmp / "c3b.json", tmp_path / "strict.json"
    S.main([*args, "--c3b", str(c3b), "--out", str(other)])
    more = ["--strict", str(other)] if strict else []
    C.main(["--c3b", str(c3b), *more, *data, "--out", str(tmp_path / "cut.json")])
    cut, fit = json.loads((tmp_path / "cut.json").read_text()), json.loads(c3b.read_text())
    version = "c3b_cut_strict" if strict else "c3b_cut"
    assert cut["policy"] == version and [x["alpha"] for x in cut["crc"]["levels"]] == [x["alpha"] for x in fit["crc"]["levels"]]
    half = hash_halves(np.arange(40), 2)
    assert cut["crc"]["levels"][0]["n_units"] == int((half == 1).sum())
    assert cut["crc"]["levels"][-1]["usable"] and cut["crc"]["levels"][-1]["tau"] == cutoff(cut["crc"]["levels"][-1]["lambda"])

    bad = json.loads(c3b.read_text())
    bad["crc"]["levels"][-1]["lambda"] *= 1.2
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="the plain budget comes out as"):
        C.main(["--c3b", str(tmp_path / "bad.json"), *data, "--out", str(tmp_path / "x.json")])
    if strict:                                                      # of another C3b file, here the same numbers
        (tmp_path / "copy.json").write_text(json.dumps(json.loads(c3b.read_text())))
        with pytest.raises(SystemExit, match="not the strict-label version"):
            C.main(["--c3b", str(tmp_path / "copy.json"), *more, *data, "--out", str(tmp_path / "x.json")])

    trace, man = Path(data[1]), Path(data[3])
    metas = [p.with_suffix(".meta.json") for p in (trace, man)]
    was = [m.read_text() for m in metas]
    used = other if strict else c3b
    try:                                                            # the same rows as the test task's split 0
        for m, x in zip(metas, was):
            m.write_text(x.replace("gsm8k-train", "gsm8k"))
        targs = ["--fit", str(used), *data, "--n-boot", "50"]
        T.main([*targs, "--budgets", str(tmp_path / "cut.json"), "--out", str(tmp_path / "t.json")])
        if strict:
            with pytest.raises(SystemExit, match="has no budgets"):
                T.main([*targs, "--out", str(tmp_path / "x.json")])
    finally:
        for m, x in zip(metas, was):
            m.write_text(x)
    t = json.loads((tmp_path / "t.json").read_text())
    assert t["policy"] == version and t["levels"][-1]["train"]["beta_hat"] == cut["crc"]["levels"][-1]["lambda"]

    rows, p = T.scored_rows(json.loads(used.read_text()), str(trace), list(range(40)))     # the check replays the cutoff, not the budget
    L = budget_loss_matrix(p, rows.pos.agree, rows.pos.state_id, rows.pos.doc_id, C.GRID, cut=True)[0].mean(0)
    assert any(x["train"]["usable"] for x in t["levels"])
    for x in t["levels"]:
        if x["train"]["usable"]:
            assert x["train"]["risk_on_split0"] == pytest.approx(L[np.argmin(abs(C.GRID - x["train"]["beta_hat"]))])

    kinds = {"position_logistic": sha256_file(c3b), run_t12.STRICT: sha256_file(other)}
    grid = {"task": "gsm8k-train", "configs": [{"policy": version, "tau": .5}], "calibration": {"calibrator_sha256_by_kind": kinds}}
    got = A.add_budgets(grid, t, {})
    kept = [x for x in t["levels"] if x["beta"] is not None]
    assert kept and [c["tau"] for c in got["configs"][1:]] == list(dict.fromkeys(cutoff(x["beta"]) for x in kept))
    assert all(c["policy"] == version for c in got["configs"])
    for c in got["configs"]:                                        # what the sweep will build
        run_t12.build_policy(c, run_t12.load_calibrators([str(c3b), str(other)]))
    with pytest.raises(SystemExit, match="the budgets are for"):
        A.add_budgets({**grid, "configs": [{"policy": "c3b", "beta": .5}]}, t, {})
    with pytest.raises(SystemExit, match="calibrator"):
        A.add_budgets({**grid, "calibration": {"calibrator_sha256_by_kind": dict(zip(kinds, reversed(kinds.values())))}}, t, {})
