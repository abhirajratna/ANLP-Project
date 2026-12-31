"""Conformal budgets in the sweep grid, and what a row may claim from them."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import add_crc_budgets as A
import c3b_budget_transfer as T
from run_t12 import check_grid_inputs, load_configs

GRID = np.array([0.1, 0.2, 0.4])
MATCHED = {"policy": "c3b", "beta": 0.33}


def _levels():
    """The transfer script's own records: kept, recalibrated, none left, none on train."""
    def one(alpha, loss, usable=True):
        L = np.tile(loss, (200, 1))
        c = {"alpha": alpha, "lambda": 0.4, "usable": usable, "risk": 0.0}
        return T.transfer(L, GRID, [c], np.ones((50, 200)))[0]
    return [one(0.1, [.01, .02, .04]), one(0.05, [.01, .02, .2]), one(0.025, [.2, .2, .2]),
            one(0.01, [.0, .0, .0], usable=False)]


def _grid(task="mbpp-train"):
    return {"task": task, "configs": [{"policy": "topk_conf", "k": 2}, dict(MATCHED)],
            "calibration": {"model": "m", "calibrator_sha256_by_kind": {A.KIND: "abc"}}}


def _transfer(task="mbpp"):
    return {"task": task, "inputs": {"fit": {"sha256": "abc"}}, "levels": _levels()}


def test_every_alpha_is_listed_and_only_standing_budgets_are_run():
    g = A.add_budgets(_grid(), _transfer(), {})
    assert [r["decision"] for r in g["crc_budgets"]["levels"]] == [
        "train budget kept", "recalibrated", "no budget, no guarantee", "no guarantee on train"]
    assert [c["beta"] for c in g["configs"][2:]] == [0.4, 0.2]
    assert [r["config_key"] for r in g["crc_budgets"]["levels"]] == ["c3b[beta=0.4]", "c3b[beta=0.2]", None, None]


def test_a_row_claims_only_what_its_budget_allows():
    g = A.add_budgets(_grid(), _transfer(), {})
    kept, recal, matched = "c3b[beta=0.4]", "c3b[beta=0.2]", "c3b[beta=0.33]"
    for half in ("all", "report"):
        assert A.claim(g, kept, "mbpp", half) == [{"alpha": 0.1, "guarantee": A.CONDITIONAL}]
        assert A.claim(g, matched, "mbpp", half) == []
        assert A.claim(g, kept, "humaneval", half) == []
    assert A.claim(g, recal, "mbpp", "all") == []
    assert A.claim(g, recal, "mbpp", "report") == [{"alpha": 0.05, "guarantee": A.SPLIT1}]
    assert A.claim(g, kept, "mbpp", "fit") == [] and A.claim(_grid(), kept, "mbpp", "all") == []


def test_two_alphas_may_share_a_budget():
    t = _transfer()
    t["levels"] = [t["levels"][0], {**t["levels"][0], "alpha": 0.2}]
    g = A.add_budgets(_grid(), t, {})
    assert len(g["configs"]) == 3
    assert [c["alpha"] for c in A.claim(g, "c3b[beta=0.4]", "mbpp", "all")] == [0.1, 0.2]


def test_other_inputs_are_refused():
    with pytest.raises(SystemExit, match="budgets for gsm8k"):
        A.add_budgets(_grid(), _transfer("gsm8k"), {})
    with pytest.raises(SystemExit, match="train split"):
        A.add_budgets(_grid("mbpp"), _transfer(), {})
    g = _grid()
    g["calibration"]["calibrator_sha256_by_kind"][A.KIND] = "other"
    with pytest.raises(SystemExit, match="calibrator"):
        A.add_budgets(g, _transfer(), {})
    with pytest.raises(SystemExit, match="already"):
        A.add_budgets(A.add_budgets(_grid(), _transfer(), {}), _transfer(), {})


def test_the_sweep_accepts_the_file_with_the_same_calibrator_only(tmp_path):
    g, t, out = tmp_path / "g.json", tmp_path / "t.json", tmp_path / "o.json"
    g.write_text(json.dumps(_grid()))
    t.write_text(json.dumps(_transfer()))
    args = ["--grid", str(g), "--transfer", str(t), "--out", str(out)]
    A.main(args)
    assert len(load_configs(out)) == 4
    meta = {"task": "mbpp", "half": "all", "model": "m", "osdt_schedule_sha256": None,
            "calibrator_sha256_by_kind": {A.KIND: "abc"}}
    check_grid_inputs(out, meta)
    with pytest.raises(SystemExit, match="calibrator_sha256_by_kind"):
        check_grid_inputs(out, {**meta, "calibrator_sha256_by_kind": {A.KIND: "x"}})
    with pytest.raises(SystemExit, match="append-only"):
        A.main(args)
