"""The authors' own settings in the sweep grid (deviation 38)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import add_published as A
import g3_main_test as G
from run_t12 import check_grid_inputs, load_configs

SETTINGS = json.loads(A.SETTINGS.read_text(encoding="utf-8"))
MODEL = "dream-7b-instruct"


def grid(task="mbpp-train"):
    return {"task": task, "configs": [{"policy": "topk_conf", "k": 2}, {"policy": "threshold", "tau": 0.9}],
            "speed_of_config": {"topk_conf[k=2]": 2, "threshold[tau=0.9]": 2}, "calibration": {"model": MODEL}}


def test_the_settings_are_the_authors_for_every_run_of_the_sweep():
    """Read from the two repositories at the commits that the file names."""
    klass = {("llada-8b-instruct", "gsm8k"): (.6, .015), ("llada-8b-instruct", "mbpp"): (.7, .01), ("llada-8b-instruct", "humaneval"): (.9, .01),
             (MODEL, "gsm8k"): (.9, .001), (MODEL, "mbpp"): (.9, .001), (MODEL, "humaneval"): (.8, .001)}
    assert {(m, t) for m, x in SETTINGS["settings"].items() for t in x} == set(klass) == {(m, t) for m in G.MODELS for t in G.SIZE}
    for (m, t), (tau, eps) in klass.items():
        assert SETTINGS["settings"][m][t] == [{"policy": "klass", "tau": tau, "eps_kl": eps, "history": 2, "fallback": 1},
                                              {"policy": "threshold", "tau": .9}]


def test_mbpp_and_humaneval_get_their_own_from_one_grid(tmp_path):
    src = tmp_path / "g.json"
    src.write_text(json.dumps(grid()))
    for task, tau in (("mbpp", .9), ("humaneval", .8)):
        out = tmp_path / f"{task}.json"
        args = ["--grid", str(src), "--task", task, "--out", str(out)]
        A.main(args)
        g = json.loads(out.read_text())
        want = [f"klass[eps_kl=0.001,fallback=1,history=2,tau={tau}]", "threshold[tau=0.9]"]
        assert g["published"]["configs"] == want and g["published"]["task"] == task
        assert len(load_configs(out)) == 3                       # the threshold's was there already and keeps its slot
        assert g["speed_of_config"] == grid()["speed_of_config"] and g["task"] == "mbpp-train"
        meta = {"half": "all", "model": MODEL}
        check_grid_inputs(out, {**meta, "task": task})
        with pytest.raises(SystemExit, match="published settings for"):
            check_grid_inputs(out, {**meta, "task": "mbpp" if task == "humaneval" else "humaneval"})
        with pytest.raises(SystemExit, match="append-only"):
            A.main(args)


def test_what_is_refused():
    add = lambda g, task="mbpp": A.add_published(g, SETTINGS, task, {})
    with pytest.raises(SystemExit, match="already"):
        add(add(grid()))
    with pytest.raises(SystemExit, match="not fitting data for gsm8k"):
        add(grid(), "gsm8k")
    with pytest.raises(SystemExit, match="test problems"):
        add(grid("mbpp"))
    with pytest.raises(SystemExit, match="no published settings for m on"):
        add({**grid(), "calibration": {"model": "m"}})
