"""Every committed grid of the G3 sweep is what the three scripts make of the committed speeds, for the chosen version of C3b.

A grid is prereg/g3_grid_<model>_<test task>.json.  The speeds are artifacts/t12/g3knobs-<model>-<train task>, and later runs
with more settings (deviation 37) the folders with a suffix.  The cells are added one after the other (deviation 39).
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import add_crc_budgets
import add_published
import pick_knobs
from c3.provenance import sha256_file

CELLS = [(m, t) for m in ("llada-8b-instruct", "dream-7b-instruct") for t in ("gsm8k", "mbpp", "humaneval")]


def speeds(model, fit, grid):
    """The first run, then the later ones in the order in which the grid names them."""
    first = ROOT / "artifacts" / "t12" / f"g3knobs-{model}-{fit}"
    later = {}
    for d in first.parent.glob(first.name + "-*"):
        later[json.loads(next(d.glob("*.meta.json")).read_text(encoding="utf-8"))["configs_sha256"]] = d
    return first, [later.pop(x["configs_sha256"]) for x in grid["calibration"].get("extended_by", [])], later


@pytest.mark.parametrize("model,task", CELLS)
def test_grid_is_rebuilt_from_the_committed_speeds(tmp_path, monkeypatch, model, task):
    path = ROOT / "prereg" / f"g3_grid_{model}_{task}.json"
    if not path.exists():
        pytest.skip("this cell has no grid yet")
    grid = json.loads(path.read_text(encoding="utf-8"))
    monkeypatch.chdir(ROOT)
    source = "mbpp" if task == "humaneval" else task                 # HumanEval has no train split and takes MBPP's settings
    first, later, unused = speeds(model, f"{source}-train", grid)
    assert not unused, f"speeds that the grid does not use: {sorted(d.name for d in unused.values())}"
    assert pick_knobs.main([str(first), "--version", "c3b", "--adj", "0", "--out-dir", str(tmp_path),
                            *(["--extend", *map(str, later)] if later else [])]) in (0, None)
    made, = tmp_path.glob("*.json")
    fit, out = tmp_path / f"g3_grid_{model}_{source}-train.json", tmp_path / path.name
    add_crc_budgets.main(["--grid", str(made), "--out", str(fit),
                          "--transfer", f"artifacts/c3/g3_budget_transfer_{model}_{source}.json"])
    add_published.main(["--grid", str(fit), "--task", task, "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8")) == grid


@pytest.mark.parametrize("model,task", CELLS)
def test_grid_names_the_frozen_inputs_and_the_chosen_version(model, task):
    path = ROOT / "prereg" / f"g3_grid_{model}_{task}.json"
    if not path.exists():
        pytest.skip("this cell has no grid yet")
    grid = json.loads(path.read_text(encoding="utf-8"))
    fit, cal = ("gsm8k" if task == "gsm8k" else "mbpp") + "-train", grid["calibration"]
    assert cal["model"] == model and grid["task"] == fit and grid["published"]["task"] == task
    at = ROOT / "artifacts" / "c3"
    assert cal["calibrator_sha256_by_kind"] == {
        "context_logistic": sha256_file(at / f"g3_{model}_fp16_c3a-{fit}.json"),
        "position_logistic": sha256_file(at / f"g3_{model}_fp16_c3b-{fit}.json"),
        "position_logistic_strict": sha256_file(at / f"g3_{model}_fp16_c3bstrict-{fit}.json")}
    assert cal["osdt_schedule_sha256"] == sha256_file(at / f"g3_osdt_{model}_{fit}.json")
    choice = json.loads((ROOT / "artifacts" / "t12" / "g3-dev-choice" / "choice.json").read_text(encoding="utf-8"))["chosen"]
    ours = [c for c in grid["configs"] if c["policy"].startswith("c3b")]
    assert {(c["policy"], c.get("adj", 0.0)) for c in ours} == {(choice["policy"], choice["adj"])} and len(ours) >= 4
    # The main test needs both decoders on either side of 4 and 8 tokens per step (deviation 33).
    for policy in ("c3b", "threshold"):
        assert sorted(p["target_tokens_per_step"] for p in grid["picks"] if p["policy"] == policy) == [2, 4, 8, 10]
        assert not any(p.get("unmatched_at_target") for p in grid["picks"] if p["policy"] == policy and p["target_tokens_per_step"] > 2)
