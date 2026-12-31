"""Deviation 28's check of a train-calibrated budget on split == 0 of the test set."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import c3b_budget_transfer as T
from test_c3b_fit import _run, _trace

GRID = np.array([0.1, 0.2, 0.4])


def _level(beta=0.4, usable=True):
    return {"alpha": 0.05, "lambda": beta, "usable": usable, "risk": 0.04}


def _losses(at_top, n=200):
    """Every document loses 0.01, 0.02, ``at_top`` at the three budgets."""
    return np.tile([0.01, 0.02, at_top], (n, 1))


def _go(L, level):
    return T.transfer(L, GRID, [level], np.ones((50, len(L))))[0]


def test_a_budget_that_holds_is_kept_and_stays_conditional():
    r = _go(_losses(0.04), _level())
    assert r["decision"] == "train budget kept" and r["beta"] == 0.4
    assert "exchangeable" in r["guarantee"]


def test_a_budget_that_breaks_is_recalibrated_for_split_1_only():
    r = _go(_losses(0.2), _level())
    assert r["decision"] == "recalibrated" and r["beta"] == 0.2
    assert r["guarantee"] == "split == 1 only"
    assert r["train"]["risk_on_split0"] == pytest.approx(0.2)


def test_a_risk_above_alpha_with_alpha_in_its_interval_does_not_trigger():
    L = _losses(0.02)
    L[:10, 2] = 1.0                                         # mean 0.069, wide interval
    counts = np.random.default_rng(0).multinomial(200, np.full(200, 1 / 200), 2000).astype(float)
    r = T.transfer(L, GRID, [_level()], counts)[0]
    assert r["train"]["risk_on_split0"] > 0.05 > r["train"]["ci"][0]
    assert r["decision"] == "train budget kept"


def test_a_failed_budget_without_a_replacement_leaves_none():
    r = T.transfer(np.full((200, 3), 0.2), GRID, [_level()], np.ones((50, 200)))[0]
    assert r["decision"] == "no budget, no guarantee"
    assert r["beta"] is None and r["guarantee"] is None


def test_a_level_without_a_guarantee_on_train_gains_none():
    r = _go(_losses(0.2), _level(usable=False))
    assert r["beta"] is None and r["guarantee"] is None


def test_the_whole_check_reads_split_0_only_and_refuses_other_inputs(tmp_path, monkeypatch):
    df, path, man = _trace(tmp_path)
    tm, mm = path.with_suffix(".meta.json"), man.with_suffix(".meta.json")

    cfg = {"block_length": 32, "decoder_k": [2, 4], "min_masked": 1}

    def name(task):
        tm.write_text(json.dumps({"dataset": task, "model": "m", "config": cfg}))
        mm.write_text(json.dumps({"task": task}))

    name("gsm8k-train")
    fit = tmp_path / "fit.json"
    p = _run(path, man, fit, "--active-block-only")
    assert p.returncode == 0, p.stderr
    again = _run(path, man, fit, "--active-block-only")
    assert again.returncode and "append-only" in again.stderr
    args = ["--fit", str(fit), "--traces", str(path), "--manifest", str(man), "--n-boot", "200"]
    with pytest.raises(SystemExit, match="fit on a train split"):
        T.main([*args, "--out", str(tmp_path / "x.json")])

    name("gsm8k")
    T.main([*args, "--out", str(tmp_path / "a.json")])
    a = json.loads((tmp_path / "a.json").read_text())
    assert a["n_docs"] == a["n_split0"] == 30 and not any(a["missing_docs"].values())
    df.loc[df["doc_id"] % 2 == 1, "agree"] = 0              # the report half
    df.to_parquet(path, index=False)
    T.main([*args, "--out", str(tmp_path / "b.json")])
    assert json.loads((tmp_path / "b.json").read_text())["levels"] == a["levels"]
    with pytest.raises(SystemExit, match="append-only"):
        T.main([*args, "--out", str(tmp_path / "a.json")])

    for change in ({"model": "n"}, {"task_format": "fewshot"}, {"config": {**cfg, "decoder_k": [4]}},
                   {"config": {**cfg, "min_masked": 8}}, {"config": {**cfg, "decoder_states": 3}},
                   {"max_doc_tokens": 512}):
        tm.write_text(json.dumps({"dataset": "gsm8k", "model": "m", "config": cfg, **change}))
        with pytest.raises(SystemExit, match="differ in"):
            T.main([*args, "--out", str(tmp_path / "c.json")])

    name("gsm8k")
    df[df["doc_id"] != 4].to_parquet(path, index=False)     # a document gone from every arm
    with pytest.raises(SystemExit, match="lacks 1 of 30"):
        T.main([*args, "--out", str(tmp_path / "c.json")])
    tm.write_text(json.dumps({"dataset": "gsm8k", "model": "m", "config": cfg,
                              "excluded_too_long": [{"doc_id": 4, "tokens": 2000}]}))
    with pytest.raises(SystemExit, match="more than 1%"):   # recorded, but 1 of 30
        T.main([*args, "--out", str(tmp_path / "c.json")])
    monkeypatch.setattr(T, "MAX_EXCUSED", 0.05)
    T.main([*args, "--out", str(tmp_path / "c.json")])      # recorded by the collection: allowed
    assert json.loads((tmp_path / "c.json").read_text())["n_docs"] == 29
    name("gsm8k")
    df[(df["doc_id"] != 4) | (df["k"] != 2)].to_parquet(path, index=False)    # from one arm only
    with pytest.raises(SystemExit, match="topk_conf:k2 lacks"):
        T.main([*args, "--out", str(tmp_path / "d.json")])
    tm.write_text(json.dumps({"dataset": "gsm8k", "model": "m", "config": {}}))
    with pytest.raises(SystemExit, match="block-decoded"):
        T.main([*args, "--out", str(tmp_path / "e.json")])
