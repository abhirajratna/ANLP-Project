"""Deviation 34: C3b trained on "this commit keeps the path right"."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import c3b_safe_label as S
import fit_c3b_calibrator as fit
from c3.decode.policies import budget_prefix
from c3.frame import hash_halves


def test_a_position_is_committed_at_the_last_step_that_masks_it():
    # positions 5 and 6 of document 1 go at step 0, 7 at step 2; document 2 has its own steps
    df = pd.DataFrame([(1, 0, 5), (1, 0, 6), (1, 0, 7), (1, 1, 7), (1, 2, 7), (2, 0, 5), (2, 1, 5)],
                      columns=["doc_id", "step", "position"]).sample(frac=1, random_state=0)
    got = dict(zip(zip(df.doc_id, df.step, df.position), fit.steps_until_commit(df)))
    assert got == {(1, 0, 5): 0, (1, 0, 6): 0, (1, 0, 7): 2, (1, 1, 7): 1, (1, 2, 7): 0, (2, 0, 5): 1, (2, 1, 5): 0}
    with pytest.raises(SystemExit, match="skip decoder steps"):
        fit.steps_until_commit(df[~((df.doc_id == 1) & (df.step == 1))])


def test_the_safe_label_stops_at_the_first_wrong_step():
    #        state 0: right, right, WRONG (third step), right; state 1: the first step has one wrong token
    agree = np.array([1, 1, 0, 1, 1, 0, 1.])
    commit_in = np.array([0, 1, 2, 3, 0, 0, 1])
    unit = np.array([0, 0, 0, 0, 1, 1, 1])
    assert S.safe_label(agree, commit_in, unit).tolist() == [1, 1, 0, 0, 0, 0, 0]
    assert S.safe_label(np.ones(7), commit_in, unit).tolist() == [1] * 7


@pytest.mark.parametrize("rule", ["c3b", "safe_each", "topk"])
def test_replay_is_the_rule_of_the_decoder(rule):
    rng = np.random.default_rng(1)
    unit = np.repeat(np.arange(30), rng.integers(1, 9, 30))
    p, wrong = rng.random(unit.size).round(2), (rng.random(unit.size) < .3).astype(float)
    mask, (score, w) = S.padded(unit, p, wrong)
    n, bad = S.replay(score, w, mask, rule)
    assert (np.diff(n, axis=1) >= 0).all() and (n[:, -1] == np.bincount(unit)).all() and (n >= 1).all()
    size = mask.sum(1)
    cost = {"c3b": lambda q: np.cumsum(1 - np.sort(q)[::-1]), "safe_each": lambda q: -np.sort(q)[::-1]}
    if rule != "topk":
        every = np.concatenate([cost[rule](p[unit == u]) for u in range(30)])
        knobs = np.unique(np.quantile(every, np.linspace(0, 1, S.N_KNOBS)))
    for u in range(30):
        q, y = p[unit == u], wrong[unit == u]
        for j in range(0, n.shape[1], 7):
            if rule == "topk":
                order, want = np.argsort(-q, kind="stable"), min(j + 1, size[u])
            elif rule == "c3b":
                order, want, _ = budget_prefix(q, knobs[j])
            else:
                order, want = np.argsort(-q, kind="stable"), max(1, int((-q <= knobs[j]).sum()))
            assert n[u, j] == want and bad[u, j] == (y[order[:want]].sum() > 0)


def test_speed_is_matched_in_every_resample():
    doc = np.repeat(np.arange(5), 4)
    n = np.tile([1, 3, 5], (20, 1))
    bad = np.stack([np.zeros(20), np.arange(20) % 2, np.ones(20)], axis=1)
    counts = np.random.default_rng(0).multinomial(5, np.full(5, .2), 50)
    got = S.at_speed(n, bad, doc, counts, 4.0)
    assert got.shape == (51,) and np.allclose(got, .75)
    with pytest.raises(SystemExit, match="outside"):
        S.at_speed(n, bad, doc, counts, 6.0)


UP, ZERO = [.01, [.001, .02]], [.01, [-.001, .02]]


@pytest.mark.parametrize("known,each,budget,want", [
    ([.01, .02], UP, ZERO, "safe_each"), ([.01, .02], ZERO, [.02, [.01, .03]], "safe_budget"),
    ([.01, .02], ZERO, ZERO, "none: no safe"), ([-.01, .02], UP, UP, "none: the measure"),
    # the candidate with the larger gain decides; the other one is not a second chance
    ([.01, .02], UP, [.02, [-.01, .05]], "none: no safe")])
def test_the_decision_rule(known, each, budget, want):
    assert S.decide(known, {"safe_each": each, "safe_budget": budget}).startswith(want)


def _toy(tmp_path, n_docs=24):
    pytest.importorskip("torch")
    from c3.traces.collect import CollectConfig, Document, collect
    from c3.traces.models import ToyDiffusionLM

    rng = np.random.default_rng(0)
    path = tmp_path / "t.parquet"
    collect(ToyDiffusionLM(noise_dispersion=0.6),
            [Document(d, rng.integers(0, 50, 48), dataset="gsm8k-train") for d in range(n_docs)],
            CollectConfig(decoder_k=(4, 8), include_uniform=False, include_uniform_matched=False, block_length=16), path)
    man = tmp_path / "split.json"
    man.write_text(json.dumps({str(d): 0 for d in range(n_docs)}))
    man.with_suffix(".meta.json").write_text(json.dumps({"task": "gsm8k-train"}))
    path.with_suffix(".meta.json").write_text(json.dumps({"dataset": "gsm8k-train", "config": {"block_length": 16}}))
    return path, man


def test_the_script_runs_and_never_reads_the_calibration_half(tmp_path, monkeypatch):
    path, man = _toy(tmp_path)
    feats = {"position_features": ["margin"], "structural_features": [], "field_features": ["log_n_eligible"]}
    monkeypatch.setattr(S, "chosen_features", lambda *_: feats)
    args = ["--traces", str(path), "--manifest", str(man), "--features", str(man), "--n-boot", "50", "--folds", "2",
            "--arms", "decoder:topk_conf:k4", "decoder:topk_conf:k8"]
    S.main([*args, "--out", str(tmp_path / "a.json")])
    a = json.loads((tmp_path / "a.json").read_text())
    half = hash_halves(np.arange(24), 2)
    assert a["n_docs"] == int((half == 0).sum()) and a["label_share"]["safe"] <= a["label_share"]["plain"]
    assert set(a["bad_steps"]) == set(S.RULES)
    df = pd.read_parquet(path)
    other = df["doc_id"].isin(np.flatnonzero(half == 1))
    df.loc[other, "agree"] = 1 - df.loc[other, "agree"]
    df.to_parquet(path, index=False)
    S.main([*args, "--out", str(tmp_path / "b.json")])
    b = json.loads((tmp_path / "b.json").read_text())
    assert a["bad_steps"] == b["bad_steps"] and a["fewer_bad_steps_than_c3b"] == b["fewer_bad_steps_than_c3b"]
    path.with_suffix(".meta.json").write_text(json.dumps({"dataset": "gsm8k", "config": {"block_length": 16}}))
    with pytest.raises(SystemExit, match="train split"):
        S.main([*args, "--out", str(tmp_path / "c.json")])
