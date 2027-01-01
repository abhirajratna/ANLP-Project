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
from c3.calibrators import PositionLogistic
from c3.decode.policies import budget_prefix
from c3.frame import hash_halves
from c3.provenance import sha256_file
from c3.rng import derive_seed
from c3.stats import doc_boot_counts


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


def _toy(tmp_path, n_docs=24, ks=(4, 8), block=16, lengths=None):
    pytest.importorskip("torch")
    from c3.traces.collect import CollectConfig, Document, collect
    from c3.traces.models import ToyDiffusionLM

    rng = np.random.default_rng(0)
    lengths = np.full(n_docs, 48) if lengths is None else lengths
    path = tmp_path / "t.parquet"
    collect(ToyDiffusionLM(noise_dispersion=0.6),
            [Document(d, rng.integers(0, 50, int(lengths[d])), dataset="gsm8k-train") for d in range(n_docs)],
            CollectConfig(decoder_k=ks, include_uniform=False, include_uniform_matched=False, block_length=block), path)
    man = tmp_path / "split.json"
    man.write_text(json.dumps({str(d): 0 for d in range(n_docs)}))
    man.with_suffix(".meta.json").write_text(json.dumps({"task": "gsm8k-train"}))
    path.with_suffix(".meta.json").write_text(json.dumps({"dataset": "gsm8k-train", "config": {"block_length": block}}))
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


POS, STRUCT = ["margin", "entropy", "delta_ell", "top1_changed", "no_prev"], ["log_dist_unmasked", "block_rel_pos"]
FIELD = ["block_median_ell", "block_mask_rate", "log_n_eligible"]
RULES = ("threshold", "topk", "c3b", "plain_each", "safe_each", "safe_budget")
SAFE = RULES[-2:]


def _tokens_and_wrong(rule, q, wrong, knobs):
    """One state, at each knob: (tokens the rule commits, whether one of them is wrong)."""
    o = np.argsort(-q, kind="stable")
    if rule == "topk":
        n = np.minimum(knobs, q.size)
    else:   # the budget is on the running sum of 1 - pi_hat, the others cut the score itself
        n = np.searchsorted(np.cumsum(1 - q[o]) if rule in ("c3b", "safe_budget") else -q[o], knobs, "right")
    n = np.maximum(n, 1)
    return n, np.cumsum(wrong[o])[n - 1] > 0


def test_main_equals_a_recomputation_from_the_trace_rows(tmp_path):
    """Toy traces of k = 2, 4, 8 and blocks of 32, documents of different lengths (so of different speeds), through
    ``main``.  Every number it writes is computed again from the parquet rows, not with the script's safe_label, replay
    or at_speed."""
    n, folds, n_boot = 30, 3, 60
    path, man = _toy(tmp_path, n, (2, 4, 8), 32, np.random.default_rng(3).integers(40, 90, n))
    feats = tmp_path / "feats.json"
    feats.write_text(json.dumps({"inputs": {"traces": {"sha256": sha256_file(path)}}, "arms": list(fit.ARMS),
                                 "conformal_seed": 2, "chosen": "F",
                                 "sets": {"F": {"position_features": POS + STRUCT, "field_features": FIELD}}}))
    S.main(["--traces", str(path), "--manifest", str(man), "--features", str(feats), "--n-boot", str(n_boot),
            "--folds", str(folds), "--out", str(tmp_path / "o.json")])
    got = json.loads((tmp_path / "o.json").read_text())

    # active-block rows of the model half, each with the step at which its position is committed
    half = np.flatnonzero(hash_halves(np.arange(n), 2) == 0)
    df = pd.read_parquet(path)
    df = df[df.doc_id.isin(half)]
    step = df[df.committed].set_index(["k", "doc_id", "position"]).step
    a = df[df.eligible].copy()
    a["done"] = step.reindex(pd.MultiIndex.from_frame(a[["k", "doc_id", "position"]])).to_numpy()
    # safe label: no wrong position of the state is committed at this one's step or before it
    first_wrong = a.done.where(a.agree == 0).groupby([a.k, a.doc_id, a.state_id]).transform("min").fillna(np.inf)
    a["safe"] = (a.done < first_wrong).astype(float)
    rows = fit.load_fit_rows(str(path), fit.ARMS, half, POS, STRUCT, 32, active_block_only=True, block_features=FIELD)
    b = a.set_index(["state_id", "position"]).loc[pd.MultiIndex.from_arrays(
        [rows.pos.state_id, rows.pos.position])].reset_index()
    assert np.array_equal(b.agree, rows.pos.agree)
    assert np.allclose([got["label_share"]["plain"], got["label_share"]["safe"]], [b.agree.mean(), b.safe.mean()])

    # pi_hat of each row from a fit on the other folds' documents, once per label
    X, ell = rows.features(POS + STRUCT + FIELD), b.ell.to_numpy()
    fold = np.array([derive_seed(0, "feature-choice", str(int(d))) % folds for d in b.doc_id])
    weight = 1 / (b.groupby("state_id").position.transform("size") * b.groupby("doc_id").state_id.transform("nunique"))
    pi = {}
    for label in ("agree", "safe"):
        pi[label] = np.empty(len(b))
        for f in np.unique(fold):
            tr = fold != f
            cal = PositionLogistic(position_features=tuple(POS + STRUCT), field_features=tuple(FIELD))
            cal.fit(ell[tr], b[label].to_numpy(float)[tr], {c: v[tr] for c, v in X.items()}, weight.to_numpy()[tr])
            pi[label][~tr] = cal.predict_arrays(ell[~tr], {c: v[~tr] for c, v in X.items()})
    score = {"threshold": ell, "topk": ell, "c3b": pi["agree"], "plain_each": pi["agree"],
             "safe_each": pi["safe"], "safe_budget": pi["safe"]}

    # share of steps with a wrong commit at 4 (states of k = 4) and 8 (k = 8) tokens per step, in the sample and
    # in each resample of the documents, the speed matched inside that resample
    docs, wrong, bad = np.unique(b.doc_id), 1 - b.agree.to_numpy(float), {}
    counts = np.vstack([np.ones(docs.size), doc_boot_counts(docs.size, n_boot, label="c3b-safe-label")])
    for target in (4, 8):
        states = [g for (k, *_), g in b.groupby(["k", "doc_id", "state_id"]).indices.items() if k == target]
        w = counts[:, np.searchsorted(docs, b.doc_id.to_numpy()[[g[0] for g in states]])]   # resamples x states
        for r in RULES:
            q = [score[r][g] for g in states]
            cost = [np.cumsum(1 - np.sort(x)[::-1]) for x in q] if r in ("c3b", "safe_budget") else [-x for x in q]
            grid = np.quantile(np.concatenate(cost), np.linspace(0, 1, 400))
            knobs = np.arange(1, 33) if r == "topk" else np.unique(grid)
            per_state = [_tokens_and_wrong(r, x, wrong[g], knobs) for x, g in zip(q, states)]
            n_tok, has_wrong = np.array([t[0] for t in per_state]), np.array([t[1] for t in per_state], float)
            speed, share = (w @ n_tok) / w.sum(1)[:, None], (w @ has_wrong) / w.sum(1)[:, None]
            bad[r, target] = np.array([np.interp(target, s, h) for s, h in zip(speed, share)])

    def ci(x, level=.05):       # sample value, then the percentile interval of the resamples
        return [x[0], *np.quantile(x[1:], [level / 2, 1 - level / 2])]

    def same(what, have, want):
        assert np.allclose([have[0], *have[1]], want, rtol=1e-6, atol=1e-9), what

    both = {r: (bad[r, 4] + bad[r, 8]) / 2 for r in RULES}
    gain = {r: ci(both["c3b"] - both[r], .025) for r in SAFE}
    known = ci(bad["topk", 4] - bad["threshold", 4])
    for r in RULES:
        for t in (4, 8):
            same((r, t), got["bad_steps"][r][str(t)], ci(bad[r, t]))
    for r in SAFE:
        same(("gain", r), got["fewer_bad_steps_than_c3b"][r], gain[r])
    same("known", got["topk_minus_threshold_at_4"], known)
    for r in RULES[1:]:
        for t in (4, 8):
            same(("threshold minus", r, t), got["threshold_minus"][r][str(t)], ci(bad["threshold", t] - bad[r, t]))
        same(("threshold minus", r, "both"), got["threshold_minus"][r]["both"], ci(both["threshold"] - both[r]))
    assert got["decision"] == S.decide(known[1:], {r: (g[0], g[1:]) for r, g in gain.items()})
