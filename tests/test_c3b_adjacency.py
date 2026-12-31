"""C3b's extra cost for committing neighbours in one step (deviation 32)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from c3.decode.policies import C3b, StepContext, TopKConfidence, budget_greedy, budget_prefix
import pick_knobs as pk
import run_t12


def test_without_a_penalty_it_is_the_plain_rule():
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = np.round(rng.random(12), 1)                       # with ties
        a, b = budget_prefix(p, .7), budget_greedy(p, np.arange(12), .7, 0.0)
        assert np.array_equal(a[0], b[0]) and a[1] == b[1] and a[2] == pytest.approx(b[2])


def test_a_neighbour_is_put_off_and_charged():
    p, pos = np.array([.95, .94, .90]), np.array([10, 11, 20])
    order, n, spent = budget_greedy(p, pos, .16, 2.0)          # .05, then .10, then .06 * 3
    assert order.tolist() == [0, 2, 1] and n == 2 and spent == pytest.approx(.15)
    assert budget_prefix(p, .16)[1] == 2 and budget_prefix(p, .16)[0].tolist() == [0, 1, 2]
    # Index neighbours that are not sequence neighbours cost nothing extra.
    assert budget_greedy(p, np.array([10, 12, 20]), .16, 2.0)[0].tolist() == [0, 1, 2]


def test_the_committed_sets_are_nested_in_beta():
    rng = np.random.default_rng(1)
    for _ in range(20):
        p, pos = rng.random(16), np.sort(rng.choice(32, 16, replace=False))
        got = [budget_greedy(p, pos, b, 8.0) for b in (.05, .3, 1., 4., 1e9)]
        assert all(np.array_equal(got[0][0], g[0]) for g in got)
        assert [g[1] for g in got] == sorted(g[1] for g in got) and got[-1][1] == 16


class _Cal:
    used, feature_ranges = (), {}

    def predict_arrays(self, ell, feats):
        return 1 / (1 + np.exp(-ell))


def test_the_policy_uses_sequence_positions():
    p = np.array([.95, .94, .90])
    stats, ctx = {"ell": np.log(p / (1 - p))}, StepContext(step=0, positions=np.array([10, 11, 20]))
    order, n = C3b(beta=.16, calibrator=_Cal(), adj=2.0).select(stats, ctx)
    assert order[:n].tolist() == [0, 2]
    order, n = C3b(beta=.16, calibrator=_Cal()).select(stats, ctx)
    assert order[:n].tolist() == [0, 1]
    with pytest.raises(ValueError, match="adj"):
        C3b(beta=.1, adj=-1.0)


def test_top_k_with_the_neighbour_cost_takes_k_and_defers_neighbours():
    p = np.array([.95, .94, .90])
    stats, ctx = {"ell": np.log(p / (1 - p))}, StepContext(step=0, positions=np.array([10, 11, 20]))
    for adj, want in ((0.0, [0, 1]), (8.0, [0, 2])):
        order, n = TopKConfidence(2, adj=adj).select(stats, ctx)
        assert n == 2 and order[:n].tolist() == want


def test_the_knob_picker_keeps_the_variant_and_refuses_a_mix():
    pts = [(2.0, {"policy": "c3b", "beta": .05, "adj": 2.0}), (8.0, {"policy": "c3b", "beta": 3.2, "adj": 2.0})]
    assert [pk.pick_for_target("c3b", pts, t)[0]["adj"] for t in (2.0, 4.0)] == [2.0, 2.0]
    assert "adj" not in pk.pick_for_target("c3b", [(s, {k: v for k, v in c.items() if k != "adj"})
                                                   for s, c in pts], 4.0)[0]
    base = [("threshold", "tau", .9, .5), ("entropy_bounded", "gamma", .1, 5.), ("c3a", "alpha", .1, .5)]
    meas = {}
    for pol, k, lo, hi in base:
        for v, s in ((lo, 1.5), (hi, 9.0)):
            meas[f"{pol}{v}"] = {"config": {"policy": pol, k: v}, "tokens_per_step": s}
    for e, s in ((1e-3, 1.5), (1.0, 9.0)):
        meas[f"klass{e}"] = {"config": {"policy": "klass", "tau": .9, "eps_kl": e, "history": 2,
                                        "fallback": 1}, "tokens_per_step": s}
    for adj, b, s in ((0.0, .05, 1.5), (2.0, 2.0, 9.0)):
        meas[f"c3b{adj}"] = {"config": {"policy": "c3b", "beta": b, "adj": adj}, "tokens_per_step": s}
    with pytest.raises(SystemExit, match="different adj"):
        pk.build_grid("gsm8k", {k: {**v, "n": 1, "mean_of_ratios": 1., "ms_per_forward": 1.}
                                for k, v in meas.items()}, 1, {})


def test_the_dev_problems_are_the_draw_and_none_is_a_fit_problem(tmp_path):
    fit, dev = (json.loads((ROOT / f"artifacts/c3/g3_{x}_docs_gsm8k-train.json").read_text())
                for x in ("fit", "dev"))
    rest = sorted(set(range(fit["of"])) - set(fit["doc_ids"]))
    draw = np.random.default_rng(dev["seed"]).choice(rest, size=dev["n"], replace=False)
    assert dev["of"] == len(rest) and dev["doc_ids"] == sorted(int(i) for i in draw)
    assert not set(dev["doc_ids"]) & set(fit["doc_ids"]) and len(set(dev["doc_ids"])) == 500

    recs = [{"doc_id": i} for i in range(7473)]
    f = tmp_path / "ids.json"
    f.write_text(json.dumps(dev))
    assert [r["doc_id"] for r in run_t12.keep_listed(recs, f, "gsm8k-train")] == dev["doc_ids"]
    with pytest.raises(SystemExit, match="collide"):
        run_t12.keep_listed(recs, f, "gsm8k")
    with pytest.raises(SystemExit, match="not in"):
        run_t12.keep_listed(recs[:10], f, "gsm8k-train")
