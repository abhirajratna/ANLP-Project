"""T12 knob calibration: scripts/pick_knobs.py.

Fit-half calibration runs (run_t12 output directories) go in; one grid per task comes out,
with every adaptive decoder's knob interpolated to 2 / 4 / 8 tokens per step.  The speed of a
configuration is the aggregate 256*N / sum(n_forward), never the mean of per-problem ratios.
"""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pick_knobs as pk  # noqa: E402

CAL = ROOT / "prereg" / "t12_cal.json"


def rec(doc_id, nfe, config="c", gen=256):
    return {"config": config, "doc_id": doc_id, "n_forward": nfe,
            "tokens_per_step": gen / nfe, "seconds": 0.5 * nfe, "error": None}


# ---- the speed metric ----------------------------------------------------------------

def test_speed_is_aggregate_not_mean_of_ratios():
    # two problems: 32 forward passes (8 tok/step) and 128 (2 tok/step)
    rs = [rec(0, 32), rec(1, 128)]
    mean_of_ratios = sum(r["tokens_per_step"] for r in rs) / len(rs)
    assert mean_of_ratios == 5.0
    assert pk.aggregate_speed(rs, 256) == pytest.approx(256 * 2 / 160)  # 3.2
    assert pk.aggregate_speed(rs, 256) != pytest.approx(mean_of_ratios)


def test_speed_of_empty_set_is_an_error():
    with pytest.raises(ValueError):
        pk.aggregate_speed([], 256)


# ---- interpolation to a target ---------------------------------------------------------

def tau_points(*pairs):
    """(tokens/step, config) pairs of a threshold path, slowest first."""
    return [(s, {"policy": "threshold", "tau": t}) for s, t in pairs]


def test_interpolates_log_speed_and_logit_tau():
    pts = tau_points((2.0, 0.9), (8.0, 0.5))
    knobs, info = pk.pick_for_target("threshold", pts, 4.0)
    # 4 is the geometric midpoint of 2 and 8, logit(0.9)/2 + logit(0.5)/2 = 1.0986 -> 0.75
    assert knobs == {"tau": pytest.approx(0.75, abs=1e-3)}
    assert info["unmatched_at_target"] is False


def test_pick_at_a_calibrated_point_returns_that_point():
    pts = tau_points((2.0, 0.9), (4.0, 0.8), (8.0, 0.5))
    knobs, _ = pk.pick_for_target("threshold", pts, 4.0)
    assert knobs == {"tau": pytest.approx(0.8, abs=1e-3)}


def test_picks_are_monotone_in_the_target_even_if_speeds_are_noisy():
    # tau 0.6 measured slower than tau 0.8 (noise): the order along the knob axis rules
    pts = tau_points((2.0, 0.99), (3.0, 0.9), (2.8, 0.8), (6.0, 0.6), (12.0, 0.4))
    taus = [pk.pick_for_target("threshold", pts, t)[0]["tau"] for t in (2.0, 3.0, 4.0, 6.0, 8.0)]
    assert taus == sorted(taus, reverse=True)
    assert all(0.4 <= t <= 0.99 for t in taus)


@pytest.mark.parametrize("policy,key,lo,hi", [
    ("entropy_bounded", "gamma", 0.01, 1.0),
    ("c3a", "alpha", 0.02, 0.6),
])
def test_other_knobs_increase_with_speed(policy, key, lo, hi):
    pts = [(2.0, {"policy": policy, key: lo}), (8.0, {"policy": policy, key: hi})]
    picks = [pk.pick_for_target(policy, pts, t)[0][key] for t in (2.0, 3.0, 4.0, 6.0, 8.0)]
    assert picks == sorted(picks)
    assert picks[0] == pytest.approx(lo, rel=0.05) and picks[-1] == pytest.approx(hi, rel=0.05)
    assert picks[2] == pytest.approx(math.sqrt(lo * hi), rel=0.05) if policy == "entropy_bounded" else True


def test_klass_interpolates_tau_and_eps_along_the_path():
    pts = [(2.0, {"policy": "klass", "tau": 0.9, "eps_kl": 0.001, "history": 2, "fallback": 1}),
           (8.0, {"policy": "klass", "tau": 0.5, "eps_kl": 0.1, "history": 2, "fallback": 1})]
    knobs, _ = pk.pick_for_target("klass", pts, 4.0)
    assert knobs["tau"] == pytest.approx(0.75, abs=1e-3)
    assert knobs["eps_kl"] == pytest.approx(0.01, rel=0.05)  # geometric midpoint
    assert knobs["history"] == 2 and knobs["fallback"] == 1


OSDT_CAL = [{"policy": "osdt", "kappa": 0.95, "eps": 0.01},
            {"policy": "osdt", "kappa": 0.6, "eps": 0.2}]


def test_a_run_without_osdt_still_produces_the_prereg_seven(tmp_path):
    """osdt is optional: the frozen prereg grid does not calibrate it, and must still work."""
    g = make_run(tmp_path, "cal-gsm8k", "gsm8k", cal_configs())
    grid = pk.pick_runs([g])["gsm8k"]
    assert len(grid["configs"]) == 21
    assert not [c for c in grid["configs"] if c["policy"] == "osdt"]
    assert "7 decoders" in grid["what"]


def test_osdt_is_picked_when_a_run_calibrated_it(tmp_path):
    g = make_run(tmp_path, "cal-gsm8k", "gsm8k", cal_configs() + OSDT_CAL)
    grid = pk.pick_runs([g])["gsm8k"]
    picked = [c for c in grid["configs"] if c["policy"] == "osdt"]
    assert len(picked) == 3                               # one per speed
    assert all(set(c) == {"policy", "kappa", "eps"} for c in picked)
    assert len(grid["configs"]) == 24
    assert "8 decoders" in grid["what"]
    # Faster speeds get a lower effective cutoff.
    cuts = [pk._osdt_cut(c) for c in picked]
    assert cuts == sorted(cuts, reverse=True)


def test_one_lone_osdt_setting_is_an_error_not_a_silent_opt_out(tmp_path):
    g = make_run(tmp_path, "cal-gsm8k", "gsm8k", cal_configs() + OSDT_CAL[:1])
    with pytest.raises(SystemExit, match="osdt"):
        pk.pick_runs([g])


def test_osdt_interpolates_the_cap_and_the_slack_along_the_path():
    pts = [(2.0, {"policy": "osdt", "kappa": 0.9, "eps": 0.01}),
           (8.0, {"policy": "osdt", "kappa": 0.5, "eps": 0.2})]
    knobs, _ = pk.pick_for_target("osdt", pts, 4.0)
    assert knobs["kappa"] == pytest.approx(0.75, abs=1e-3)
    assert knobs["eps"] == pytest.approx(0.045, rel=0.05)      # geometric midpoint
    assert set(knobs) == {"kappa", "eps"}


def test_osdt_picks_get_more_aggressive_with_the_target():
    pts = [(2.0, {"policy": "osdt", "kappa": 0.95, "eps": 0.01}),
           (4.0, {"policy": "osdt", "kappa": 0.8, "eps": 0.05}),
           (8.0, {"policy": "osdt", "kappa": 0.6, "eps": 0.2})]
    cuts = [pk._osdt_cut(pk.pick_for_target("osdt", pts, t)[0]) for t in (2.0, 4.0, 8.0)]
    assert cuts == sorted(cuts, reverse=True)      # a faster target means a lower cutoff


def test_an_osdt_slack_outside_the_unit_interval_is_refused():
    # eps = 0 cannot be swept in log space, and a schedule relaxed by 100% commits
    # everything; both mean a malformed grid rather than a usable setting.
    for bad in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError):
            pk._osdt_cut({"kappa": 0.8, "eps": bad})


def test_target_far_outside_the_calibrated_range_is_refused():
    pts = tau_points((2.0, 0.9), (4.0, 0.8))
    with pytest.raises(pk.OutOfRange):
        pk.pick_for_target("threshold", pts, 8.0)       # fastest is 4: half of the target
    with pytest.raises(pk.OutOfRange):
        pk.pick_for_target("threshold", pts, 1.0)


def test_target_within_ten_percent_of_an_end_uses_that_end():
    pts = tau_points((2.0, 0.9), (7.5, 0.5))              # 7.5 is within 10% of 8
    knobs, info = pk.pick_for_target("threshold", pts, 8.0)
    assert knobs == {"tau": 0.5}
    assert info["achieved_tokens_per_step"] == 7.5
    assert info["unmatched_at_target"] is False


# ---- KLASS at speed 8 ----------------------------------------------------------------

def test_klass_that_cannot_reach_the_top_target_is_marked_unmatched():
    pts = [(2.0, {"policy": "klass", "tau": 0.9, "eps_kl": 0.001, "history": 2, "fallback": 1}),
           (5.0, {"policy": "klass", "tau": 0.4, "eps_kl": 0.1, "history": 2, "fallback": 1})]
    knobs, info = pk.pick_for_target("klass", pts, 8.0)
    assert knobs == {"tau": 0.4, "eps_kl": 0.1, "history": 2, "fallback": 1}  # the fastest
    assert info["unmatched_at_target"] is True
    assert info["achieved_tokens_per_step"] == 5.0


# ---- synthetic calibration runs -------------------------------------------------------

def cal_configs():
    return json.loads(CAL.read_text())["configs"]


def path_nfes(klass_top):
    """Forward passes per problem along each adaptive path of the 32-config calibration grid:
    2, 2.67, 4, 5.33, 8, 10.67, 16, 21.3, 32 tokens/step, as many knobs as the path has
    (klass_top = the fastest of klass's six)."""
    nfes = [128, 96, 64, 48, 32, 24, 16, 12, 8]
    return {"threshold": nfes[:8], "entropy_bounded": nfes, "c3a": nfes[:8],
            "klass": nfes[:5] + [klass_top],
            "osdt": [128, 32],            # optional: 2 and 8 tokens/step, bracketing the targets
            "c3b": [128, 32]}             # likewise, with beta rather than a cap


def make_run(root, name, task, configs, scale=1.0, klass_top=24, half="fit",
             manifest_halves=None, n_problems=3, manifest_name="manifest.json"):
    run = root / name
    run.mkdir()
    manifest = {str(d): (manifest_halves or {}).get(d, 0) for d in range(n_problems)}
    (root / manifest_name).write_text(json.dumps(manifest))
    (root / manifest_name).with_suffix(".meta.json").write_text(json.dumps({"task": task}))
    meta = {"task": task, "half": half, "gen_length": 256, "block_length": 32,
            "precision": "fp16", "prompt": {"format": "chat", "fewshot": 0},
            "manifest": str(root / manifest_name)}
    (run / "t12.shard0of1.meta.json").write_text(json.dumps(meta))
    seen = {}
    lines = []
    for cfg in configs:
        i = seen.get(cfg["policy"], 0)
        seen[cfg["policy"]] = i + 1
        nfe = 64 if cfg["policy"] == "topk_conf" else path_nfes(klass_top)[cfg["policy"]][i]
        key = pk.config_key(cfg)
        for d in range(n_problems):
            lines.append(json.dumps({**cfg, **rec(d, round(nfe * scale), key)}))
    (run / "t12.shard0of1.jsonl").write_text("\n".join(lines) + "\n")
    return run


def test_committed_calibration_grid_is_fit_half_and_has_the_adaptive_paths():
    d = json.loads(CAL.read_text())
    assert d["half"] == "fit"
    by = {}
    for c in d["configs"]:
        by.setdefault(c["policy"], []).append(c)
    assert len(d["configs"]) == 32
    assert {p: len(v) for p, v in by.items()} == {
        "topk_conf": 1, "threshold": 8, "entropy_bounded": 9, "klass": 6, "c3a": 8}
    assert len({pk.config_key(c) for c in d["configs"]}) == 32


def test_per_task_grids_come_out_one_per_task(tmp_path):
    cfgs = cal_configs()
    g = make_run(tmp_path, "cal-gsm8k", "gsm8k", cfgs)
    m = make_run(tmp_path, "cal-mbpp", "mbpp", cfgs, scale=1.25, manifest_name="m2.json")
    grids = pk.pick_runs([g, m])
    assert sorted(grids) == ["gsm8k", "mbpp"]
    for task, grid in grids.items():
        assert grid["task"] == task
        assert grid["status"] == "calibrated"
        cs = grid["configs"]
        assert len(cs) == 21                                  # 7 decoders x 3 speeds
        assert [c["k"] for c in cs if c["policy"] == "topk_conf"] == [2, 4, 8]
        assert [c["k"] for c in cs if c["policy"] == "margin"] == [2, 4, 8]
        # the policy kwargs are exactly what run_t12.build_policy hands to the constructors
        assert all(set(c) <= {"policy", "k", "tau", "gamma", "eps_kl", "history", "fallback",
                              "alpha", "lam"} for c in cs)
        assert len({pk.config_key(c) for c in cs}) == 21
        assert set(grid["speed_of_config"].values()) == {1, 2, 3}
    # different speeds in the two tasks give different knobs for the same decoder
    thr = {t: [c["tau"] for c in grids[t]["configs"] if c["policy"] == "threshold"]
           for t in grids}
    assert thr["gsm8k"] != thr["mbpp"]
    for t in thr:
        assert thr[t] == sorted(thr[t], reverse=True)


def test_picks_are_the_calibrated_knobs_when_the_targets_are_hit_exactly(tmp_path):
    run = make_run(tmp_path, "cal-gsm8k", "gsm8k", cal_configs())
    grid = pk.pick_runs([run])["gsm8k"]
    # NFE 128 / 64 / 32 are exactly 2 / 4 / 8 tok/step: knobs 1, 3 and 5 of each path
    cal = cal_configs()
    for pol, key in (("threshold", "tau"), ("entropy_bounded", "gamma"),
                     ("klass", "tau"), ("c3a", "alpha")):
        path = [c[key] for c in cal if c["policy"] == pol]
        got = [c[key] for c in grid["configs"] if c["policy"] == pol]
        assert got == pytest.approx([path[0], path[2], path[4]], rel=0.02), pol
    assert all(not p["unmatched_at_target"] for p in grid["picks"])
    assert len(grid["picks"]) == 12                           # 4 adaptive decoders x 3 speeds


def test_klass_that_tops_out_at_five_is_unmatched_at_8(tmp_path):
    # make every klass setting slow: scale NFE so the fastest is 5 tok/step
    cfgs = cal_configs()
    run = make_run(tmp_path, "cal-mbpp", "mbpp", cfgs, klass_top=24)
    # rewrite the klass records to NFEs 256, 200, 160, 128, 90, 51 (1.0 .. 5.02 tok/step)
    jl = run / "t12.shard0of1.jsonl"
    new = {pk.config_key(c): n for c, n in
           zip([c for c in cfgs if c["policy"] == "klass"], [256, 200, 160, 128, 90, 51])}
    out = []
    for line in jl.read_text().splitlines():
        r = json.loads(line)
        if r["policy"] == "klass":
            r["n_forward"] = new[r["config"]]
            r["tokens_per_step"] = 256 / r["n_forward"]
        out.append(json.dumps(r))
    jl.write_text("\n".join(out) + "\n")
    grid = pk.pick_runs([run])["mbpp"]
    slot3 = [p for p in grid["picks"] if p["policy"] == "klass" and p["speed"] == 3][0]
    assert slot3["unmatched_at_target"] is True
    assert slot3["achieved_tokens_per_step"] == pytest.approx(256 / 51, rel=1e-6)
    last = [c for c in cfgs if c["policy"] == "klass"][-1]
    klass = [c for c in grid["configs"] if c["policy"] == "klass"]
    assert klass[2]["tau"] == last["tau"] and klass[2]["eps_kl"] == last["eps_kl"]
    # the unmatched flag lives next to the configs, never inside them (it would reach the
    # policy constructor and change the config key)
    assert "unmatched_at_target" not in klass[2]
    others = [p for p in grid["picks"] if p["policy"] != "klass"]
    assert all(not p["unmatched_at_target"] for p in others)


# ---- only the fit half -----------------------------------------------------------------

def test_refuses_a_run_whose_meta_half_is_not_fit(tmp_path):
    run = make_run(tmp_path, "cal-gsm8k", "gsm8k", cal_configs(), half="report")
    with pytest.raises(SystemExit, match="fit"):
        pk.pick_runs([run])


def test_refuses_a_run_with_a_report_half_record(tmp_path):
    run = make_run(tmp_path, "cal-gsm8k", "gsm8k", cal_configs(), manifest_halves={2: 1})
    with pytest.raises(SystemExit, match="report half"):
        pk.pick_runs([run])


def test_refuses_a_run_without_a_manifest_to_check_against(tmp_path):
    run = make_run(tmp_path, "cal-gsm8k", "gsm8k", cal_configs())
    meta_path = run / "t12.shard0of1.meta.json"
    meta = json.loads(meta_path.read_text())
    meta["manifest"] = None
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="manifest"):
        pk.pick_runs([run])


def test_refuses_two_runs_of_the_same_task(tmp_path):
    a = make_run(tmp_path, "a", "gsm8k", cal_configs())
    b = make_run(tmp_path, "b", "gsm8k", cal_configs(), manifest_name="m2.json")
    with pytest.raises(SystemExit, match="gsm8k"):
        pk.pick_runs([a, b])


# ---- command line ------------------------------------------------------------------------

def test_cli_writes_one_file_per_task_and_none_by_default(tmp_path, capsys):
    cfgs = cal_configs()
    g = make_run(tmp_path, "cal-gsm8k", "gsm8k", cfgs)
    m = make_run(tmp_path, "cal-mbpp", "mbpp", cfgs, manifest_name="m2.json")
    assert pk.main([str(g), str(m)]) == 0
    assert "tok/step" in capsys.readouterr().out
    assert not list(tmp_path.glob("t12_grid*"))
    out = tmp_path / "grids"
    assert pk.main([str(g), str(m), "--out-dir", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["t12_grid_gsm8k.json", "t12_grid_mbpp.json"]
    d = json.loads((out / "t12_grid_gsm8k.json").read_text())
    assert len(d["configs"]) == 21 and d["task"] == "gsm8k"


# ---- the grid is what run_t12 consumes -----------------------------------------------------

def test_grid_loads_through_run_t12_and_keys_agree(tmp_path):
    run_t12 = pytest.importorskip("run_t12")
    cfgs = cal_configs()
    run = make_run(tmp_path, "cal-gsm8k", "gsm8k", cfgs)
    assert all(pk.config_key(c) == run_t12.config_key(c) for c in cfgs)
    out = tmp_path / "grids"
    assert pk.main([str(run), "--out-dir", str(out)]) == 0
    path = out / "t12_grid_gsm8k.json"
    loaded = run_t12.load_configs(path)
    assert len(loaded) == 21
    grid = json.loads(path.read_text())
    assert set(grid["speed_of_config"]) == {run_t12.config_key(c) for c in loaded}
    # the calibration grid itself loads too, and is what --half fit runs
    assert len(run_t12.load_configs(CAL)) == 32


# --- c3b: the step-risk budget ---------------------------------------------------
# C3b's knob is beta, the budget a step may spend: sum over the committed prefix of
# (1 - pi_hat).  Larger beta commits more per step, so unlike tau it runs the same way
# as speed.  It is a positive scale, not a probability, so it is swept in log(beta).

C3B_CAL = [{"policy": "c3b", "beta": 0.05}, {"policy": "c3b", "beta": 2.0}]


def test_c3b_beta_increases_with_speed_and_is_geometric():
    pts = [(2.0, {"policy": "c3b", "beta": 0.05}), (8.0, {"policy": "c3b", "beta": 3.2})]
    picks = [pk.pick_for_target("c3b", pts, t)[0]["beta"] for t in (2.0, 4.0, 8.0)]
    assert picks == sorted(picks)
    assert picks[0] == pytest.approx(0.05, rel=0.05) and picks[-1] == pytest.approx(3.2, rel=0.05)
    assert picks[1] == pytest.approx(math.sqrt(0.05 * 3.2), rel=0.05)   # log(beta), not beta


def test_a_non_positive_beta_is_refused_rather_than_swept():
    """log(0) is -inf and a negative budget has no meaning; C3b itself rejects beta <= 0."""
    for bad in (0.0, -0.5):
        with pytest.raises(ValueError, match="beta"):
            pk._coords("c3b", {"policy": "c3b", "beta": bad})


def test_a_run_without_c3b_still_produces_the_prereg_seven(tmp_path):
    """c3b is optional, exactly as osdt is: a frozen prereg grid must not be obliged to
    carry it."""
    g = make_run(tmp_path, "cal-gsm8k", "gsm8k", cal_configs())
    grid = pk.pick_runs([g])["gsm8k"]
    assert not [c for c in grid["configs"] if c["policy"] == "c3b"]
    assert len(grid["configs"]) == 21


def test_c3b_is_picked_when_a_run_calibrated_it(tmp_path):
    g = make_run(tmp_path, "cal-gsm8k", "gsm8k", cal_configs() + C3B_CAL)
    grid = pk.pick_runs([g])["gsm8k"]
    picked = [c for c in grid["configs"] if c["policy"] == "c3b"]
    assert len(picked) == 3
    assert all(set(c) == {"policy", "beta"} for c in picked)
    assert [c["beta"] for c in picked] == sorted(c["beta"] for c in picked)
    assert len(grid["configs"]) == 24


def test_osdt_ends_short_of_a_target_at_its_end_setting(tmp_path):
    """3.2 and 6.1 tokens per step: 2 and 8 are out of reach; one setting may serve two targets."""
    for nfe, n in (((80, 42), 3), ((80, 78), 2)):
        run = make_run(tmp_path, f"cal{n}", "gsm8k", cal_configs() + OSDT_CAL)
        log = run / "t12.shard0of1.jsonl"
        rows = [json.loads(x) for x in log.read_text().splitlines()]
        for r in rows:
            for cfg, f in zip(OSDT_CAL, nfe):
                if r["config"] == pk.config_key(cfg):
                    r.update(n_forward=f, tokens_per_step=256 / f)
        log.write_text("".join(json.dumps(r) + "\n" for r in rows))
        grid = pk.pick_runs([run])["gsm8k"]
        picks = [p for p in grid["picks"] if p["policy"] == "osdt"]
        assert [p["unmatched_at_target"] for p in picks] == [True, n == 2, True]
        assert len([c for c in grid["configs"] if c["policy"] == "osdt"]) == n
        assert all(p["config_key"] in grid["speed_of_config"] for p in picks)


def test_on_a_train_split_the_main_pair_gets_a_fourth_setting_at_10(tmp_path):
    """Deviation 33; the grids of the test sets keep three speeds."""
    fast = [{"policy": "c3b", "beta": b} for b in (.05, 2.0)]
    run = make_run(tmp_path, "cal", "gsm8k-train", cal_configs() + fast)
    log = run / "t12.shard0of1.jsonl"               # c3b's fastest setting: 12.8 tokens per step instead of 8
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    for r in rows:
        if r["config"] == pk.config_key(fast[1]):
            r.update(n_forward=20, tokens_per_step=12.8)
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    grid = pk.pick_runs([run])["gsm8k-train"]
    got = {p["policy"]: p for p in grid["picks"] if p["target_tokens_per_step"] == 10}
    assert set(got) == {"threshold", "c3b"} and all(p["speed"] == 4 for p in got.values())
    assert grid["targets"]["speed4"] == 10 and len(grid["configs"]) == 26 and sorted(set(grid["speed_of_config"].values())) == [1, 2, 3, 4]


def test_c3b_and_osdt_can_both_be_picked_in_one_run(tmp_path):
    g = make_run(tmp_path, "cal-gsm8k", "gsm8k", cal_configs() + OSDT_CAL + C3B_CAL)
    grid = pk.pick_runs([g])["gsm8k"]
    assert len(grid["configs"]) == 27
    for p in ("osdt", "c3b"):
        assert len([c for c in grid["configs"] if c["policy"] == p]) == 3


def _edit(path, **over):
    path.write_text(json.dumps({**json.loads(path.read_text()), **over}))


def _split(tmp_path, moved, task="gsm8k-train"):
    """One run with every setting, and the same records as two runs: ``moved`` says which settings came later."""
    full = make_run(tmp_path, "full", task, cal_configs())
    rows = [json.loads(x) for x in (full / "t12.shard0of1.jsonl").read_text().splitlines()]
    out = [full]
    for name, keep in (("first", lambda r: not moved(r)), ("later", moved)):
        run = tmp_path / name
        run.mkdir()
        (run / "t12.shard0of1.meta.json").write_text((full / "t12.shard0of1.meta.json").read_text())
        _edit(run / "t12.shard0of1.meta.json", configs_sha256=name)
        code = {"git_commit": "c0" if name == "first" else "c1"}
        (run / "t12.shard0of1.jsonl").write_text("".join(json.dumps({**r, **code}) + "\n" for r in rows if keep(r)))
        out.append(run)
    return out


def _slow(r):
    return r["policy"] == "threshold" and r["n_forward"] > 64              # 2 and 2.67 tokens per step


def test_a_later_run_extends_the_first_as_if_they_were_one(tmp_path):
    full, first, later = _split(tmp_path, _slow)
    want, got = pk.pick_runs([full])["gsm8k-train"], pk.pick_runs([first], extend=[later])["gsm8k-train"]
    assert got["configs"] == want["configs"] and got["picks"] == want["picks"]
    cal, one = got["calibration"], want["calibration"]
    added = [k for k, m in cal["settings"].items() if m["ms_per_forward"] is None]       # not timed on the same node
    assert added == ["threshold[tau=0.95]", "threshold[tau=0.99]"]
    assert cal["settings"] == {k: {**m, "ms_per_forward": None} if k in added else m for k, m in one["settings"].items()}
    assert (cal["configs_sha256"], cal["git_commits"]) == ("first", ["c0"]) and "extended_by" not in one
    assert cal["extended_by"] == [{"configs_sha256": "later", "git_commits": ["c1"], "settings": added}]
    pk.main([str(first), "--extend", str(later), "--out-dir", str(tmp_path / "o")])
    assert json.loads((tmp_path / "o" / "t12_grid_gsm8k-train.json").read_text())["configs"] == want["configs"]


def test_a_run_that_is_not_the_same_cell_extends_nothing(tmp_path):
    _, first, later = _split(tmp_path, _slow)
    log, meta = later / "t12.shard0of1.jsonl", later / "t12.shard0of1.meta.json"
    rows = log.read_text().splitlines()
    with pytest.raises(SystemExit, match="repeats settings"):
        pk.pick_runs([first], extend=[later, later])
    log.write_text("\n".join(x for x in rows if json.loads(x)["doc_id"]) + "\n")
    with pytest.raises(SystemExit, match="other problems"):
        pk.pick_runs([first], extend=[later])
    log.write_text("\n".join(rows) + "\n")
    for field in ("model", "calibrator_sha256_by_kind", "gen_length"):
        was = meta.read_text()
        _edit(meta, **{field: 128})
        with pytest.raises(SystemExit, match=field):
            pk.pick_runs([first], extend=[later])
        meta.write_text(was)
    with pytest.raises(SystemExit, match="no run of that task"):
        pk.pick_runs([], extend=[later])


def test_a_later_run_extends_no_test_task(tmp_path):
    _, first, later = _split(tmp_path, _slow, "gsm8k")
    with pytest.raises(SystemExit, match="only a knob run on a train split"):
        pk.pick_runs([first], extend=[later])


@pytest.mark.parametrize("passes, later, refused", [
    # the run ends at this many passes per problem, of 256 tokens; the later run brings the setting at ``later``
    (127, None, "target 2"),                        # slowest at 2.67, and nobody tried a slower one
    (95, 96, None),                                 # 2.67 is the slower one that was tried: it serves 2, flagged
    (95, 32, "target 2"),                           # the later run is at the other end: nobody tried a slower one
    (63, 64, "two speeds picked"),                  # slowest at 4 after all: it would serve 2 and 4
    (47, 48, "target 4")])                          # at 5.33: 4 is refused
def test_the_slowest_setting_serves_2_only_after_slower_ones_were_tried(tmp_path, passes, later, refused):
    """Deviation 37."""
    full, first, more = _split(tmp_path, lambda r: r["policy"] == "threshold" and r["n_forward"] == later)
    log = first / "t12.shard0of1.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows if r["policy"] != "threshold" or r["n_forward"] <= passes))
    extend = [more] if later else []
    if refused:
        with pytest.raises(SystemExit, match=refused):
            pk.pick_runs([first], extend=extend)
        return
    picks = [p for p in pk.pick_runs([first], extend=extend)["gsm8k-train"]["picks"] if p["policy"] == "threshold"]
    assert [p["unmatched_at_target"] for p in picks] == [True, False, False, False]
    assert picks[0]["achieved_tokens_per_step"] == pytest.approx(256 / 96)


def test_a_manifest_of_the_train_split_is_refused_for_a_test_run(tmp_path):
    run = make_run(tmp_path, "cal", "gsm8k", cal_configs())
    pk.load_run(run)
    _edit(tmp_path / "manifest.meta.json", task="gsm8k-train")
    with pytest.raises(SystemExit, match="gsm8k-train"):
        pk.load_run(run)
    (tmp_path / "manifest.meta.json").unlink()
    with pytest.raises(SystemExit, match="unnamed"):
        pk.load_run(run)


@pytest.mark.parametrize("field", ["osdt_schedule_sha256", "calibrator_sha256_by_kind"])
def test_shards_with_different_inputs_do_not_pool(tmp_path, field):
    run = make_run(tmp_path, "cal", "gsm8k", cal_configs())
    first = json.loads((run / "t12.shard0of1.meta.json").read_text())
    (run / "t12.shard1of2.meta.json").write_text(json.dumps({**first, "shard": 1}))
    pk.load_run(run)                                    # only the shard number differs
    _edit(run / "t12.shard1of2.meta.json", **{field: "other"})
    with pytest.raises(SystemExit, match=field):
        pk.load_run(run)


def test_shard_records_without_a_meta_are_refused(tmp_path):
    run = make_run(tmp_path, "cal", "gsm8k", cal_configs())
    (run / "t12.shard1of2.jsonl").write_text("")
    with pytest.raises(SystemExit, match="t12.shard1of2.jsonl"):
        pk.load_run(run)


def test_the_grid_names_the_files_its_knobs_were_set_with(tmp_path):
    run = make_run(tmp_path, "cal", "gsm8k", cal_configs())
    _edit(run / "t12.shard0of1.meta.json", osdt_schedule_sha256="s1",
          calibrator_sha256_by_kind={"context_logistic": "c1"})
    cal = pk.pick_runs([run])["gsm8k"]["calibration"]
    assert cal["osdt_schedule_sha256"] == "s1"
    assert cal["calibrator_sha256_by_kind"] == {"context_logistic": "c1"}


def test_another_model_s_grid_does_not_overwrite_llada_s(tmp_path):
    run = make_run(tmp_path, "cal", "gsm8k", cal_configs())
    out = tmp_path / "grids"
    for model in ("llada-8b-instruct", "dream-7b-instruct"):
        _edit(run / "t12.shard0of1.meta.json", model=model)
        pk.main([str(run), "--out-dir", str(out)])
    assert sorted(p.name for p in out.iterdir()) == [
        "t12_grid_dream-7b-instruct_gsm8k.json", "t12_grid_gsm8k.json"]
    assert "dream-7b-instruct" in json.loads(
        (out / "t12_grid_dream-7b-instruct_gsm8k.json").read_text())["what"]


def test_one_neighbour_cost_is_kept_of_a_run_with_all_three(tmp_path):
    c3b = [{"policy": "c3b", "adj": a, "beta": b} for a in (0.0, 2.0) for b in (.1, 1.0, 20.0)]
    run = make_run(tmp_path, "cal", "gsm8k", cal_configs())
    log = run / "t12.shard0of1.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    like = [r for r in rows if r["policy"] == "topk_conf"]
    for c, s in zip(c3b, (1.5, 5, 12, 1.2, 3, 11)):
        rows += [{**{k: v for k, v in r.items() if k != "k"}, **c, "config": pk.config_key(c),
                  "n_forward": 256 / s, "tokens_per_step": s} for r in like]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="different adj"):
        pk.pick_runs([run])
    betas = []
    for adj in (0.0, 2.0):
        got = [c for c in pk.pick_runs([run], adj)["gsm8k"]["configs"] if c["policy"] == "c3b"]
        assert len(got) == 3 and {c["adj"] for c in got} == {adj}
        betas.append(got[1]["beta"])
    assert betas[0] < betas[1]                        # each from its own speeds
    with pytest.raises(SystemExit, match="no c3b setting with adj 8"):
        pk.pick_runs([run], 8.0)


def test_one_version_of_c3b_is_kept(tmp_path):
    """Deviation 35: the knob run holds the budget and both cutoffs, the sweep one of them."""
    versions = [{"policy": "c3b", "adj": 0.0, "beta": b} for b in (.1, 1.0, 20.0)]
    versions += [{"policy": p, "tau": t} for p in pk.CUTS for t in (.95, .5, .1)]
    run = make_run(tmp_path, "cal", "gsm8k-train", cal_configs())
    log = run / "t12.shard0of1.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    like = [r for r in rows if r["policy"] == "topk_conf"]
    for c, s in zip(versions, (1.5, 5, 12) * 3):
        rows += [{**{k: v for k, v in r.items() if k != "k"}, **c, "config": pk.config_key(c),
                  "n_forward": 256 / s, "tokens_per_step": s} for r in like]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="several versions of C3b"):
        pk.pick_runs([run])
    with pytest.raises(SystemExit, match="no neighbour cost"):
        pk.pick_runs([run], 2.0, "c3b_cut")
    for v in pk.C3B:
        grid = pk.pick_runs([run], version=v)["gsm8k-train"]
        mine = [c for c in grid["configs"] if c["policy"] in pk.C3B]
        assert {c["policy"] for c in mine} == {v} and len(mine) == 4                  # 2, 4, 8 and 10 tokens per step
        if v != "c3b":
            taus = [c["tau"] for c in mine]
            assert taus == sorted(taus, reverse=True) and all(.1 < t < .95 for t in taus)
            assert all(set(c) == {"policy", "tau"} for c in mine)


def test_the_g3_knob_grid_can_be_read_by_run_t12_and_rises_in_speed():
    import run_t12
    cfgs = json.loads((Path(pk.__file__).resolve().parents[1] / "prereg" / "g3_knobs.json").read_text())["configs"]
    assert len({run_t12.config_key(c) for c in cfgs}) == len(cfgs)
    assert {c["policy"] for c in cfgs} == set(pk.ADAPTIVE)
    for p in pk.ADAPTIVE:
        for adj in {c.get("adj") for c in cfgs if c["policy"] == p}:
            axis = [pk._axis(p, c) for c in cfgs if c["policy"] == p and c.get("adj") == adj]
            assert axis == sorted(axis) and len(set(axis)) == len(axis) >= 6
            [pk._coords(p, c) for c in cfgs if c["policy"] == p]


def test_the_slower_settings_go_on_where_the_knob_grid_ends():
    """Deviation 37, first use: each is slower than every setting of its decoder, so a later run can serve 2 tokens per step."""
    import run_t12
    first, more = (json.loads((ROOT / "prereg" / f).read_text())["configs"] for f in ("g3_knobs.json", "g3_knobs_slow.json"))
    assert {c["policy"] for c in more} == {"threshold", "entropy_bounded"}
    for p in ("threshold", "entropy_bounded"):
        mine, theirs = ([pk._axis(p, c) for c in cfgs if c["policy"] == p] for cfgs in (more, first))
        assert len(mine) == 2 and mine == sorted(mine) and max(mine) < min(theirs)
        [pk._coords(p, c) for c in more if c["policy"] == p]
    for c in more:
        run_t12.build_policy(c, {}, None, False, None)


def test_dreams_gsm8k_cell_needs_slower_settings_of_c3b_only():
    """Deviation 37, second use: its numbers from the committed speeds, and the new settings go on where the grid ends."""
    runs = [ROOT / "artifacts" / "t12" / f"g3knobs-dream-7b-instruct-gsm8k-train{x}" for x in ("", "-slow")]
    speed = {k: pk.aggregate_speed(rs, 256) for d in runs for k, rs in pk.load_run(d)[1].items()}
    slowest = {p: min(v for k, v in speed.items() if k.startswith(p)) for p in ("threshold", "entropy", "c3b[adj=0.0")}
    assert {p: round(v, 2) for p, v in slowest.items()} == {"threshold": 1.74, "entropy": 1.67, "c3b[adj=0.0": 2.23}
    with pytest.raises(SystemExit, match="c3b: slowest calibrated setting is 2.23"):
        pk.pick_runs([runs[0]], 0.0, "c3b", [runs[1]])
    first, more = (json.loads((ROOT / "prereg" / f).read_text())["configs"] for f in ("g3_knobs.json", "g3_knobs_slow_c3b.json"))
    mine, theirs = ([pk._axis("c3b", c) for c in cfgs if c["policy"] == "c3b" and c["adj"] == 0] for cfgs in (more, first))
    assert len(mine) == len(more) == 2 and mine == sorted(mine) and max(mine) < min(theirs)


def test_the_pilot_needs_no_rule_for_a_missed_4():
    """Deviation 37: the numbers of its paragraph on Dream MBPP, from the committed speeds of Ada job 160211."""
    _, by = pk.load_run(ROOT / "artifacts" / "t12" / "g3-dream-floor-mbpp")
    grid = {pk.config_key(c) for c in json.loads((ROOT / "prereg" / "g3_knobs.json").read_text())["configs"]}
    speed = {k: pk.aggregate_speed(rs, 256) for k, rs in by.items() if k in grid}
    assert {k: round(v, 2) for k, v in speed.items()} == {
        "threshold[tau=0.99]": 1.90, "entropy_bounded[gamma=0.005]": 1.71, "c3b[adj=0.0,beta=0.05]": 1.78,
        "c3b_cut[tau=0.98]": 1.73, "c3b_cut_strict[tau=0.95]": 1.50}
    assert all(len(rs) == 10 for rs in by.values()) and round(max(256 / r["n_forward"] for k in speed for r in by[k]), 1) == 3.2
