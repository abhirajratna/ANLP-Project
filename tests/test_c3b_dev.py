"""Step 2 of deviation 32 with the cutoffs of 34 and 35: speeds first, then the choice of C3b's version."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import c3b_dev as D
import pick_knobs as K

N, GEN = 80, 256


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """run(name, configs, speed, right=..., docs=...) writes a run_t12 output directory."""
    docs = list(range(N))
    man = tmp_path / "split.json"
    man.write_text(json.dumps({str(d): 0 for d in docs}))
    (tmp_path / "split.meta.json").write_text(json.dumps({"task": "gsm8k-train"}))
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps({"task": "gsm8k-train", "doc_ids": docs}))
    monkeypatch.setattr(D, "DOC_IDS", ids)
    monkeypatch.setattr(D, "SPEED_N", 20)
    task = tmp_path / "task.jsonl"
    task.write_text("".join(json.dumps({"doc_id": d, "task": "gsm8k-train", "question": "q", "prompt": "q",
                                        "answer": "so #### 7"}) + "\n" for d in range(7473)))

    def run(name, configs, speed, right=lambda c, d: True, docs=docs, fail=(), limit=0, **over):
        out = tmp_path / name
        out.mkdir()
        meta = {"half": "fit", "task": "gsm8k-train", "model": "m", "prompt": {"format": "chat"}, "gen_length": GEN,
                "manifest": str(man), "doc_ids": docs, "configs": configs,
                "doc_ids_file_sha256": hashlib.sha256(ids.read_bytes()).hexdigest(),
                "limit": limit, "task_jsonl_sha256": hashlib.sha256(task.read_bytes()).hexdigest(),
                "configs_sha256": name, **over}
        (out / "t12.shard0of1.meta.json").write_text(json.dumps(meta))
        with open(out / "t12.shard0of1.jsonl", "w") as fh:
            for c in configs:
                for d in docs:
                    bad = (K.config_key(c), d) in fail
                    r = {"config": K.config_key(c), **c, "doc_id": d, "error": "oom" if bad else None,
                         "completion": None if bad else f"The answer is #### {7 if right(c, d) else 8}"}
                    if not bad:
                        r["n_forward"] = GEN / speed(c, d)
                    fh.write(json.dumps(r) + "\n")
        return out
    run.task = task
    return run


def _speed(c, d=0):
    """A known law; adj slows a variant down."""
    if c["policy"] == "topk_conf":
        return c["k"]
    if c["policy"] == "threshold":
        return 10 * (1 - c["tau"])
    if "tau" in c:
        return 10 * (1 - c["tau"]) ** (.5 if c["policy"] == "c3b_cut" else .7)
    return 5 * c["beta"] ** 0.5 / (1 + c["adj"]) ** 0.25


SMALL = json.loads((ROOT / "prereg" / "g3_dev_speed.json").read_text())["configs"]
SMALL_CUT = json.loads((ROOT / "prereg" / "g3_dev_speed_cut.json").read_text())["configs"]
BOTH = {"position_logistic": "plain", "position_logistic_strict": "strict"}


def _full(bench, speed=_speed, **kw):
    small = bench("small", SMALL, speed, docs=list(range(20)), limit=20)
    grid, _ = D.make_grid(small)
    return small, grid, bench("full", grid["configs"], speed, **kw)


def _cuts(bench, speed=_speed, name="cut", **kw):
    """The cutoffs' own speed run and its grid on every problem; they have one calibrator more."""
    small = bench(f"small-{name}", SMALL_CUT, speed, docs=list(range(20)), limit=20, calibrator_sha256_by_kind=BOTH)
    grid, _ = D.make_grid(small)
    return small, grid, bench(name, grid["configs"], speed, calibrator_sha256_by_kind=BOTH, **kw)


def test_the_cutoffs_get_a_grid_of_their_own(bench):
    small, grid, full = _cuts(bench)
    assert [D.variant(c) for c in grid["configs"]] == [v for v in D.CUTS for _ in D.TARGETS]
    assert [_speed(c) for c in grid["configs"]] == pytest.approx([4, 8, 4, 8], rel=.05)
    assert all(set(c) == {"policy", "tau"} for c in grid["configs"])
    assert grid["calibration"]["calibrator_sha256_by_kind"] == BOTH
    _, speeds = (redo := D.make_grid(small, [full]))
    assert redo[0]["configs"] == [] and len(speeds) == 4


def test_nothing_is_chosen_without_both_cutoffs(bench):
    _, _, full = _full(bench)
    with pytest.raises(SystemExit, match="c3b_cut adj=0 at 4.*c3b_cut_strict adj=0 at 8.*Nothing was scored"):
        D.choose([full], bench.task, 50)


@pytest.mark.parametrize("good,want", [((), ("c3b", 0.0)), (("c3b_cut",), ("c3b_cut", 0.0)),
                                       (("c3b_cut_strict",), ("c3b_cut_strict", 0.0)),
                                       (("c3b_cut", "c3b_cut_strict"), ("c3b_cut", 0.0))])
def test_a_clearly_better_cutoff_replaces_the_budget(bench, good, want):
    def right(c, d):
        return d % 2 == 0 or c["policy"] in good and d % 3 == 0
    _, _, full = _full(bench, right=right, calibrator_sha256_by_kind={"position_logistic": "plain"})
    res = D.choose([full, _cuts(bench, right=right)[2]], bench.task, 50)
    assert (res["chosen"]["policy"], res["chosen"]["adj"]) == want and res["chosen_by_deviation_32"] == 0.0
    assert len(res["rows"]) == 8 and res["calibrator_sha256_by_kind"] == BOTH
    assert all(bool(r["at_target"]) == r["policy"].startswith("c3b") for r in res["rows"])


@pytest.mark.parametrize("budget,plain,strict,want", [
    ((.60, .60, .60), .609, .609, ("c3b", 0.0)),             # less than a point
    ((.60, .60, .60), .610, .600, ("c3b_cut", 0.0)),
    ((.60, .60, .60), .605, .610, ("c3b_cut_strict", 0.0)),  # only the strict one is a point ahead
    ((.60, .60, .60), .611, .620, ("c3b_cut", 0.0)),         # both are: the plain one within a point
    ((.60, .60, .60), .611, .621, ("c3b_cut_strict", 0.0)),
    ((.60, .609, .62), .625, .60, ("c3b", 8.0)),             # against deviation 32's choice, not adj = 0
    ((.60, .609, .605), .612, .60, ("c3b_cut", 0.0))])       # and that choice is adj = 0 here, at .60
def test_the_rule_with_the_cutoffs(budget, plain, strict, want):
    assert D.pick_version({**dict(zip(D.BUDGET, budget)), **dict(zip(D.CUTS, (plain, strict)))}) == want


def test_runs_with_another_calibrator_of_one_kind_are_refused(bench):
    _, _, full = _full(bench, calibrator_sha256_by_kind={"position_logistic": "other"})
    cut = _cuts(bench)[2]
    for runs in ([full, cut], [cut, full]):
        with pytest.raises(SystemExit, match="the position_logistic calibrator"):
            D.read(runs)


def test_the_grid_holds_every_variant_at_both_speeds(bench):
    _, grid, _ = _full(bench)
    assert len(grid["configs"]) == 12 == len({K.config_key(c) for c in grid["configs"]})
    for v in D.VARIANTS:
        assert [_speed(c) for c in grid["configs"] if D.variant(c) == v] == pytest.approx([4, 8], rel=.05)


def test_a_variant_off_its_speed_blocks_the_choice_and_is_corrected(bench):
    """The other problems run adj = 2 faster than the first 20 do, by 20%."""
    def speed(c, d):
        return _speed(c) * (1.3 if D.variant(c) == ("c3b", 2.0) and d >= 20 else 1)
    small, _, full = _full(bench, speed)
    with pytest.raises(SystemExit, match="c3b adj=2 at 4.*Nothing was scored"):
        D.choose([full], bench.task, 50)
    redo, _ = D.make_grid(small, [full])
    assert [D.variant(c) for c in redo["configs"]] == [("c3b", 2.0)] * 2
    second = bench("redo", redo["configs"], speed)
    res = D.choose([full, second, _cuts(bench)[2]], bench.task, 50)
    got = next(r for r in res["rows"] if r["adj"] == 2.0)["by_speed"]
    assert [got[t]["tokens_per_step"] for t in ("4", "8")] == pytest.approx([4, 8], rel=.05)
    assert len(res["off_target"]) == 2


def test_the_choice_and_a_failed_problem_counts_as_wrong(bench):
    _, grid, _ = _full(bench)
    c = grid["configs"][4]
    assert D.variant(c) == ("c3b", 8.0)
    run = bench("scored", grid["configs"], _speed, right=lambda c, d: d % 2 == 0 or c.get("adj") == 8.0,
                fail={(K.config_key(c), d) for d in range(4)})
    res = D.choose([run, _cuts(bench, right=lambda c, d: d % 2 == 0)[2]], bench.task, 50)
    acc = {(r["policy"], r["adj"]): r for r in res["rows"]}
    assert res["chosen"] == {"policy": "c3b", "adj": 8.0} == res["chosen_raw"] and acc["c3b", 0.0]["accuracy"]["value"] == .5
    assert acc["c3b", 8.0]["by_speed"]["4"]["accuracy"]["value"] == pytest.approx(76 / 80)
    assert acc["c3b", 8.0]["by_speed"]["4"]["n_failed"] == 4 and acc["c3b", 8.0]["by_speed"]["8"]["n_failed"] == 0
    assert acc["c3b", 8.0]["minus_c3b_adj0"]["value"] == pytest.approx(.475)
    assert res["n_finished_by_every_setting"] == 76
    assert res["sweep"] == D.sweep_rule(res["chosen_minus_threshold"]) and set(res["chosen_minus_topk"]) == {"mean", "4", "8", "note"}
    ahead = res["chosen_minus_threshold"]                   # the version chosen, a failed problem wrong here too
    assert [ahead[t]["value"] for t in ("4", "8", "mean")] == pytest.approx([.45, .5, .475], abs=.005)
    assert all(ahead[t]["ci"][0] < ahead[t]["value"] < ahead[t]["ci"][1] for t in ("4", "8", "mean"))


def test_the_check_against_the_threshold_is_at_the_exact_speeds(bench):
    """Every setting lies on one line in log speed and the threshold runs 4% fast: no difference."""
    def speed(c, d):
        return _speed(c) * (1.04 if c["policy"] == "threshold" and len(docs) == N else 1)
    def right(c, d):
        return d < N * (1.25 - .25 * D.math.log2(speed(c, d)))
    docs = range(20)
    small, cut = bench("s", SMALL, speed, docs=list(docs), limit=20), _cuts(bench, right=right)[2]
    grid, _ = D.make_grid(small)
    docs = range(N)
    res = D.choose([bench("f", grid["configs"], speed, right=right), cut], bench.task, 50)
    rows = {r["policy"]: r["by_speed"]["4"] for r in res["rows"]}
    assert rows["threshold"]["tokens_per_step"] == pytest.approx(4.16, abs=.02)
    assert rows["threshold"]["minus_c3b_adj0"]["value"] == pytest.approx(-.0125)        # raw: one problem of 80
    assert abs(res["chosen_minus_threshold"]["4"]["value"]) < .005


def _diff(mean, four=None, eight=None):
    """(value, half-width) in points for the mean and, like it unless given, each speed."""
    def d(x):
        return {"value": x[0] / 100, "ci": [(x[0] - x[1]) / 100, (x[0] + x[1]) / 100]}
    return {"mean": d(mean), "4": d(four or mean), "8": d(eight or mean), "note": "not a number"}


@pytest.mark.parametrize("diff, want", [
    (_diff((1.0, 4)), "sweep"), (_diff((.999, 4)), "diagnose"), (_diff((3, 1)), "sweep"),   # the margin itself is enough
    (_diff((.9, .5)), "diagnose"),                                     # an interval above 0 does not replace the margin
    (_diff((0, 4)), "diagnose"), (_diff((-4, 4)), "diagnose"),         # an upper end of exactly 0 is not below it
    (_diff((-4.1, 4)), "stop"),
    (_diff((1.5, 2), four=(-3, 2.9)), "diagnose"), (_diff((1.5, 2), eight=(-3, 2.9)), "diagnose"),
    (_diff((1.5, 2), four=(-3, 3.1)), "sweep"),                        # one speed behind, but not clearly
    (_diff((-4.1, 4), eight=(3, 1)), "stop")])
def test_the_rule_for_starting_the_sweep(diff, want):
    assert D.sweep_rule(diff) == want


@pytest.mark.parametrize("acc,want", [((.60, .609, .605), 0.0), ((.60, .605, .611), 2.0), ((.60, .60, .62), 8.0),
                                      ((.60, .61, .59), 0.0)])
def test_the_smallest_adj_within_a_point_is_taken(acc, want):
    assert D.pick_adj(dict(zip(D.ADJ, acc))) == want


def test_a_part_of_the_problems_does_not_choose(bench):
    small = bench("small", SMALL, _speed, docs=list(range(20)), limit=20, calibrator_sha256_by_kind=BOTH)
    grid, _ = D.make_grid(small)
    part = bench("part", grid["configs"], _speed, docs=list(range(N - 1)))
    with pytest.raises(SystemExit, match="a shard is missing"):
        D.choose([part], bench.task, 50)
    with pytest.raises(SystemExit, match="--limit"):
        D.choose([small], bench.task, 50)
    other = bench("other", grid["configs"], _speed, calibrator_sha256_by_kind={"position_logistic": "z"})
    with pytest.raises(SystemExit, match="the position_logistic calibrator"):
        D.make_grid(small, [other])


def test_accuracies_are_moved_to_the_exact_speed_along_one_slope():
    """All six points lie on one line in log speed, so at the targets the variants are equal."""
    v = [("c3b", a) for a in D.ADJ]
    speeds = {(v[0], 4.): 3.8, (v[1], 4.): 4.0, (v[2], 4.): 4.2, (v[0], 8.): 7.6, (v[1], 8.): 8.0, (v[2], 8.): 8.4}
    acc = {s: .9 - .113 * D.math.log2(x) for s, x in speeds.items()}
    raw = {a: (acc[("c3b", a), 4.] + acc[("c3b", a), 8.]) / 2 for a in D.ADJ}
    fair, slope = D.to_target(acc, speeds)
    assert slope == pytest.approx(-.113) and raw[0.0] - raw[8.0] > .015
    assert [fair[u, 4.] for u in v] == pytest.approx([.9 - .226] * 3)
    assert [fair[u, 8.] for u in v] == pytest.approx([.9 - .339] * 3)


def test_a_failed_problem_leaves_every_settings_speed():
    r = {"a": {d: {"n_forward": 64, "policy": "topk_conf", "k": 4} for d in range(4)},
         "b": {d: {"n_forward": 64 if d else 640, "policy": "topk_conf", "k": 4} for d in range(4)}}
    for i in range(4, 40):
        r["a"][i] = r["b"][i] = r["b"][1]
    del r["a"][0]
    assert D.matched(r, range(40), GEN)[1] == {"a": 4, "b": 4}
    del r["a"][1], r["a"][2]
    with pytest.raises(SystemExit, match="only 37 of 40"):
        D.matched(r, range(40), GEN)


def test_a_calibrator_without_the_chosen_features_is_refused(tmp_path):
    def cal(feats):
        p = tmp_path / f"{len(feats)}.json"
        p.write_text(json.dumps({"calibrator": {"position_features": feats, "field_features": ["g"]}}))
        return p, {"task": "gsm8k-train", "model": "m",
                   "calibrator_sha256_by_kind": {"position_logistic": hashlib.sha256(p.read_bytes()).hexdigest()}}
    step1 = tmp_path / "s.json"
    step1.write_text(json.dumps({"task": "gsm8k-train", "model": "m", "chosen": "F1", "sets": {
        "F1": {"position_features": ["a", "b"], "field_features": ["g"]}}}))
    good, meta = cal(["a", "b"])
    D.check_features(meta, good, step1)
    with pytest.raises(SystemExit, match="for m on"):
        D.check_features({**meta, "model": "dream"}, good, step1)
    bad, meta_bad = cal(["a"])
    with pytest.raises(SystemExit, match="'b'"):
        D.check_features(meta_bad, bad, step1)
    with pytest.raises(SystemExit, match="not the C3b calibrator of the runs"):
        D.check_features(meta, bad, step1)
    with pytest.raises(SystemExit, match="of the runs .position_logistic_strict"):
        D.check_features(meta, good, step1, D.STRICT)


@pytest.mark.parametrize("limit", [0, 2])
def test_the_output_of_a_real_run_is_accepted(tmp_path, monkeypatch, limit):
    """run_t12.py's own main on the toy model, so the metadata read here is what it writes."""
    pytest.importorskip("torch")
    import c3.traces.models as M
    import run_t12
    from test_generate import ChatTok

    docs = [1, 3, 4, 6]
    task, man, ids, grid = (tmp_path / n for n in ("t.jsonl", "split.json", "ids.json", "grid.json"))
    task.write_text("".join(json.dumps({"doc_id": d, "task": "gsm8k-train", "question": f"q{d}", "prompt": f"q{d}",
                                        "answer": "so #### 7"}) + "\n" for d in range(7473)))
    man.write_text(json.dumps({str(d): 0 for d in range(7473)}))
    (tmp_path / "split.meta.json").write_text(json.dumps({"task": "gsm8k-train"}))
    ids.write_text(json.dumps({"task": "gsm8k-train", "doc_ids": docs}))
    grid.write_text(json.dumps([{"policy": "topk_conf", "k": 4}, {"policy": "threshold", "tau": .5}]))
    model = M.ToyDiffusionLM(noise_dispersion=.3)
    model.tokenizer = ChatTok()
    monkeypatch.setattr(M, "build_model", lambda *a, **k: model)
    monkeypatch.setattr(M, "set_deterministic", lambda seed: {})
    monkeypatch.setattr(D, "DOC_IDS", ids)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "run_t12.py", "--task", "gsm8k-train", "--task-jsonl", str(task), "--manifest", str(man), "--half", "fit",
        "--doc-ids", str(ids), "--configs", str(grid), "--gen-length", "32", "--device", "cpu", "--out-dir", str(out),
        *(["--limit", str(limit)] if limit else [])])
    assert run_t12.main() == 0
    want = docs[:limit or None]
    assert D.every_problem([out], limit or None) == want
    meta, recs = D.read([out])
    assert len(recs) == 2 and D.finished(recs, want) == set(want)
    assert all(D.speed(r, want, meta["gen_length"]) > 0 for r in recs.values())
    with pytest.raises(SystemExit, match="ran with --limit"):
        D.every_problem([out], None if limit else 2)


def test_an_unfinished_speed_run_and_another_problem_list_are_refused(bench):
    small = bench("small", SMALL, _speed, docs=list(range(20)), limit=20)
    log = small / "t12.shard0of1.jsonl"
    log.write_text("".join(log.read_text().splitlines(keepends=True)[:-3]))
    with pytest.raises(SystemExit, match="unfinished settings"):
        D.make_grid(small)
    with pytest.raises(SystemExit, match="not a run on the problems of ids.json"):
        D.make_grid(bench("fit", SMALL, _speed, docs=list(range(20)), limit=20, doc_ids_file_sha256="fit docs"))


@pytest.mark.parametrize("speeds, strict, grid", [("g3-dev-speed", False, "g3_dev_grid.json"),
                                                  ("g3-dev-speed-cut", True, "g3_dev_grid_cut.json")])
def test_the_committed_development_grids_come_from_the_committed_speeds(tmp_path, speeds, strict, grid):
    root = Path(__file__).resolve().parents[1]
    fit = "artifacts/c3/g3_llada-8b-instruct_fp16_{}-gsm8k-train.json"
    more = ["--strict", str(root / fit.format("c3bstrict"))] if strict else []
    D.main(["grid", str(root / "artifacts" / "t12" / speeds), "--calibrator", str(root / fit.format("c3b")), *more,
            "--features", str(root / "artifacts/c3/g3_feature_choice_llada-8b-instruct_gsm8k-train.json"),
            "--out", str(tmp_path / "grid.json")])
    assert json.loads((tmp_path / "grid.json").read_text()) == json.loads((root / "prereg" / grid).read_text())


# ---- deviation 39: the chosen version and the threshold on unused problems ----------------

@pytest.fixture
def fresh(bench, tmp_path, monkeypatch):
    """The bench with its problem list as the unused problems, and the committed grid."""
    monkeypatch.setattr(D, "CONFIRM_IDS", D.DOC_IDS)
    monkeypatch.setattr(D, "DOC_IDS", tmp_path / "none.json")           # must not be read
    grid = json.loads(D.CONFIRM_GRID.read_text())["configs"]
    at = {K.config_key(c): t for c, t in zip(grid, (4, 8, 4, 8))}
    return lambda name="c", off=1.0, configs=grid, **kw: bench(name, configs, lambda c, d: off * at[K.config_key(c)], **kw)


def test_the_unused_problems_are_the_drawn_ones_and_were_never_used():
    import numpy as np
    new, fit, dev = (json.loads((ROOT / "artifacts" / "c3" / f"g3_{k}_docs_gsm8k-train.json").read_text())
                     for k in ("confirm", "fit", "dev"))
    used = set(fit["doc_ids"]) | set(dev["doc_ids"])
    left = [i for i in range(7473) if i not in used]
    assert len(left) == new["of"] and not used & set(new["doc_ids"]) and len(set(new["doc_ids"])) == new["n"] == 1000
    assert new["doc_ids"] == sorted(np.random.default_rng(new["seed"]).choice(left, size=1000, replace=False).tolist())


def test_its_settings_are_those_of_the_development_runs():
    old = [c for g in ("", "_redo") for c in json.loads((ROOT / "prereg" / f"g3_dev_grid{g}.json").read_text())["configs"]]
    new = json.loads(D.CONFIRM_GRID.read_text())["configs"]
    assert [D.variant(c) for c in new] == [v for v in D.CONFIRM for _ in D.TARGETS] and all(c in old for c in new)


@pytest.mark.parametrize("good,rule,sweep", [("c3b", "sweep", "sweep"), ("threshold", "stop", "stop"), ("", "diagnose", "stop")])
def test_there_is_no_second_diagnose(fresh, good, rule, sweep):
    run = fresh(right=lambda c, d: d % 2 == 0 or (c["policy"] == good and d % 3 == 0))
    res = D.confirm([run], fresh_task(run), 200)
    assert (res["rule"], res["sweep"], res["n_docs"]) == (rule, sweep, N)
    gain = sum(d % 2 == 1 and d % 3 == 0 for d in range(N)) / N * {"c3b": 1, "threshold": -1, "": 0}[good]
    assert res["chosen_minus_threshold"]["mean"]["value"] == pytest.approx(gain)


def fresh_task(run):
    return run.parent / "task.jsonl"


def test_a_speed_up_to_10_percent_off_is_corrected_and_more_is_refused(fresh):
    def right(c, d):                              # both fall from all to half right between the two settings
        return c.get("beta") != 2.55 and c.get("tau") != .509 or d % 2 == 0
    res = D.confirm([(run := fresh("a", 1.08, right=right))], fresh_task(run), 50)
    assert res["accuracy_per_doubling"]["value"] == pytest.approx(-.5)
    assert all(r["at_target"] == pytest.approx(r["accuracy"]["value"] + .5 * 0.11103, abs=1e-4) for r in res["rows"])
    with pytest.raises(SystemExit, match="c3b at 4.*Nothing was scored"):
        D.confirm([(run := fresh("b", 1.12, right=right))], fresh_task(run), 50)


def test_other_settings_problems_or_a_missing_problem_are_refused(fresh):
    grid = json.loads(D.CONFIRM_GRID.read_text())["configs"]
    with pytest.raises(SystemExit, match="other settings than g3_confirm_grid.json"):
        D.confirm([(run := fresh("a", configs=grid[:3]))], fresh_task(run), 50)
    with pytest.raises(SystemExit, match="a shard is missing"):
        D.confirm([(run := fresh("b", docs=list(range(N - 1))))], fresh_task(run), 50)
    with pytest.raises(SystemExit, match="not a run on the problems of"):
        D.confirm([(run := fresh("c", doc_ids_file_sha256="dev"))], fresh_task(run), 50)
