"""The full sweep's main test (deviation 33): accuracy at an exact speed, C3b against the threshold."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g3_main_test as G

N = {"gsm8k": 400, "mbpp": 300}
EVERY = {p: (2.0, 4.0, 8.0) for p in G.BASELINES}
SPEED = {"c3b": (2.1, 3.8, 7.5, 10.4), "threshold": (1.9, 4.2, 8.4, 9.8), "topk_conf": (2.0, 4.0, 8.0)}


def make_cell(model, task, acc, speed=SPEED, seed=0, n=None):
    """``acc(policy, speed, docs)`` -> chance of a right answer.  One uniform per problem, shared by the decoders."""
    n = n or N[task]
    docs, rng = list(range(n)), np.random.default_rng([seed, len(task), len(model)])
    u, w = rng.random(n), rng.uniform(.8, 1.2, n)
    w /= w.mean()
    settings = {p: [f"{p}[{i}]" for i in range(len(v))] for p, v in speed.items()}
    nfe, right = [], []
    for p, v in speed.items():
        for x in v:
            nfe.append(256 / x * w)
            right.append((u < acc(p, x, np.array(docs))).astype(float))
    return {"model": model, "task": task, "docs": docs, "settings": settings, "keys": sum(settings.values(), []),
            "nfe": np.array(nfe), "right": np.array(right), "seconds": .18 * np.array(nfe),
            "after_end": .25 * np.array(nfe), "gen_length": 256, "inputs": {}}


def run(acc, n_boot=400, **kw):
    cells = [make_cell(m, t, acc, seed=i, **kw) for i, (m, t) in enumerate(G.CELLS)]
    return G.analyse(cells, {t: {d: d % 2 for d in range(n)} for t, n in N.items()}, n_boot)


def law(p, x, docs, gain=0.0):
    return .95 - .1 * math.log2(x) + (gain if p == "c3b" else 0) + 0 * docs


def test_a_different_speed_alone_is_no_difference_and_a_gain_is_found():
    """The settings of the two decoders sit up to 12% apart; on one law they must come out level."""
    r = run(law)
    assert r["main"]["value"] == pytest.approx(0, abs=.006) and r["main"]["verdict"] == "no difference detected"
    assert {c["verdict"] for c in r["cells"].values()} == {"not tested: no main claim"}
    r = run(lambda *a: law(*a, gain=.06))
    assert r["main"]["value"] == pytest.approx(.06, abs=.02) and r["main"]["verdict"] == "C3b is better"
    assert {c["verdict"] for c in r["cells"].values()} == {"C3b is better"}
    r = run(lambda *a: law(*a, gain=-.06))
    assert r["main"]["verdict"] == "C3b is worse" and r["cells"]["dream-7b-instruct/mbpp"]["verdict"] == "C3b is worse"


def test_a_gain_that_split_1_does_not_share_is_no_claim():
    """Split 1 has the same sign, but its own interval holds 0."""
    r = run(lambda p, x, d: law(p, x, d) + (p == "c3b") * np.where(d % 2 == 0, .1, .003))
    one = r["main"]["split1"]
    assert r["main"]["ci"][0] > 0 and one["value"] > 0 > one["ci90"][0]
    assert r["main"]["verdict"] == "gain not established on split == 1"
    assert {c["verdict"] for c in r["cells"].values()} == {"not tested: no main claim"}


def test_a_cell_needs_split_1_too():
    """One cell's gain is on split 0 only; the other three carry the main claim."""
    def acc(p, x, d):
        return law(p, x, d, .08)
    cells = [make_cell(m, t, acc, seed=i) for i, (m, t) in enumerate(G.CELLS)]
    only0 = lambda p, x, d: law(p, x, d) + (p == "c3b") * np.where(d % 2 == 0, .16, 0)
    cells[0] = make_cell(*G.CELLS[0], only0)
    r = G.analyse(cells, {t: {d: d % 2 for d in range(n)} for t, n in N.items()}, 400)
    assert r["main"]["verdict"] == G.BETTER
    got = [c["verdict"] for c in r["cells"].values()]
    assert got == ["gain not established on split == 1"] + [G.BETTER] * 3
    assert not r["cells"]["llada-8b-instruct/gsm8k"]["beats_every_baseline"]


def test_accuracy_is_read_on_the_line_in_log_speed():
    x, y = np.array([[8.0, 2.0, 4.0]]), np.array([[.4, .8, .7]])
    assert G.read_at(x, y, 4.0)[0] == pytest.approx(.7)
    assert G.read_at(x, y, 2 * 2 ** .5)[0] == pytest.approx(.75)
    assert G.read_at(x, y, 8.8)[0] == pytest.approx(.4 - .3 * math.log2(1.1))
    assert G.read_at(x, y, 1.9)[0] == pytest.approx(.8 + .1 * math.log2(2 / 1.9))


def test_how_far_a_line_reaches():
    assert G.reaches(np.array([2.0, 4.0, 7.3]), 4.0) and G.reaches(np.array([2.0, 4.0, 7.3]), 8.0)
    assert not G.reaches(np.array([2.0, 4.0, 7.1]), 8.0)
    assert not G.reaches(np.array([2.0, 7.4, 7.5]), 8.0)            # two equal speeds give no slope


def test_one_draw_equals_the_same_problems_written_out():
    """Weights in a draw = the drawn problems repeated, in the accuracies, the speeds and the line."""
    c = make_cell("llada-8b-instruct", "gsm8k", law, n=60)
    c["nfe"][2, 5] = np.nan
    c["right"][2, 5] = 0
    counts = np.random.default_rng(3).multinomial(60, np.full(60, 1 / 60), size=2)
    speed, acc = G.curves(c, counts, np.ones(60, bool))["c3b"]
    for b in (0, 1):
        idx = np.repeat(np.arange(60), counts[b])
        fin = idx[idx != 5]
        assert acc[b + 1] == pytest.approx(c["right"][:4, idx].mean(1))
        assert speed[b + 1] == pytest.approx(256 * len(fin) / c["nfe"][:4, fin].sum(1))


def test_a_baseline_that_cannot_reach_a_target_is_taken_at_its_end_setting():
    """Also when it saturates: two nearly equal speeds must not widen the interval (abhiraj)."""
    wide = {}
    for near in (4.0, 4.85):
        r = run(lambda *a: law(*a, gain=.1), speed={**EVERY, **SPEED, "klass": (2.0, near, 4.9)})
        cell = r["detail"]["llada-8b-instruct/gsm8k"]["full"]
        row = cell["c3b_minus"]["klass"]["8"]
        assert row["speed"] == pytest.approx(4.9, abs=.05) and not row["at_target"] and row["threshold"] is not None
        assert row["baseline"]["value"] == cell["settings"]["klass"][2]["accuracy"]["value"]
        assert r["cells"]["llada-8b-instruct/gsm8k"]["beats_every_baseline"]
        wide[near] = np.ptp(row["difference"]["ci"])
    assert wide[4.85] < 1.1 * wide[4.0]


def test_every_baseline_means_all_eight():
    for lost in ("osdt", "klass"):
        r = run(lambda *a: law(*a, gain=.1), speed={p: v for p, v in {**EVERY, **SPEED}.items() if p != lost})
        c = r["cells"]["llada-8b-instruct/gsm8k"]
        assert c["verdict"] == G.BETTER and not c["beats_every_baseline"] and c["baselines_missing"] == [lost]


def test_a_decoder_with_another_number_of_settings_is_refused():
    with pytest.raises(SystemExit, match="3 settings of threshold"):
        run(law, speed={**SPEED, "threshold": (1.9, 4.2, 8.4)})


def test_a_cell_that_fails_holm_has_no_claim():
    gain, flat = {"value": .02, "ci": [.001, .04], "ci90": [.004, .036]}, {"value": 0, "ci": [-.1, .1], "ci90": [-.1, .1]}
    assert G.verdict(gain, gain) == G.BETTER and G.verdict(gain, flat) == "gain not established on split == 1"
    assert G.verdict(gain, gain, holm=False) == "no claim: not significant after Holm"
    assert G.verdict(flat, gain) == "no difference detected"


def test_a_decoder_of_one_setting_is_read_there():
    r = run(lambda *a: law(*a, gain=.1), speed={**SPEED, "osdt": (3.1,)})["detail"]["dream-7b-instruct/mbpp"]["full"]
    rows = r["c3b_minus"]["osdt"]
    assert all(rows[t]["speed"] == pytest.approx(3.1) and not rows[t]["at_target"] for t in ("2", "4", "8"))


def _with_knobs(speeds, knob, **more):
    """A cell whose C3b and threshold have real knobs: log(speed) straight in log(beta) and logit(tau)."""
    cfg = {"c3b": [{"policy": "c3b", "beta": knob(x), "adj": 2.0} for x in speeds["c3b"]],
           "threshold": [{"policy": "threshold", "tau": G.K.expit(1 - math.log(x))} for x in speeds["threshold"]]}
    c = make_cell("llada-8b-instruct", "gsm8k", law, speed=speeds, n=50)
    c["settings"] = {p: [G.K.config_key(x) for x in v] for p, v in cfg.items()}
    c["keys"] = sum(c["settings"].values(), [])
    return {**c, "configs": dict(zip(c["keys"], sum(cfg.values(), []))), **more}


def test_the_extra_setting_is_aimed_at_10_or_2_from_speed_alone(tmp_path):
    base = tmp_path / "g.json"
    base.write_text(json.dumps({"task": "gsm8k-train", "calibration": {"model": "m"}}))
    beta = lambda x: .1 * x ** 2
    fine = {"c3b": (2, 4, 8, 10), "threshold": (2, 4, 8, 10)}
    assert G.extra_grid(_with_knobs(fine, beta), base) is None
    c = _with_knobs({**fine, "threshold": (2, 3.5, 6.0, 6.1)}, beta)
    c["right"][:] = np.nan                    # no answer is looked at
    g = G.extra_grid(c, base)
    assert [x["policy"] for x in g["configs"]] == ["threshold"] and g["extends"] == G.sha256_file(base)
    assert g["configs"][0]["tau"] == pytest.approx(G.K.expit(1 - math.log(10)), abs=1e-3)   # not from 6.0 and 6.1
    assert g["calibration"] == {"model": "m"}
    g = G.extra_grid(_with_knobs({**fine, "c3b": (5, 6, 8, 10)}, beta), base)
    assert g["configs"] == [{"policy": "c3b", "beta": pytest.approx(.4, rel=.02), "adj": 2.0}]


def test_a_missed_target_is_dropped_and_a_cell_without_any_stops_the_main_test():
    r = run(law, speed={**SPEED, "threshold": (1.9, 4.2, 5.0, 6.0)})
    assert r["cells"]["llada-8b-instruct/gsm8k"]["speeds"] == [4.0] and r["main"]["speeds"]["dream-7b-instruct/mbpp"] == [4.0]
    r = run(lambda *a: law(*a, gain=.2), speed={**SPEED, "threshold": (1.5, 1.8, 2.0, 2.2)})
    assert r["main"] is None and len(r["without"]) == 4 and not r["cells"]


def test_a_missing_cell_needs_a_reason_and_ends_every_claim():
    c = [make_cell(m, t, lambda *a: law(*a, gain=.2)) for m, t in G.CELLS[:3]]
    split = {t: {d: d % 2 for d in range(n)} for t, n in N.items()}
    with pytest.raises(SystemExit, match="needs each of"):
        G.analyse(c, split, 10)
    r = G.analyse(c, split, 100, {G.CELLS[3]: "lost"})
    assert r["main"] is None and r["without"] == {"dream-7b-instruct/mbpp": "lost"}
    assert {x["verdict"] for x in r["cells"].values()} == {"no claim: the main test was not made"}


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    """decode(grid, name) -> (run, verdicts) by run_t12.py's own main on the toy model and score_t12.py."""
    pytest.importorskip("torch")
    import c3.traces.models as M
    import run_t12
    import score_t12
    from test_generate import ChatTok

    task = tmp_path / "t.jsonl"
    task.write_text("".join(json.dumps({"doc_id": d, "task": "gsm8k", "question": f"q{d}", "prompt": f"q{d}",
                                        "answer": "so #### 7"}) + "\n" for d in range(1319)))
    model = M.ToyDiffusionLM(noise_dispersion=.3)

    class Tok(ChatTok):
        def __call__(self, text, truncation=False, max_length=None, **k):
            return {"input_ids": super().__call__(text)["input_ids"][:max_length]}

    model.tokenizer = Tok()
    monkeypatch.setattr(M, "build_model", lambda *a, **k: model)
    monkeypatch.setattr(M, "set_deterministic", lambda seed: {})
    select = run_t12.select_records
    monkeypatch.setattr(run_t12, "select_records", lambda r, *a, **k: select(r[:6], *a, **k))
    monkeypatch.setitem(G.SIZE, "gsm8k", 6)

    docs = tmp_path / "unigram.jsonl"          # slurm/t12.sbatch gives it to every run
    docs.write_text(json.dumps({"doc_id": "a", "text": "q1 q2 q3 " * 40}) + "\n")

    def decode(grid, name):
        for shard in ("0", "1"):
            monkeypatch.setattr(sys, "argv", ["run_t12.py", "--task", "gsm8k", "--task-jsonl", str(task), "--half", "all",
                                              "--configs", str(grid), "--gen-length", "32", "--device", "cpu",
                                              "--unigram-docs", str(docs),
                                              "--shard", shard, "--num-shards", "2", "--out-dir", str(tmp_path / name)])
            assert run_t12.main() == 0
        v = tmp_path / f"{name}.v.jsonl"
        score_t12.main([str(tmp_path / name), "--task-jsonl", str(task), "--out", str(tmp_path / f"{name}.s.json"),
                        "--per-record", str(v)])
        return tmp_path / name, v
    return decode


@pytest.fixture
def real(sweep, tmp_path):
    grid = tmp_path / "grid.json"
    cfgs = [{"policy": "topk_conf", "k": 4}, {"policy": "threshold", "tau": .5}, {"policy": "threshold", "tau": .2}]
    keys = [G.K.config_key(c) for c in cfgs]
    levels = [{"alpha": a, "beta": b, "config_key": k, "decision": "", "guarantee": g} for a, b, k, g in (
        (.05, None, None, None), (.1, .2, keys[2], G.B.SPLIT1), (.2, .3, keys[1], G.B.CONDITIONAL))]
    cfgs.append({"policy": "klass", "tau": .05, "eps_kl": 3., "history": 2, "fallback": 1})
    keys.append(G.K.config_key(cfgs[-1]))
    grid.write_text(json.dumps({"configs": cfgs, "picks": [], "speed_of_config": {keys[0]: 2, keys[1]: 2},
                                "published": {"task": "gsm8k", "configs": [keys[3], keys[1]]},
                                "crc_budgets": {"task": "gsm8k", "levels": levels}}))
    run_dir, v = sweep(grid, "run")
    return run_dir, grid, v, keys


def test_an_extra_setting_is_decoded_alone_and_joins_its_cell(sweep, tmp_path, monkeypatch):
    """Entropy-bounded stands in for a version of C3b, which needs a fitted calibrator."""
    monkeypatch.setattr(G.K, "C3B", ("c3b", "entropy_bounded"))
    grid, more = tmp_path / "grid.json", tmp_path / "more.json"
    cfgs = [{"policy": "entropy_bounded", "gamma": g} for g in (.5, 20.)] + [{"policy": "threshold", "tau": t} for t in (.9, .02)]
    cfgs += [{"policy": "pc_sampler", "k": 4, "lam": .25, "alpha": 10.}]
    grid.write_text(json.dumps({"configs": cfgs, "picks": [], "speed_of_config": {G.K.config_key(c): 1 for c in cfgs}}))
    run_dir, v = sweep(grid, "run")
    monkeypatch.setattr(G, "MAIN_SPEEDS", (40.0,))               # out of reach: a block has 32
    assert G.main(["--speeds", str(run_dir), str(grid), "--extra-grid", str(more)]) == 1
    new = json.loads(more.read_text())["configs"]
    assert [c["policy"] for c in new] == ["entropy_bounded", "threshold"]
    run2, v2 = sweep(more, "run2")
    cell, extra = G.load_cell(run_dir, grid, v), G.load_cell(run2, more, v2)
    assert [x["identity"]["pc_sampler_variant"] for x in (cell, extra)] == ["full", "position-only"]
    c = G.join(cell, extra)
    assert c["keys"] == cell["keys"] + extra["keys"] and c["nfe"].shape == (7, 6) and len(c["extra"]) == 2
    assert c["settings"]["threshold"] == cell["settings"]["threshold"] + [G.K.config_key(new[1])]
    assert c["settings"]["c3b"] == [G.K.config_key(x) for x in (*cfgs[:2], new[0])] and c["version"] == "entropy_bounded"
    with pytest.raises(SystemExit, match="version of C3b"):
        G.join(cell, {**extra, "version": "c3b"})
    with pytest.raises(SystemExit, match="allows one"):
        G.join(c, extra)
    with pytest.raises(SystemExit, match="not one of"):
        G.join(cell, {**extra, "extends": "another grid"})
    with pytest.raises(SystemExit, match="precision"):
        G.join(cell, {**extra, "identity": {**extra["identity"], "precision": "fp32x"}})


def test_one_version_of_c3b_in_the_sweep(real, monkeypatch):
    cells = [{**make_cell(m, t, law, seed=i), "version": "c3b_cut"} for i, (m, t) in enumerate(G.CELLS)]
    splits = {t: {d: d % 2 for d in range(n)} for t, n in N.items()}
    assert G.analyse(cells, splits, 50)["version"] == "c3b_cut"
    cells[2]["version"] = "c3b"
    with pytest.raises(SystemExit, match="the sweep runs one version"):
        G.analyse(cells, splits, 50)
    run_dir, grid, verdicts, _ = real
    monkeypatch.setattr(G.K, "C3B", ("topk_conf", "threshold"))
    with pytest.raises(SystemExit, match="holds C3b as"):
        G.load_cell(run_dir, grid, verdicts)


def test_passes_after_the_end_of_the_answer():
    """Deviation 37.  A pass counts if all it commits lies after the first end-of-text token."""
    step = [0, 2, 1, 1, 3, 3, 4, 5]                             # by position; pass 3 commits 4 and 5, pass 2 only 1
    share = lambda stop: G.passes_after_end({"stop_index": stop, "commit_step": step})
    assert [share(s) for s in (None, 7, 6, 5, 4, 3, 1, 0)] == [0, 0, 1, 2, 2, 3, 4, 5]
    cell = {"nfe": np.array([[6., 6., 4.], [3., np.nan, 2.]]), "after_end": np.array([[3., 6., 1.], [0., np.nan, 1.]])}
    assert G.share_after_end(cell, np.array([True, True, True])) == [.4, .2]      # the second problem failed once
    assert G.share_after_end(cell, np.array([True, True, False])) == [.5, 0]


def padded(more=0.0):
    """Cells in which the share after the end rises with log2 of the speed, the same way for every decoder, plus ``more`` for C3b."""
    out = [make_cell(m, t, law, seed=i) for i, (m, t) in enumerate(G.CELLS)]
    for c in out:
        rng, one = np.random.default_rng(len(c["model"])), np.ones(len(c["docs"]), bool)
        own = rng.uniform(.5, 1.5, len(one))                               # problems differ in how much they pad
        for i, k in enumerate(c["keys"]):
            x = 256 * len(one) / c["nfe"][i].sum()
            c["after_end"][i] = c["nfe"][i] * (.05 * math.log2(x) + more * (k[:3] == "c3b")) * own / (own * c["nfe"][i]).sum() * c["nfe"][i].sum()
    return out


def test_the_shares_after_the_end_are_compared_at_one_speed():
    """Deviation 37: the settings miss a target by up to 10%, and that alone moves the share."""
    splits = {t: {d: d % 2 for d in range(n)} for t, n in N.items()}
    cells = padded()
    at_settings = [G.share_after_end(cells[0], np.ones(400, bool))[cells[0]["keys"].index(f"{p}[2]")] for p in ("c3b", "threshold")]
    assert abs(at_settings[0] - at_settings[1]) > .004                      # the two settings aimed at 8 are not at one speed
    for more, differs in ((0.0, False), (.03, True)):
        r = G.analyse(padded(more), splits, 300)
        for n in r["detail"]:
            rows = r["detail"][n]["full"]["c3b_minus"]
            assert "after_end" not in rows["threshold"]["2"] and not any("after_end" in x for p in rows if p != "threshold" for x in rows[p].values())
            for t in ("4", "8"):
                e = rows["threshold"][t]["after_end"]
                assert e["baseline"]["value"] == pytest.approx(.05 * math.log2(float(t)), abs=1e-3)
                assert e["difference"]["value"] == pytest.approx(more, abs=1e-3)
                assert e["difference"]["value"] == pytest.approx(e["c3b"]["value"] - e["baseline"]["value"], abs=1e-9)
                lo, hi = e["difference"]["ci"]
                assert (lo > 0 or hi < 0) is differs and (not differs or hi - lo < .02), (n, t, e["difference"])
    c = cells[1]
    c["nfe"][3, 5] = np.nan                                                # a problem that one setting did not finish
    one = np.ones(len(c["docs"]), bool)
    d = G.end_draws(c, np.ones((1, len(one))), one, "threshold")
    want = dict(zip(c["keys"], G.share_after_end(c, one)))
    assert d.tolist() == [pytest.approx([want[k] for k in c["settings"]["threshold"]])] * 2


def test_a_real_run_is_read(real):
    run_dir, grid, verdicts, keys = real
    c = G.load_cell(run_dir, grid, verdicts)
    assert (c["model"], c["task"], c["docs"]) == ("llada-8b-instruct", "gsm8k", list(range(6)))
    assert c["keys"] == keys[:2]              # the third has no speed slot, like a conformal budget
    assert c["nfe"].shape == (2, 6) and (c["nfe"][0] == 8).all() and c["gen_length"] == 32
    rows = [json.loads(x) for p in sorted(Path(run_dir).glob("*.jsonl")) for x in p.read_text().splitlines()]
    want = {(r["config"], r["doc_id"]): G.passes_after_end(r) for r in rows}
    assert c["after_end"].tolist() == [[want[k, d] for d in range(6)] for k in keys[:2]]
    assert all(r["n_forward"] == len(set(r["commit_step"])) for r in rows)        # so the share is of all its passes
    v = [json.loads(x) for x in Path(verdicts).read_text().splitlines()]
    assert c["right"].sum() == sum(x["correct"] for x in v if x["config"] in keys[:2])
    b = c["apart"]
    assert b["keys"] == [keys[3], keys[2]] and b["published"] == [keys[3], keys[1]]        # keys[1] has a speed slot too
    assert b["right"].sum(1).tolist() == [sum(x["correct"] for x in v if x["config"] == k) for k in b["keys"]]
    nfe = {(r["config"], r["doc_id"]): r["n_forward"] for r in rows}
    assert b["nfe"].tolist() == [[nfe[k, d] for d in range(6)] for k in b["keys"]]
    assert b["after_end"].tolist() == [[want[k, d] for d in range(6)] for k in b["keys"]]
    assert [(r["config"], r["guarantee"]) for r in b["levels"]] == [
        (None, {"full": None, "split1": None}), (keys[2], {"full": None, "split1": G.B.SPLIT1}),
        (keys[1], {"full": G.B.CONDITIONAL, "split1": G.B.CONDITIONAL})]


def test_times_of_a_run_with_two_workers_are_not_reported(real):
    run_dir, grid, verdicts, _ = real
    c = G.load_cell(run_dir, grid, verdicts)
    assert np.isfinite(c["seconds"]).all()
    p = sorted(Path(run_dir).glob("*.meta.json"))[1]
    m = json.loads(p.read_text())
    m["starts"][0]["workers"] = 2
    p.write_text(json.dumps(m))
    d = G.load_cell(run_dir, grid, verdicts)
    assert np.isnan(d["seconds"]).all() and G.ms_per_pass(d, np.ones(6, bool)) == [None] * 2
    assert (d["nfe"] == c["nfe"]).all() and (d["right"] == c["right"]).all() and (d["after_end"] == c["after_end"]).all()


def test_a_setting_that_no_table_would_show_is_refused(real, sweep, tmp_path):
    _, grid, _, _ = real
    d = json.loads(grid.read_text())
    del d["crc_budgets"]
    grid.write_text(json.dumps(d))
    run_dir, v = sweep(grid, "other")
    with pytest.raises(SystemExit, match="tau=0.2.*no table would show"):
        G.load_cell(run_dir, grid, v)


def _budget(cell, x, acc, seed=5):
    """Two levels, one of them with a setting of ``x`` tokens per step that is right with chance ``acc``."""
    rng = np.random.default_rng(seed)
    right = (rng.random(len(cell["docs"])) < acc).astype(float)
    return {"keys": ["c3b[beta=.1]"], "published": [], "nfe": np.full((1, len(right)), 256 / x), "right": right[None],
            "after_end": np.full((1, len(right)), 64 / x),
            "levels": [{"alpha": .05, "config": None, "guarantee": {"full": None, "split1": None}},
                       {"alpha": .1, "config": "c3b[beta=.1]", "guarantee": {"full": None, "split1": G.B.SPLIT1}}]}


def test_a_budget_is_reported_apart_and_changes_nothing_else():
    def cells():
        return [make_cell(m, t, law, seed=i) for i, (m, t) in enumerate(G.CELLS)]
    splits = {t: {d: d % 2 for d in range(n)} for t, n in N.items()}
    plain, with_budget = cells(), cells()
    with_budget[0]["apart"] = _budget(with_budget[0], 3.0, .8)
    with_budget[1]["apart"] = _budget(with_budget[1], 1.2, .8)
    with_budget[1]["apart"]["nfe"][0, :9] = np.nan                       # its failures leave every other speed alone
    with_budget[1]["apart"]["right"][0, :9] = 0
    a, b = G.analyse(plain, splits, 200), G.analyse(with_budget, splits, 200)
    first, second = (b["detail"][n] for n in ("llada-8b-instruct/gsm8k", "llada-8b-instruct/mbpp"))
    none, row = first["full"]["at_budget"]
    assert none == {"alpha": .05, "config": None, "guarantee": None}
    assert row["tokens_per_step"] == pytest.approx(3) and row["guarantee"] is None
    assert first["split1"]["at_budget"][1]["guarantee"] == G.B.SPLIT1
    assert row["accuracy"]["value"] == with_budget[0]["apart"]["right"].mean() and row["after_end"] == pytest.approx(.25)
    c = with_budget[0]
    line = G.read_at(*G.curves(c, np.empty((0, 400)), np.ones(400, bool))["threshold"], 3.0)
    assert row["threshold"]["value"] == pytest.approx(line[0])
    slow = second["full"]["at_budget"][1]
    assert slow["threshold"] is None and slow["n_failed"] == 9            # the threshold's line does not reach 1.2
    for d in (a, b):
        for c in d["detail"].values():
            for s in ("full", "split1"):
                del c[s]["at_budget"]
                assert c[s].pop("published") == []
    assert a == b


def test_published_settings_are_read_off_both_lines_and_change_nothing_else():
    """Deviation 38."""
    def cells():
        return [make_cell(m, t, law, seed=i) for i, (m, t) in enumerate(G.CELLS)]
    splits = {t: {d: d % 2 for d in range(n)} for t, n in N.items()}
    plain, more = cells(), cells()
    klass, theirs = "klass[tau=.6]", "threshold[tau=.9]"
    n = len(more[0]["docs"])
    right = (np.random.default_rng(3).random((2, n)) < [[.7], [.75]]).astype(float)
    more[0]["apart"] = {"keys": [klass, theirs], "nfe": np.array([[256 / 3.] * n, [256 / 1.2] * n]), "right": right,
                        "after_end": np.array([[32 / 3.] * n, [0.] * n]),
                        "levels": [], "published": [klass, theirs]}
    own = more[1]["settings"]["threshold"][1]                             # one that is a setting of the sweep as well
    more[1]["apart"] = {"keys": [], "nfe": np.empty((0, N["mbpp"])), "right": np.empty((0, N["mbpp"])),
                        "after_end": np.empty((0, N["mbpp"])), "levels": [], "published": [own]}
    a, b = G.analyse(plain, splits, 200), G.analyse(more, splits, 200)
    d = b["detail"]["llada-8b-instruct/gsm8k"]
    k, t = d["full"]["published"]
    assert (k["config"], k["tokens_per_step"], k["n_failed"]) == (klass, pytest.approx(3), 0)
    assert (k["after_end"], t["after_end"]) == (pytest.approx(.125), 0)
    line = G.curves(more[0], np.empty((0, n)), np.ones(n, bool))
    for p in ("c3b", "threshold"):
        assert k[p]["value"] == pytest.approx(G.read_at(*line[p], 3.0)[0])
    assert k["accuracy"]["value"] == right[0].mean() and k["accuracy"]["ci"][0] < k["accuracy"]["value"] < k["accuracy"]["ci"][1]
    assert t["accuracy"]["value"] == right[1].mean() and t["threshold"] is None and t["c3b"] is None      # 1.2 is out of reach
    half = np.array([splits["gsm8k"][x] == 1 for x in more[0]["docs"]])
    assert d["split1"]["published"][0]["accuracy"]["value"] == pytest.approx(right[0, half].mean())
    full = b["detail"]["llada-8b-instruct/mbpp"]["full"]
    (o,), row = full["published"], next(x for x in full["settings"]["threshold"] if x["config"] == own)
    assert o["tokens_per_step"] == row["tokens_per_step"] and o["accuracy"] == row["accuracy"]
    assert o["threshold"] is None and o["c3b"]["value"] > 0                # its own line says nothing about it
    for r in (a, b):
        for c in r["detail"].values():
            for s in ("full", "split1"):
                del c[s]["published"]
    assert a == b


def test_the_published_settings_of_another_task_are_refused(real):
    run_dir, grid, verdicts, _ = real
    d = json.loads(grid.read_text())
    d["published"]["task"] = "mbpp"
    grid.write_text(json.dumps(d))
    sha = G.sha256_file(grid)
    for p in Path(run_dir).glob("*.meta.json"):
        p.write_text(json.dumps({**json.loads(p.read_text()), "configs_sha256": sha}))
    with pytest.raises(SystemExit, match="published settings for mbpp"):
        G.load_cell(run_dir, grid, verdicts)


def test_speeds_are_read_without_verdicts(real, capsys, monkeypatch):
    run_dir, grid, _, _ = real
    monkeypatch.setattr(G, "reaches", lambda v, t: True)
    assert G.main(["--speeds", str(run_dir), str(grid)]) == 0
    assert "topk_conf: 4.00 tokens per step" in capsys.readouterr().out
    monkeypatch.setattr(G, "reaches", lambda v, t: t != 8)
    assert G.main(["--speeds", str(run_dir), str(grid)]) == 1
    assert "does not reach [8.0]" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="goes alone"):
        G.main(["--speeds", str(run_dir), str(grid), "--out", "x"])


def test_an_incomplete_or_foreign_run_is_refused(real, tmp_path, monkeypatch):
    run_dir, grid, verdicts, _ = real
    other = tmp_path / "other.json"
    other.write_text(grid.read_text() + " ")
    with pytest.raises(SystemExit, match="is not the grid"):
        G.load_cell(run_dir, other, verdicts)
    short = tmp_path / "short.jsonl"
    short.write_text("".join(Path(verdicts).read_text().splitlines(keepends=True)[:-3]))
    with pytest.raises(SystemExit, match="no verdict for"):
        G.load_cell(run_dir, grid, short)
    log = next(Path(run_dir).glob("t12.shard1of2.jsonl"))
    log.write_text("".join(log.read_text().splitlines(keepends=True)[:-2]))
    with pytest.raises(SystemExit, match="records missing"):
        G.load_cell(run_dir, grid, verdicts)
    monkeypatch.setitem(G.SIZE, "gsm8k", 7)
    with pytest.raises(SystemExit, match="of 7 problems"):
        G.load_cell(run_dir, grid, verdicts)
