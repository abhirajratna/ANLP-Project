"""The descriptions of deviation 39: passes rebuilt from commit_step, shares, and accuracy when answers are left out."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import c3b_dev_diagnostics as D

B = 4


def _logit(p):
    return [float(np.log(x / (1 - x))) for x in p]


def _rec(step, p, ids=None, stop=None, **kw):
    return {"config": "x", "doc_id": 0, "commit_step": step, "commit_ell": _logit(p), "stop_index": stop,
            "generated_ids": ids or list(range(len(step))), **kw}


def test_a_pass_is_rebuilt_from_the_steps():
    # block 1: {0, 1}, {3}, {2};  block 2: {4, 6, 7}, {5}
    t = D.commits(_rec([0, 0, 2, 1, 3, 4, 3, 3], [.9, .4, .3, .8, .9, .9, .4, .9]), B)
    assert t["pass_size"].tolist() == [2, 1, 1, 3, 1] and t["pass_open"].tolist() == [4, 2, 1, 4, 1]
    assert t["size"].tolist() == [2, 2, 1, 1, 3, 1, 3, 3]
    # the prompt is before token 0; token 1 only has a neighbour of its own pass; 3 has none yet; 4 follows block 1
    assert t["earlier"].tolist() == [True, False, True, False, True, True, False, False]
    assert t["same"].tolist() == [True, True, False, False, False, False, True, True]
    assert (t["pair_same"] & t["pair_block"]).tolist() == [True, False, False, False, False, False, True]


def test_only_the_answer_counts_but_a_pass_keeps_its_size():
    t = D.commits(_rec([0, 1, 0, 0, 2, 2, 2, 2], [.9] * 8, stop=1), B)
    assert t["p"].size == 2 and t["size"].tolist() == [3, 1] and t["pass_open"].tolist() == [4, 1]
    assert t["same"].tolist() == [False, False] and t["earlier"].tolist() == [True, True]


def test_a_pass_over_two_blocks_is_refused():
    with pytest.raises(SystemExit, match="commits in two blocks of 4"):
        D.commits(_rec([0, 1, 2, 3, 3, 4, 5, 6], [.9] * 8), B)


def test_leaving_out_answers_by_hand_and_by_resampling():
    conf, right = np.array([.9, .8, .7, .6, .5]), np.array([1, 0, 1, 1, 0])
    counts = np.random.default_rng(0).multinomial(5, [.2] * 5, size=40)
    got = D.selective(conf, right, counts, chunk=7)
    assert got["accuracy_at_0.8"][0] == pytest.approx(3 / 4) and got["accuracy_at_0.9"][0] == pytest.approx(3 / 5)
    assert got["aurc"][0] == pytest.approx(np.mean([0, 1 / 2, 1 / 3, 1 / 4, 2 / 5]))
    for c, acc, aurc in zip(counts, got["accuracy_at_0.8"][1], got["aurc"][1]):
        # a problem drawn twice stands for two answers of one confidence; they enter together
        w, wrong = c, 1 - right
        kept = np.cumsum(w)
        risk = np.array([(w * wrong)[:i + 1].sum() / max(kept[i], 1) for i in range(5)])
        assert acc == pytest.approx(1 - risk[np.flatnonzero(kept >= 4)[0]]) and aurc == pytest.approx((w * risk).sum() / 5)


def _run(tmp_path, n=40):
    """Two settings on n problems: `fast` commits whole blocks, every third time with a token below 0.5; `slow` one by one."""
    d = tmp_path / "run"
    d.mkdir()
    (d / "t12.shard0of1.meta.json").write_text(json.dumps({"block_length": B, "half": "fit", "model": "m", "task": "t", "run_id": "r"}))
    rows, ver = [], []
    for i in range(n):
        low = i % 3 == 0
        for c, step, p, ids in (("fast", [0] * 4 + [1] * 4, [.9] * 7 + [.4 if low else .8], [1, 2, 3, 4, 5, 5, 7, 8]),
                                ("slow", [3, 2, 1, 0, 4, 5, 6, 7], [.3] + [.9 - i / 1000] * 7, [1, 2, 3, 4, 5, 6, 7, 8])):
            rows.append({"config": c, "task": "t", "doc_id": i, "run_id": "r", "completion": f"{c}{i}", "error": None, "stop_index": None,
                         "commit_step": step, "commit_ell": _logit(p), "generated_ids": ids})
            ver.append({"run_id": "r", "task": "t", "config": c, "doc_id": i, "correct": c == "slow" or not low})
    rows.append({**rows[0], "doc_id": n, "error": "oom", "completion": None})
    ver.append({**ver[0], "doc_id": n, "correct": False})
    (d / "t12.shard0of1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    v, man = tmp_path / "v.jsonl", tmp_path / "split.json"
    v.write_text("".join(json.dumps(r) + "\n" for r in ver))
    man.write_text(json.dumps({str(i): i % 2 for i in range(n + 1)}))
    (tmp_path / "split.meta.json").write_text(json.dumps({"task": "t"}))
    return [str(d), "--verdicts", str(v), "--n-boot", "50"], man


def test_the_script_on_two_settings(tmp_path):
    args, man = _run(tmp_path)
    D.main([*args, "--half", "all", "--pair", "fast", "slow", "--out", str(tmp_path / "a.json")])
    r = json.loads((tmp_path / "a.json").read_text())
    fast, slow = r["configs"]["fast"], r["configs"]["slow"]
    assert (r["n_docs"], r["n_not_finished_by_all"], r["block_length"]) == (40, 1, B)
    assert fast["passes"]["size"] == {"4": 80} and fast["passes"]["one_or_two"]["value"] == 0
    assert slow["passes"]["size"] == {"1": 160} and slow["passes"]["one_or_two"]["value"] == 1
    assert fast["low"]["share"]["value"] == pytest.approx(14 / 320) and fast["low"]["n_answers_with"] == 14
    assert (fast["low"]["accuracy_with"]["value"], fast["low"]["accuracy_without"]["value"], fast["low"]["auroc_for_wrong"]["value"]) == (0, 1, 1)
    # slow is unsure once per answer, but alone in the pass: forced
    assert slow["low"]["accuracy_with"] is None and slow["low"]["accuracy_without"]["value"] == 1
    assert slow["low"]["share"]["value"] == 0 and slow["low"]["share_with_forced"]["value"] == pytest.approx(1 / 8)
    assert fast["neighbours"]["pairs_in_one_pass"]["value"] == 1 and fast["neighbours"]["same_token_among_them"] == pytest.approx(1 / 6)
    assert slow["neighbours"]["pairs_in_one_pass"]["value"] == 0 and slow["neighbours"]["same_token_among_them"] is None
    assert fast["anchors"]["unanchored"]["value"] == pytest.approx(6 / 8) and slow["anchors"]["unanchored"]["value"] == pytest.approx(1 / 8)
    assert fast["selective"]["raw"]["accuracy_at_0.8"]["value"] == pytest.approx(26 / 32)
    p, = r["pairs"]
    assert p["a_minus_b"]["unanchored"]["value"] == pytest.approx(5 / 8)
    assert {k: p["first_difference"][k]["n"] for k in D.OUTCOMES} == {"both_right": 26, "only_a": 0, "only_b": 14, "both_wrong": 0}
    assert p["first_difference"]["only_b"]["token_10_50_90"] == [5, 5, 5] and p["first_difference"]["only_b"]["share_in_first_block"] == 0
    D.main([*args, "--half", "report", "--manifest", str(man), "--config", "slow", "--out", str(tmp_path / "b.json")])
    b = json.loads((tmp_path / "b.json").read_text())
    assert b["n_docs"] == 20 and list(b["configs"]) == ["slow"] and b["pairs"] == []


@pytest.mark.parametrize("extra,msg", [
    (["--half", "report", "--config", "fast"], "--manifest goes with"), (["--half", "all"], "name the settings"),
    (["--half", "all", "--pair", "fast", "other"], "not in the records: \\['other'\\]")])
def test_a_call_that_is_not_clear_is_refused(tmp_path, extra, msg):
    args, _ = _run(tmp_path)
    with pytest.raises(SystemExit, match=msg):
        D.main([*args, *extra, "--out", str(tmp_path / "c.json")])
    (tmp_path / "old.json").write_text("{}")
    with pytest.raises(SystemExit, match="append-only"):
        D.main([*args, "--half", "all", "--config", "fast", "--out", str(tmp_path / "old.json")])
