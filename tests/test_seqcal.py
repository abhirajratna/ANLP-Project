"""Sequence-level calibration of committed confidence (deviation 31)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import seq_calibration as S
from c3.seqcal import auroc, sequence_confidence, sequence_metrics
from c3.stats import doc_boot_counts


def _rec(ell, pi=None, stop=None, **kw):
    return {"config": "x", "doc_id": 0, "commit_ell": list(ell), "commit_pi": pi, "stop_index": stop, **kw}


def test_the_confidence_covers_the_answer_and_its_stop_token():
    p = np.array([.9, .8, .5, .1])
    ell = np.log(p / (1 - p))
    assert sequence_confidence(_rec(ell)) == pytest.approx(np.exp(np.log(p).mean()))
    assert sequence_confidence(_rec(ell, stop=1)) == pytest.approx(np.sqrt(.72))
    assert sequence_confidence(_rec(ell, stop=1), aggregate="mean") == pytest.approx(.85)
    assert sequence_confidence(_rec(ell, stop=0)) == pytest.approx(.9)


def test_own_is_pi_where_there_is_one_and_raw_never_reads_it():
    r = _rec([2., 2.], pi=[.6, .6])
    assert sequence_confidence(r, "own") == pytest.approx(.6)
    assert sequence_confidence(r, "raw") == pytest.approx(1 / (1 + np.exp(-2)))
    assert sequence_confidence(_rec([2., 2.]), "own") == sequence_confidence(r, "raw")
    with pytest.raises(ValueError, match="before they were logged"):
        sequence_confidence({"config": "x", "stop_index": None})


def test_auroc_and_its_resamples_equal_the_pairwise_definition():
    rng = np.random.default_rng(0)
    conf, y = np.round(rng.random(40), 1), rng.integers(0, 2, 40)      # many ties
    counts = doc_boot_counts(40, 30, label="t")

    def brute(idx):
        a, b = conf[idx][y[idx] == 1], conf[idx][y[idx] == 0]
        return ((a[:, None] > b) + .5 * (a[:, None] == b)).mean()
    assert auroc(conf, y)[0] == pytest.approx(brute(np.arange(40)))
    got = auroc(conf, y, counts, chunk=7)
    assert got == pytest.approx([brute(np.repeat(np.arange(40), c)) for c in counts])
    assert np.isnan(auroc(conf, np.ones(40))[0])


def test_the_metrics_recover_known_values():
    rng = np.random.default_rng(1)
    conf = rng.random(20_000)
    y = rng.random(20_000) < conf
    counts = doc_boot_counts(20_000, 20, label="t")
    m = sequence_metrics(conf, y, counts)
    assert m["ece"][0] < .02 and abs(m["gap"][0]) < .01
    assert m["brier"][0] == pytest.approx(1 / 6, abs=.01) and m["auroc"][0] == pytest.approx(5 / 6, abs=.01)
    over = sequence_metrics(np.full(100, .9), np.r_[np.ones(60), np.zeros(40)], doc_boot_counts(100, 20))
    assert over["gap"][0] == pytest.approx(.3) and over["auroc"][0] == .5     # overconfident is positive


def _run(tmp_path, n=60):
    """Two configurations; 'c3b' logs a pi.  Doc 7 failed under one of them."""
    d = tmp_path / "run"
    d.mkdir()
    rng = np.random.default_rng(2)
    recs, ver = [], []
    for doc in range(n):
        for cfg in ("a", "c3b"):
            ell = rng.normal(2, 1, 8).round(4).tolist()
            bad = doc == 7 and cfg == "a"
            r = {"config": cfg, "doc_id": doc, "task": "gsm8k", "run_id": "r1", "error": "x" if bad else None,
                 "completion": None if bad else "t"}
            if not bad:
                r.update(_rec(ell, pi=[.7] * 8 if cfg == "c3b" else None, config=cfg, doc_id=doc))
            recs.append(r)
            ver.append({"run_id": "r1", "task": "gsm8k", "config": cfg, "doc_id": doc,
                        "correct": bool(not bad and rng.random() < .6)})
    (d / "t12.shard0of1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (d / "t12.shard0of1.meta.json").write_text(json.dumps({"run_id": "r1", "half": "all"}))
    v, man = tmp_path / "v.jsonl", tmp_path / "split.json"
    v.write_text("".join(json.dumps(x) + "\n" for x in ver))
    man.write_text(json.dumps({str(i): i % 2 for i in range(n)}))
    man.with_suffix(".meta.json").write_text(json.dumps({"task": "gsm8k"}))
    return d, v, man, ver


def test_the_script_pairs_on_common_problems_and_keeps_to_its_half(tmp_path):
    d, v, man, ver = _run(tmp_path)
    args = [str(d), "--verdicts", str(v), "--n-boot", "200"]
    S.main([*args, "--half", "all", "--pair", "c3b", "a", "--out", str(tmp_path / "a.json")])
    r = json.loads((tmp_path / "a.json").read_text())
    assert r["n_docs"] == 59 and r["n_not_finished_by_all"] == 1
    acc = np.mean([x["correct"] for x in ver if x["config"] == "c3b" and x["doc_id"] != 7])
    c = r["configs"]
    assert c["c3b"]["own_geo"]["accuracy"]["value"] == pytest.approx(acc)
    assert c["c3b"]["own_geo"]["gap"]["value"] == pytest.approx(.7 - acc)
    assert c["a"]["own_geo"] == c["a"]["raw_geo"] and list(r["own_minus_raw"]) == ["c3b"]
    assert r["answers"]["a"]["auroc_of_length"]["value"] == .5       # every toy answer is as long
    assert r["answers"]["a"]["n_unstopped"] == 59 and r["answers"]["a"]["mean_tokens"] == 8
    (p,) = r["pairs"]
    assert p["raw_geo"]["brier"]["value"] == pytest.approx(
        c["c3b"]["raw_geo"]["brier"]["value"] - c["a"]["raw_geo"]["brier"]["value"])

    S.main([*args, "--half", "report", "--manifest", str(man), "--out", str(tmp_path / "b.json")])
    odd = [x["correct"] for x in ver if x["config"] == "c3b" and x["doc_id"] % 2 == 1 and x["doc_id"] != 7]
    b = json.loads((tmp_path / "b.json").read_text())
    assert b["n_docs"] == 29 and b["configs"]["c3b"]["raw_geo"]["accuracy"]["value"] == pytest.approx(np.mean(odd))

    for extra, msg in ((["--half", "report"], "needs --manifest"), (["--half", "all", "--pair", "a", "z"], "not in the"),
                       (["--half", "all"], "append-only")):
        out = tmp_path / ("a.json" if msg == "append-only" else "c.json")
        with pytest.raises(SystemExit, match=msg):
            S.main([*args, *extra, "--out", str(out)])
    v.write_text("\n".join(v.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(SystemExit, match="no verdict"):
        S.main([*args, "--half", "all", "--out", str(tmp_path / "c.json")])
