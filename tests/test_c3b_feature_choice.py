"""Step 1 of deviation 32: which features C3b's final version uses."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import c3b_feature_choice as F
import fit_c3b_calibrator as fit
from c3.frame import hash_halves

UP, ZERO, DOWN = (.1, .2), (-.1, .1), (-.2, -.1)


@pytest.mark.parametrize("f0,f2,want", [(ZERO, ZERO, "F1"), (ZERO, UP, "F2"), (UP, UP, "F0"),
                                        (DOWN, DOWN, "F1"), (DOWN, UP, "F2")])
def test_the_rule_starts_from_the_block_features(f0, f2, want):
    assert F.choose({("F0", "F1"): f0, ("F2", "F1"): f2}) == want


def _toy(tmp_path, n_docs=40):
    pytest.importorskip("torch")
    from c3.traces.collect import CollectConfig, Document, collect
    from c3.traces.models import ToyDiffusionLM

    rng = np.random.default_rng(0)
    path = tmp_path / "t.parquet"
    collect(ToyDiffusionLM(noise_dispersion=0.6), [Document(d, rng.integers(0, 50, 20), dataset="gsm8k-train")
                               for d in range(n_docs)],
            CollectConfig(decoder_k=(2, 4), include_uniform=False, include_uniform_matched=False,
                          block_length=8), path)
    man = tmp_path / "split.json"
    man.write_text(json.dumps({str(d): 0 for d in range(n_docs)}))
    man.with_suffix(".meta.json").write_text(json.dumps({"task": "gsm8k-train"}))
    path.with_suffix(".meta.json").write_text(json.dumps(
        {"dataset": "gsm8k-train", "config": {"block_length": 8}}))
    return path, man


def test_the_script_never_uses_the_calibration_half(tmp_path):
    path, man = _toy(tmp_path)
    args = ["--traces", str(path), "--manifest", str(man), "--n-boot", "100", "--folds", "2",
            "--arms", "decoder:topk_conf:k2", "decoder:topk_conf:k4"]
    F.main([*args, "--out", str(tmp_path / "a.json")])
    a = json.loads((tmp_path / "a.json").read_text())
    half = hash_halves(np.arange(40), 2)
    assert a["n_docs"] == a["n_model_half"] == int((half == 0).sum()) and a["chosen"] in F.SETS
    df = pd.read_parquet(path)
    other = df["doc_id"].isin(np.flatnonzero(half == 1))
    df.loc[other, "agree"] = 1 - df.loc[other, "agree"]
    df.to_parquet(path, index=False)
    F.main([*args, "--out", str(tmp_path / "b.json")])
    b = json.loads((tmp_path / "b.json").read_text())
    assert a["comparisons"] == b["comparisons"] and a["log_loss"] == b["log_loss"]
    path.with_suffix(".meta.json").write_text(json.dumps({"dataset": "gsm8k", "config": {"block_length": 8}}))
    with pytest.raises(SystemExit, match="train split"):
        F.main([*args, "--out", str(tmp_path / "c.json")])


def test_a_trace_that_skips_steps_has_no_change_feature():
    df = pd.DataFrame({"doc_id": 0, "position": [5, 5, 5], "step": [0, 1, 2], "ell": [1., 2., 4.],
                       "delta_ell": [np.nan, 1., 2.], "top1": [7, 7, 8]})
    got = fit.change_on_traces(df.iloc[[2, 0, 1]])              # any row order
    assert got["delta_ell"].tolist() == [2., 0., 1.] and got["top1_changed"].tolist() == [1., 0., 0.]
    assert got["no_prev"].tolist() == [0., 1., 0.]
    with pytest.raises(SystemExit, match="skip decoder steps"):
        fit.change_on_traces(df.iloc[[0, 2]])


def test_block_progress_counts_blocks_of_the_canvas_not_of_the_answer():
    df = pd.DataFrame({"doc_id": 0, "state_id": 0, "position": [42, 43], "span_start": 10,
                       "span_len": 40, "ell": [1., 3.]})        # block 1; the answer ends 8 slots in
    got = fit.block_on_traces(df, np.array([True, True]), 32, 256)
    assert got["block_progress"].tolist() == [1 / 8] * 2 and got["block_mask_rate"].tolist() == [.25] * 2
    assert got["block_median_ell"].tolist() == [2., 2.]
