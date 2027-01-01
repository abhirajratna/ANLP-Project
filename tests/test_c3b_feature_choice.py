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


def test_no_candidate_uses_the_canvas_position():
    assert not any("block_progress" in state for _, state in F.SETS.values())
    assert F.SETS["F1"][1] == ("block_median_ell", "block_mask_rate", "log_n_eligible")


def test_a_partial_trace_does_not_choose(tmp_path):
    path, man = _toy(tmp_path)
    df = pd.read_parquet(path)
    ids = np.arange(40)[hash_halves(np.arange(40), 2) == 0]
    df[df["doc_id"] != ids[3]].to_parquet(path, index=False)
    args = ["--traces", str(path), "--manifest", str(man), "--n-boot", "50", "--folds", "2",
            "--arms", "decoder:topk_conf:k2", "--out", str(tmp_path / "a.json")]
    with pytest.raises(SystemExit, match="lacks 1 of"):
        F.main(args)
    listed = tmp_path / "ids.json"                    # the collection never asked for that one
    listed.write_text(json.dumps({"task": "gsm8k-train", "doc_ids": [int(i) for i in range(40) if i != ids[3]]}))
    F.main([*args, "--doc-ids", str(listed)])
    assert json.loads((tmp_path / "a.json").read_text())["n_docs"] == ids.size - 1
    listed.write_text(json.dumps({"task": "gsm8k", "doc_ids": [0]}))
    with pytest.raises(SystemExit, match="not a list of"):
        F.main([*args[:-1], str(tmp_path / "b.json"), "--doc-ids", str(listed)])


def test_tied_tokens_do_not_look_like_a_changed_prediction():
    """The previous top token must come from the same tie-break as the current one."""
    torch = pytest.importorskip("torch")
    from c3.decode.loop import decode
    from c3.decode.policies import TopKConfidence

    class Tied:
        mask_token_id, input_device, name = 255, None, "tied"    # at 64 tokens torch hides it

        def logits(self, t):
            z = torch.full((1, t.shape[1], 256), -5.0)
            z[..., 10:40] = 5.0                       # thirty equal best tokens, the same at every step
            return z

    class Spy(TopKConfidence):
        needs_change, seen = True, []

        def select(self, stats, ctx):
            self.seen.append(np.asarray(stats["top1_changed"]))
            return super().select(stats, ctx)

    decode(Tied(), np.full(24, 255), Spy(2), block_length=8)
    assert np.concatenate(Spy.seen).sum() == 0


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


def test_the_fit_takes_the_chosen_features_and_no_others(tmp_path, monkeypatch):
    path, man = _toy(tmp_path)
    arms = ["--arms", "decoder:topk_conf:k2", "decoder:topk_conf:k4"]
    step1, out = tmp_path / "step1.json", tmp_path / "c3b.json"
    F.main(["--traces", str(path), "--manifest", str(man), "--n-boot", "50", "--folds", "2", *arms, "--out", str(step1)])
    d = json.loads(step1.read_text())

    def run(*more, traces=path, name=out):
        monkeypatch.setattr(sys, "argv", ["fit", "--traces", str(traces), "--manifest", str(man), "--block-length", "8",
                                          "--n-boot", "20", "--active-block-only", *arms, "--features", str(step1),
                                          "--out", str(name), *more])
        return fit.main()

    for pick in F.SETS:
        step1.write_text(json.dumps({**d, "chosen": pick}))
        name = tmp_path / f"{pick}.json"
        run(name=name)
        got = json.loads(name.read_text())
        want = F.SETS[pick]
        assert got["position_features"] + got["structural_features"] == [f for f in want[0] if f not in fit.STRUCTURAL_FEATURES] + \
            [f for f in want[0] if f in fit.STRUCTURAL_FEATURES]
        assert got["field_features"] == list(want[1])
        assert got["features_chosen_by"]["sha256"] == F.sha256_file(step1)
        import c3b_dev                                   # the development decodes accept it
        c3b_dev.check_features({"calibrator_sha256_by_kind": {"position_logistic": F.sha256_file(name)},
                                "model": d["model"], "task": d["task"]}, name, step1)
    with pytest.raises(SystemExit, match="do not give both"):
        run("--field-features", "mask_rate")
    with pytest.raises(SystemExit, match="another conformal seed"):
        run("--conformal-seed", "5")
    df = pd.read_parquet(path)
    df.iloc[:-1].to_parquet(path, index=False)
    with pytest.raises(SystemExit, match="other traces"):
        run()
    assert not out.exists()
