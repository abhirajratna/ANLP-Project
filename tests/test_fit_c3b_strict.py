"""The strict-label calibrator of deviation 35, from the fit to the decoder that uses it."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import c3b_feature_choice as F
import fit_c3b_calibrator as fit
import fit_c3b_strict as S
import run_t12
from c3.frame import hash_halves
from test_c3b_feature_choice import _toy

ARMS = ["--arms", "decoder:topk_conf:k2", "decoder:topk_conf:k4"]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Traces, feature choice and C3b as the two jobs before this one leave them."""
    tmp = tmp_path_factory.mktemp("strict")
    path, man = _toy(tmp)
    args = ["--traces", str(path), "--manifest", str(man)]
    F.main([*args, *ARMS, "--n-boot", "50", "--folds", "2", "--out", str(tmp / "step1.json")])
    argv, sys.argv = sys.argv, ["fit", *args, *ARMS, "--n-boot", "50", "--active-block-only", "--block-length", "8",
                                "--features", str(tmp / "step1.json"), "--out", str(tmp / "c3b.json")]
    try:
        assert fit.main() == 0
    finally:
        sys.argv = argv
    return tmp, [*args, "--features", str(tmp / "step1.json")]


def test_only_the_label_differs_from_c3b(made, monkeypatch):
    tmp, args = made
    seen = []
    real = S.both_labels
    monkeypatch.setattr(S, "both_labels", lambda t, a, docs, *r: seen.append(docs) or real(t, a, docs, *r))
    S.main([*args, "--c3b", str(tmp / "c3b.json"), "--out", str(tmp / "strict.json")])
    a, b = (json.loads((tmp / n).read_text()) for n in ("c3b.json", "strict.json"))
    assert set(seen[0]) == set(np.flatnonzero(hash_halves(np.arange(40), 2) == 0))     # never the calibration half
    assert b["label"] == "strict" and b["label_share"]["strict"] < b["label_share"]["plain"]
    assert b["plain"]["refit_max_difference"] < 1e-6
    for k in ("features", "knots", "center", "scale", "feature_ranges"):
        assert a["calibrator"][k] == b["calibrator"][k]
    assert a["calibrator"]["beta"] != b["calibrator"]["beta"] and "crc" not in b

    paths = [str(tmp / "c3b.json"), str(tmp / "strict.json")]
    for order in (paths, paths[::-1]):                # one run holds both, in any order
        cals = run_t12.load_calibrators(order)
        plain = run_t12.build_policy({"policy": "c3b_cut", "tau": .5}, cals)
        strict = run_t12.build_policy({"policy": "c3b_cut_strict", "tau": .5}, cals)
        assert plain.calibrator.beta.tolist() == a["calibrator"]["beta"]
        assert strict.calibrator.beta.tolist() == b["calibrator"]["beta"]
        assert run_t12.build_policy({"policy": "c3b", "beta": .5}, cals).calibrator is plain.calibrator
        assert set(run_t12.calibrator_meta(order, cals)["calibrator_sha256_by_kind"]) == {"position_logistic", run_t12.STRICT}
    run_t12.check_calibrators(paths, "gsm8k-train", "fit", block_length=8)
    with pytest.raises(SystemExit, match="fit_c3b_strict"):
        run_t12.build_policy({"policy": "c3b_cut_strict", "tau": .5}, run_t12.load_calibrators(paths[:1]))


def test_a_calibrator_it_cannot_reproduce_is_refused(made):
    tmp, args = made
    d = json.loads((tmp / "c3b.json").read_text())
    d["calibrator"]["intercept"] += .05
    (tmp / "moved.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="does not give"):
        S.main([*args, "--c3b", str(tmp / "moved.json"), "--out", str(tmp / "x.json")])
    d["traces"]["sha256"] = "other"
    (tmp / "moved.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="not the --traces file"):
        S.main([*args, "--c3b", str(tmp / "moved.json"), "--out", str(tmp / "x.json")])
    assert not (tmp / "x.json").exists()


def test_an_unknown_label_is_refused(made):
    tmp, _ = made
    d = json.loads((tmp / "c3b.json").read_text())
    (tmp / "odd.json").write_text(json.dumps({**d, "label": "strictt"}))
    with pytest.raises(SystemExit, match="unknown label"):
        run_t12.load_calibrators([str(tmp / "odd.json")])
