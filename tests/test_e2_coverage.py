"""scripts/e2_coverage.py: the summary against hand values, and a small run end to end."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import e2_coverage as C  # noqa: E402


def test_bias_and_coverage_by_hand():
    def row(value, exact, lo, hi):
        cell = {"value": value, "fixed": [value, value], "two_stage": [lo, hi]}
        return {"scenario": "context", "exact": exact, **{c: cell for c in C.CELLS}}
    s = C.summarise([row(0.03, 0.01, 0.0, 0.04), row(0.05, 0.03, 0.03, 0.06)], "context")
    assert s["truth"] == pytest.approx(0.02)                          # mean of the exact contrasts
    assert s["spline"]["bias"] == pytest.approx(0.02)
    assert s["spline"]["bias_se"] == pytest.approx(0.01)
    assert s["spline"]["coverage_two_stage"] == 0.5 and s["spline"]["coverage_fixed"] == 0.0


def test_small_run_null_world(tmp_path):
    out = tmp_path / "cov.json"
    args = ["--scenarios", "uniform", "--n-docs", "60", "--n-runs", "2", "--n-boot", "40", "--out", str(out)]
    C.main(args)
    r = json.loads(out.read_text())
    u = r["scenarios"]["uniform"]
    assert u["truth"] == 0.0 and len(r["runs"]) == 2 and "git_commit" in r["provenance"]
    assert abs(u["spline"]["bias"]) < abs(u["isotonic"]["bias"])      # what the shared form is for
    tex = out.with_suffix(".tex").read_text()
    assert "\\ETwoSimBiasCorrectedUniform" in tex and "\\ETwoSimCoverageCurseUniform" in tex
    lo, hi = r["runs"][0]["spline_curse"]["two_stage"]
    assert lo < r["runs"][0]["spline_curse"]["value"] < hi
    with pytest.raises(SystemExit, match="append-only"):
        C.main(args)


def test_tail_knots_run(tmp_path):
    out = tmp_path / "tail.json"
    C.main(["--scenarios", "context", "--forms", "spline", "spline_tail", "--n-docs", "60", "--n-runs", "2",
            "--n-boot", "40", "--out", str(out)])
    r = json.loads(out.read_text())["scenarios"]["context"]
    # the curse is E2 + Third, so its bias is the sum of theirs
    assert r["spline_curse"]["bias"] == pytest.approx(r["spline"]["bias"] + r["spline_third"]["bias"])
    tex = out.with_suffix(".tex").read_text()
    assert "\\ETwoSimBiasThirdContext" in tex and "ETwoSimBiasCorrected" not in tex and "ETwoSimRuns" not in tex
    with pytest.raises(SystemExit):
        C.main(["--forms", "spline_tail", "--out", str(tmp_path / "x.json")])
