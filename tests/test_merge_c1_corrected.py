"""The merged C1 root: the rerun must reproduce the published run, and nothing stale survives."""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import merge_c1_corrected as M  # noqa: E402

CORR = ["--own-form", "spline", "--calibrator-population", "eval", "--cal-boot", "50"]


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    t = tmp_path_factory.mktemp("merge")

    def run(out, *extra):
        subprocess.run([sys.executable, str(ROOT / "scripts/analyze_traces.py"), "--traces", "sim:context,n_docs=40",
                        "--split", "half", "--n-boot", "100", "--skip-regression", "--no-smooth-ece",
                        "--no-figures", "--out", str(out), *extra], check=True, capture_output=True, cwd=ROOT)
    run(t / "re/frozen/A")
    run(t / "re/corrected/A", *CORR)
    run(t / "re/corrected/A_knots5", *CORR, "--knots", "5")
    shutil.copytree(t / "re/frozen/A", t / "pub/c1/A")
    f = t / "pub/c1/A/results.json"
    pub = json.loads(f.read_text())
    pub["by_mask_kind"]["uniform"]["ece"]["ece"] = 0.777                  # the published, buggy value
    pub["by_mask_kind"]["decoder:topk_conf:k2"] = copy.deepcopy(pub["by_mask_kind"]["uniform"])
    f.write_text(json.dumps(pub))
    return t


def test_merge_takes_each_number_from_the_right_run(roots, tmp_path):
    M.main(["--published", str(roots / "pub"), "--rerun", str(roots / "re"), "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="not empty"):
        M.main(["--published", str(roots / "pub"), "--rerun", str(roots / "re"), "--out", str(tmp_path)])
    res = json.loads((tmp_path / "c1/A/results.json").read_text())
    corr = json.loads((roots / "re/corrected/A/results.json").read_text())["by_mask_kind"]["uniform"]
    r = res["by_mask_kind"]["uniform"]
    assert r["ece"]["ece"] != 0.777 and r["ece_frozen"]["ece"] == 0.777
    assert r["field_contrast"]["value"] == corr["field_contrast"]["value"]
    assert r["field_contrast"]["ci"] == corr["contrasts_two_stage"]["field"]["ci"] != corr["field_contrast"]["ci"]
    assert r["field_contrast"]["declared"] in (True, False)
    assert r["field_contrast_frozen"]["value"] != r["field_contrast"]["value"]
    c = r["contrasts_two_stage"]
    assert sum(c[k]["value"] for k in ("delta_own", "field", "residual")) == pytest.approx(r["contrast"]["value"])


def test_unrerun_arms_lose_the_stale_numbers(roots, tmp_path):
    M.main(["--published", str(roots / "pub"), "--rerun", str(roots / "re"), "--out", str(tmp_path)])
    other = json.loads((tmp_path / "c1/A/results.json").read_text())["by_mask_kind"]["decoder:topk_conf:k2"]
    assert not set(M.STALE) & set(other) and "contrast" in other
    tex = (tmp_path / "c1/A/macros.tex").read_text()
    assert "0.777" not in tex and "nan" not in tex
    assert "COneAECEUni}" in tex and "ECEDecTopkConfKTwo" not in tex and "ContrastDecTopkConfKTwo}" in tex
    assert (tmp_path / "c1/A_knots5/macros.tex").read_text().count("COneAKnotsFiveContrastUni}") == 1


@pytest.mark.parametrize("name,shift,refused", [
    ("contrast", 1e-7, True), ("field_contrast", 1e-5, True), ("field_contrast", 2e-7, False)])
def test_a_rerun_that_does_not_reproduce_the_published_run_is_refused(roots, tmp_path, name, shift, refused):
    """E1 must match to rounding; the frozen E2 to the logistic fit's stopping rule."""
    bad = tmp_path / "pub"
    shutil.copytree(roots / "pub", bad)
    f = bad / "c1/A/results.json"
    d = json.loads(f.read_text())
    d["by_mask_kind"]["uniform"][name]["ci"][1] += shift
    f.write_text(json.dumps(d))
    args = ["--published", str(bad), "--rerun", str(roots / "re"), "--out", str(tmp_path / "o")]
    if refused:
        with pytest.raises(SystemExit, match="not the published"):
            M.main(args)
    else:
        M.main(args)


def test_curse_comes_from_a_run_that_agrees(roots, tmp_path):
    later = tmp_path / "later/A"
    shutil.copytree(roots / "re/corrected/A", later)
    corr = roots / "re/corrected/A/results.json"
    had = json.loads(corr.read_text())
    without = copy.deepcopy(had)
    curse = without["by_mask_kind"]["uniform"]["contrasts_two_stage"].pop("curse")
    without["by_mask_kind"] = {k: without["by_mask_kind"]["uniform"] for k in M.PRIMARY}
    had["by_mask_kind"] = {k: had["by_mask_kind"]["uniform"] for k in M.PRIMARY}
    out = M.add_curse(copy.deepcopy(without), had, "A")
    assert out["by_mask_kind"]["uniform"]["contrasts_two_stage"]["curse"] == curse
    assert M.add_curse(without, None, "A") is without
    had["by_mask_kind"]["uniform"]["contrasts_two_stage"]["residual"]["value"] += 1e-4
    with pytest.raises(SystemExit, match="residual differs"):
        M.add_curse(without, had, "A")
