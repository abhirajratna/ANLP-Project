"""The 2x2's figure, table and macros come from the artifact alone, and are complete."""
import json
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import c1_factorial as F  # noqa: E402
import c1_factorial_outputs as O  # noqa: E402


@pytest.fixture
def artifact(tmp_path):
    est = lambda v: {"value": v, "ci": [v - .01, v + .01], "n_draws": 9}  # noqa: E731
    res = {"config": {"own_form": "spline"}, "inputs": {"x": 1}, "documents": {t: {"n_fit": 3, "n_report": 4} for t in ("fineweb", "gsm8k")}, "by_mask_kind": {}}
    for i, mask in enumerate(F.MASKS):
        cells = {}
        for j, c in enumerate(F.CELLS):
            own, field, third = .01 * j, -.02 * i, .03
            cells[c] = {"delta_own": est(own), "field": est(field), "residual": est(third), "curse": est(field + third),
                        "E1": est(own + field + third), "E1_matched": est(.005 * j),
                        **{f"delta_{m}": est(.001 * m) for m in O.MS}}
        eff = {n: {q: est(sum(w * cells[c][q]["value"] for c, w in combo.items())) for q in cells["base_gsm8k"]}
               for n, combo in F.EFFECTS.items()}
        res["by_mask_kind"][mask] = {"cells": cells, "effects": eff, "contributing": {c: {"ece": .02} for c in cells}}
    p, q = tmp_path / "a.json", tmp_path / "tail.json"
    p.write_text(json.dumps(res))
    fine = json.loads(p.read_text())
    fine["config"]["mask_rate_bands"] = F.FINE_BANDS
    for r in fine["by_mask_kind"].values():
        for group in ("cells", "effects"):
            for name, e in r[group].items():
                e.update({f"E1_rate_{lo}_{hi}": est(hi) for lo, hi in F.FINE_BANDS})
    # one effect whose interval no longer excludes 0, one whose sign flips
    fine["by_mask_kind"][F.MASKS[1]]["effects"]["confounded"]["E1_matched"] = {"value": .02, "ci": [-.01, .05]}
    fine["by_mask_kind"][F.MASKS[1]]["effects"]["text_in_base"]["E1_matched"] = est(-.02)
    (tmp_path / "fine.json").write_text(json.dumps(fine))
    two = {c: {m: {"n_exact": 7, "terms": {t: {"rms_over_width": .001 * (4 * i + j), "sd_ratio": 1 + .01 * (i - j)}
                                           for j, t in enumerate(("delta_own", "field", "residual", "curse"))}}
               for m in F.MASKS} for i, c in enumerate(c for c in F.CELLS if c != "base_gsm8k")}
    (tmp_path / "two.json").write_text(json.dumps({"cells": two}))
    res["config"]["own_form"] = "spline_tail"
    for r in res["by_mask_kind"].values():
        for group in ("cells", "effects"):
            for e in r[group].values():
                del e["field"], e["residual"]                # a tail run has neither
                e["curse"] = est(.777)
    q.write_text(json.dumps(res))
    row = lambda lo, hi, a, w: {"conf": [lo, hi], "all": {"acc": a}, "winners32": {"acc": w}}  # noqa: E731
    b = tmp_path / "binned.json"
    b.write_text(json.dumps({"inputs": {"x": 1}, "cells": {c: {
        "curse": est(-.2), "bands": [row(0, .3, .1, .2), row(.3, .5, .3, .2), row(.5, .7, .3, .5), row(.999, 1.0, .9, 1)]}
        for c in F.CELLS}}))
    return p, q


def run(artifact, tmp_path):
    return O.main(["--factorial", str(artifact[0]), "--tail", str(artifact[1]), "--binned", str(tmp_path / "binned.json"),
                   "--fine", str(tmp_path / "fine.json"), "--two-stage", str(tmp_path / "two.json"),
                   "--out-tables", str(tmp_path / "t"), "--out-figures", str(tmp_path / "f")])


def test_outputs(artifact, tmp_path):
    run(artifact, tmp_path)
    assert (tmp_path / "f/c1_factorial.pdf").stat().st_size > 5000
    tex = (tmp_path / "t/c1_factorial.tex").read_text()
    assert tex.count("dec. $k{=}4$") == len(F.EFFECTS) + len(F.CELLS)
    assert "scripts/c1_factorial_outputs.py" in tex and "---" not in tex.split("\\midrule")[1]
    mac = (tmp_path / "t/macros_c1_factorial.tex").read_text()
    names = re.findall(r"\\newcommand\{\\(\w+)\}", mac)
    assert len(names) == len(set(names)) == 2 * (len(F.CELLS) + len(F.EFFECTS)) * (len(O.QUANTITY) + 3 + 5) * 3 + 4 + 3 * len(F.CELLS) + 4 + 3 + 4
    assert all(n.isalpha() for n in names)                      # TeX control words take letters only
    assert "\\newcommand{\\COneFacTuningOnGsmEOneUni}{0.010}" in mac
    assert "\\newcommand{\\COneFacBaseGsmCurseDec}{0.010}" in mac and "\\newcommand{\\COneFacBaseGsmCurseTailDec}{0.777}" in mac
    for want in ("AccWinners}{50}", "AccAll}{30}", "BandsAbove}{1}", "Bands}{2}", "InstructFinewebCurse}{-0.200}"):
        assert "\\newcommand{\\COneFacBinned" + want in mac
    curse = (tmp_path / "t/c1_factorial_curse.tex").read_text()
    assert curse.count("$0.777$") == 2 * (len(F.EFFECTS) + len(F.CELLS)) and "---" not in curse.split("\\midrule")[1]
    for want in ("MaxErr}{1.5}", "SdMin}{0.970}", "SdMax}{1.030}", "Refits}{7}"):
        assert "\\newcommand{\\COneFacTwoStage" + want in mac
    bands = (tmp_path / "t/c1_factorial_bands.tex").read_text()
    assert bands.count("$0.900$") == 2 * (len(F.EFFECTS) + len(F.CELLS)) and "$(0.9,1]$" in bands
    assert "\\newcommand{\\COneFacFineTextInBaseTopDec}{1.000}" in mac
    assert "\\newcommand{\\COneFacFineTextInBaseMatchedDec}{-0.020}" in mac


def test_the_rule_of_deviation_27(artifact, tmp_path):
    run(artifact, tmp_path)
    mac = (tmp_path / "t/macros_c1_factorial.tex").read_text()
    n = len(F.EFFECTS)
    assert f"COneFacFineAgreeUni}}{{{n}}}" in mac and f"COneFacFineAgreeDec}}{{{n - 2}}}" in mac


def test_a_three_band_run_is_refused_as_the_four_band_one(artifact, tmp_path):
    fine = json.loads((tmp_path / "fine.json").read_text())
    fine["config"]["mask_rate_bands"] = F.BANDS
    (tmp_path / "fine.json").write_text(json.dumps(fine))
    with pytest.raises(SystemExit, match="fine-bands"):
        run(artifact, tmp_path)


@pytest.mark.parametrize("change", ["traces", "e1", "swapped"])
def test_two_runs_that_differ_in_more_than_the_knots_are_refused(artifact, tmp_path, change):
    main, tail = artifact
    t = json.loads(tail.read_text())
    if change == "traces":
        t["inputs"] = {"x": 2}
    if change == "e1":
        t["by_mask_kind"]["uniform"]["cells"]["base_gsm8k"]["E1"]["value"] += 1e-9
    tail.write_text(json.dumps(t))
    with pytest.raises(SystemExit):
        run((tail, main) if change == "swapped" else (main, tail), tmp_path)


def test_the_figure_shows_the_four_cells_of_the_design():
    assert {c for c, _ in O.GRID} == set(F.CELLS) - {"instruct_gsm8k_chat"}
    assert set(O.EFFECT_NAME) == set(F.EFFECTS) and set(O.CELL_NAME) == set(F.CELLS)
