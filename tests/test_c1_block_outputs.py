"""The paper table and macros of the block-decoded C1 check (deviation 29)."""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import c1_block_outputs as O


def _e(v):
    return {"value": v, "ci": [v - .01, v + .01]}


def _cell(v):
    return {"block": {"E1": _e(v), "n_docs": 659, "n_states": 12345}, "span": {"E1": _e(v / 2)},
            "block_minus_span": _e(v / 2)}


def _result(half, sha="s", thin=()):
    fill = {f"{a}-{b}": _cell(.1 + i / 100) for i, (a, b) in enumerate(O.FILL)}
    fill.update({k: {"missing": "only 3 documents"} for k in thin})
    p = {"all": _cell(.2), "first_block": _cell(.3), "later_blocks": _cell(.05), "by_fill": fill, "decision": {}}
    k2, k8 = {"all": _cell(.21)}, {"all": _cell(.22)}
    if half == "report":
        for q, v in ((p, .02), (k2, .62), (k8, .82)):
            q["curse_block"] = {"spline": _e(v), "spline_tail": _e(v + .01)}
    return {"half": half, "inputs": {"model": O.EXPECT["model"], "traces_sha256": sha},
            "arms": {"k4": {"hi16": p, "hi32": {"all": _cell(.4), "first_block": _cell(.5),
                                                 "later_blocks": _cell(-.1)}}, "k2": {"hi16": k2}, "k8": {"hi16": k8}}}


def _run(tmp_path, fit, report):
    for n, r in (("fit", fit), ("report", report)):
        (tmp_path / f"{n}.json").write_text(json.dumps(r))
    O.main(["--fit", str(tmp_path / "fit.json"), "--report", str(tmp_path / "report.json"), "--out-tables", str(tmp_path)])
    m = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (tmp_path / "macros_c1_block.tex").read_text()))
    return (tmp_path / "c1_block.tex").read_text(), m


def test_every_cell_has_its_own_macros_and_the_table_shows_the_report_half(tmp_path):
    fit = _result("fit")
    fit["arms"]["k4"]["hi16"]["all"] = _cell(.777)
    tex, m = _run(tmp_path, fit, _result("report"))
    assert m["COneBlockBlock"] == "0.200" and m["COneBlockFitBlock"] == "0.777"
    assert m["COneBlockFirstBlock"] == "0.300" and m["COneBlockFirstSpan"] == "0.150"
    assert m["COneBlockFillSixteenBlock"] == "0.100" and m["COneBlockFillFullBlockLo"] == "0.130"
    assert m["COneBlockHiThirtyTwoFirstBlock"] == "0.500" and m["COneBlockHiThirtyTwoLaterBlock"] == "-0.100"
    assert m["COneBlockHiThirtyTwoBlock"] == "0.400" and m["COneBlockKTwoBlock"] == "0.210"
    assert m["COneBlockCurse"] == "0.020" and m["COneBlockCurseTailHi"] == "0.040" and "COneBlockFitCurse" not in m
    assert m["COneBlockStates"] == "12{,}345" and all(k.isalpha() for k in m)
    assert "0.200" in tex and "0.777" not in tex
    curse = [x.split(" & ") for x in tex.splitlines() if "curse" in x or "more knots" in x]
    assert [(x[0], x[3][1:6]) for x in curse] == [("4", "0.020"), ("4", "0.030"), ("2", "0.620"), ("2", "0.630"),
                                                 ("8", "0.820"), ("8", "0.830")]


def test_a_thin_cell_is_a_dash_without_macros(tmp_path):
    tex, m = _run(tmp_path, _result("fit"), _result("report", thin=["20-23"]))
    assert not [k for k in m if k.startswith("COneBlockFillTwentyB")] and "COneBlockFitFillTwentyBlock" in m
    row = next(x for x in tex.splitlines() if "20--23 left" in x)
    assert row.count(O.DASH) == 4


def test_halves_of_different_traces_or_swapped_files_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="different traces"):
        _run(tmp_path, _result("fit", "a"), _result("report", "b"))
    with pytest.raises(SystemExit, match="of the report half"):
        _run(tmp_path, _result("report"), _result("report"))
