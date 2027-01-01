"""The paper's tables and macros of the full sweep, on made-up results."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g3_main_test as G
import g3_paper_outputs as O
from test_g3_main_test import EVERY, N, SPEED, law, make_cell


def result(gain=.1, speed=None, drop=(), humaneval=True):
    speed = speed or {**EVERY, **SPEED, "klass": (2.0, 4.1, 4.9)}
    cells = [make_cell(m, t, lambda *a: law(*a, gain=gain), seed=i, speed=speed)
             for i, (m, t) in enumerate(G.CELLS) if (m, t) not in drop]
    cells += [make_cell(m, "humaneval", law, speed=speed, n=164) for m in O.MODEL] if humaneval else []
    for c in cells:                                      # config names as the grids have them
        name = {k: k.replace("[", "[knob_x=").replace("]", ",y=2]") for k in c["keys"]}
        c["settings"] = {p: [name[k] for k in v] for p, v in c["settings"].items()}
        c["keys"] = [name[k] for k in c["keys"]]
    return G.analyse(cells, {t: {d: d % 2 for d in range(n)} for t, n in N.items()}, 200,
                     without={x: "the run was lost" for x in drop})


def write(tmp_path, r):
    (tmp_path / "r.json").write_text(json.dumps(r))
    assert O.main([str(tmp_path / "r.json"), "--out-dir", str(tmp_path / "o")]) == 0
    return {p.name: p.read_text(encoding="utf-8") for p in (tmp_path / "o").iterdir()}


def columns_agree(tex):
    """Every row fills exactly the columns that the tabular declares."""
    n = len(re.search(r"\\begin\{tabular\}\{(\w+)\}", tex)[1])
    for row in re.findall(r"^(.*) \\\\$", tex, re.M):
        spans = [int(x) for x in re.findall(r"\\multicolumn\{(\d+)\}", row)]
        assert row.count(" &") + 1 + sum(spans) - len(spans) == n, row


def test_a_gain_in_all_outputs(tmp_path):
    r = result()
    f = write(tmp_path, r)
    for name in f:
        assert "sha256" in f[name] and "nan" not in f[name].lower()
        if name != "macros_g3.tex":
            columns_agree(f[name])
    assert f["g3_main.tex"].count("C3b better") == 5
    mac = dict(re.findall(r"\\newcommand\{\\CThreeGThree(\w+)\}\{(.*)\}", f["macros_g3.tex"]))
    assert len(mac) == f["macros_g3.tex"].count("\\newcommand") and all(re.fullmatch("[A-Za-z]+", k) for k in mac)
    assert mac["MainDiff"] == f"\\ensuremath{{{r['main']['value']:.3f}}}" and mac["MainVerdict"] == "C3b better"
    assert mac["MainReportDiffLo"] == f"\\ensuremath{{{r['main']['split1']['ci90'][0]:.3f}}}"
    # KLASS cannot reach 8: no macro may pass its end setting off as a comparison at the target.
    assert "LladaGsmDiffKlassEight" not in mac and mac["LladaGsmKlassEightEndSpeed"] == "4.9"
    row = r["detail"]["llada-8b-instruct/gsm8k"]["full"]["c3b_minus"]["klass"]["8"]
    for who, k in (("CThreeB", "c3b"), ("Baseline", "baseline"), ("Threshold", "threshold")):
        assert mac[f"LladaGsmKlassEightEndAcc{who}"] == f"{row[k]['value']:.3f}"
    half = r["detail"]["llada-8b-instruct/gsm8k"]["split1"]
    x = half["c3b_minus"]["threshold"]["4"]
    assert mac["LladaGsmReportN"] == str(half["n"]) and mac["LladaGsmReportAccCThreeBFour"] == f"{x['c3b']['value']:.3f}"
    assert mac["LladaGsmReportDiffThresholdFourLo"] == f"\\ensuremath{{{x['difference']['ci90'][0]:.3f}}}"
    assert "HumanEvalReport" not in f["macros_g3.tex"]
    assert f" & {half['n']} & {O.num(x['c3b']['value'])} & {O.num(x['baseline']['value'])} & " in f["g3_main.tex"]
    for m in ("llada", "dream"):
        assert "$^\\ddagger$ (at 4.9)" in f[f"g3_baselines_{m}.tex"] and "HumanEval" in f[f"g3_baselines_{m}.tex"]
        assert "[90\\%]" in f[f"g3_baselines_{m}_split1.tex"] and "HumanEval" not in f[f"g3_baselines_{m}_split1.tex"]
    assert "HumanEval" not in f["g3_main.tex"] and "g3_settings_humaneval_split1.tex" not in f
    acc = half["settings"]["c3b"][0]["accuracy"]
    assert O.est(acc, "ci90") in f["g3_settings_gsm8k_split1.tex"]
    assert "may be written, naming KLASS at 4.9" in f["g3_main.tex"]
    assert all(f[f"g3_settings_{t}.tex"].count("\\texttt{knob\\_x=0, y=2}") == 9 * 2 for t in O.TASK)


def test_no_gain_claims_nothing(tmp_path):
    f = write(tmp_path, result(gain=0))
    assert "better" not in f["g3_main.tex"] and f["g3_main.tex"].count("not tested") == 4
    assert "may be written" not in f["g3_main.tex"]


def test_a_missing_cell_and_a_missing_baseline_are_said(tmp_path):
    speed = {p: v for p, v in {**EVERY, **SPEED}.items() if p != "osdt"}
    f = write(tmp_path, result(speed=speed, drop=(G.CELLS[0],), humaneval=False))
    assert "no claim (test not" in f["g3_main.tex"] and "better" not in f["g3_main.tex"]
    assert "the run was lost" in f["macros_g3.tex"] and "no run of osdt" in f["g3_main.tex"]
    assert "MainDiff" not in f["macros_g3.tex"]
    assert re.findall(r"^(.*) & .*not in the main test.* & no claim ", f["g3_main.tex"], re.M) == [O.label("/".join(G.CELLS[0]))]
    for name in ("g3_main.tex", "g3_baselines_llada.tex", "g3_baselines_dream.tex"):
        columns_agree(f[name])
    assert re.search(r"^OSDT( & ---){3} ", f["g3_baselines_dream.tex"], re.M)


def test_a_dropped_speed_is_a_dash_and_a_note(tmp_path):
    f = write(tmp_path, result(speed={**EVERY, **SPEED, "threshold": (1.9, 4.2, 5.0, 6.0)}))
    assert "only [4.0] tokens per step is used" in f["g3_main.tex"]
    columns_agree(f["g3_main.tex"])
    assert "AccThresholdEight" not in f["macros_g3.tex"]


def test_every_verdict_has_a_wording():
    src = (ROOT / "scripts" / "g3_main_test.py").read_text(encoding="utf-8")
    said = set(re.findall(r'"((?:no claim|not tested|no difference|gain not)[^"]*)"', src)) | {G.BETTER, G.WORSE}
    assert said == set(O.VERDICT)
    assert all(len(O.textwrap.wrap(v, 20)) <= 2 for v in O.VERDICT.values())        # the main table has two lines for it
