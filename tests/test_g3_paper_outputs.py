"""The paper's tables and macros of the full sweep, on made-up results."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g3_main_test as G
import g3_paper_outputs as O
import pick_knobs as K
from test_g3_main_test import _budget, EVERY, N, SPEED, law, make_cell


PUBLISHED = ["klass[eps_kl=0.015,fallback=1,history=2,tau=0.6]", "threshold[tau=0.9]"]


def result(gain=.1, speed=None, drop=(), humaneval=True, apart=False):
    """``apart``: also a conformal budget and the two published settings in every cell."""
    speed = speed or {**EVERY, **SPEED, "klass": (2.0, 4.1, 4.9)}
    cells = [make_cell(m, t, lambda *a: law(*a, gain=gain), seed=i, speed=speed)
             for i, (m, t) in enumerate(G.CELLS) if (m, t) not in drop]
    cells += [make_cell(m, "humaneval", law, speed=speed, n=164) for m in O.MODEL] if humaneval else []
    for c in cells:                                      # config names as the grids have them
        name = {k: k.replace("[", "[knob_x=").replace("]", ",y=2]") for k in c["keys"]}
        c["settings"] = {p: [name[k] for k in v] for p, v in c["settings"].items()}
        c["keys"] = [name[k] for k in c["keys"]]
        if apart:
            b = c["apart"] = _budget(c, 3.0, .8)
            b.update(keys=b["keys"] + PUBLISHED, published=PUBLISHED,
                     **{k: np.repeat(b[k], 3, 0) for k in ("nfe", "right", "after_end")})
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


def test_the_share_of_passes_after_the_answer_is_shown(tmp_path):
    """Deviation 37: in every row of the settings tables, and as macros for the three decoders the text names."""
    f = write(tmp_path, result())
    for t in O.TASK:
        rows = [x.split(" & ") for x in f[f"g3_settings_{t}.tex"].splitlines() if "\\texttt" in x]
        assert rows and all(len(x) == 7 and x[4] == "$0.25$" for x in rows)
    for k in ("DreamGsmAfterEndThresholdFour", "LladaMbppAfterEndTopKEight", "DreamMbppReportAfterEndCThreeBEight"):
        assert f"\\newcommand{{\\CThreeGThree{k}}}{{25}}" in f["macros_g3.tex"], k


def test_the_padding_table(tmp_path):
    """Percent, at exactly 4 and 8; top-k by its speed and not by its place; the interval of its slice."""
    r = result()
    for n in r["detail"]:
        for part in O.PART:
            if part in r["detail"][n]:
                r["detail"][n][part]["settings"]["topk_conf"][1]["after_end"] = .407
    d = r["detail"]["dream-7b-instruct/gsm8k"]["split1"]["c3b_minus"]["threshold"]["8"]["after_end"]
    d["c3b"]["value"], d["baseline"]["value"] = .123, .118
    d["difference"] = {"value": .005, "ci": [-.9, .9], "ci90": [-.0004, .011]}
    del r["detail"]["dream-7b-instruct/mbpp"]["full"]["c3b_minus"]["threshold"]["4"]["after_end"]      # not reached there
    f = write(tmp_path, r)
    full, half = f["g3_padding.tex"], f["g3_padding_split1.tex"]
    for tex, n in ((full, 6), (half, 4)):                                  # HumanEval has no halves
        columns_agree(tex)
        assert len(re.findall(r"^(?:LLaDA|Dream) \w+ & \$40\.7\$ & ", tex, re.M)) == n
    assert ("Dream GSM8K & $40.7$ & $25.0$ & $25.0$ & $0.0$ {\\scriptsize[$0.0$, $0.0$]} & $25.0$ & $12.3$ & $11.8$ & "
            "$0.5$ {\\scriptsize[$0.0$, $1.1$]} \\\\") in half and "90\\%" in half and "95\\%" in full
    assert "Dream MBPP & $40.7$ & --- & --- & --- & $25.0$ & $25.0$ & " in full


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


def test_the_shares_after_the_end_are_said_where_they_differ(tmp_path):
    from test_g3_main_test import padded
    splits = {t: {d: d % 2 for d in range(n)} for t, n in N.items()}
    for more in (0.0, .03):
        (tmp_path / str(more)).mkdir()
        r = G.analyse(padded(more), splits, 200)
        e = r["detail"]["dream-7b-instruct/mbpp"]["split1"]["c3b_minus"]["threshold"]["8"]["after_end"]
        e["difference"] = {"value": -.0004, "ci": [-.2, .3], "ci90": [-.123, .045]}
        f = write(tmp_path / str(more), r)["macros_g3.tex"]
        mac = dict(re.findall(r"\\newcommand\{\\CThreeGThree(\w+)\}\{(.*)\}", f))
        assert f.count("share of passes after the end") == (8 if more else 0)       # four cells, two speeds
        name = "DreamMbppReportAfterEnd"
        assert mac[name + "CThreeBEight"] == f"{100 * e['c3b']['value']:.0f}" and mac[name + "ThresholdEight"] == f"{100 * e['baseline']['value']:.0f}"
        got = [mac[name + "DiffEight" + x] for x in ("", "Lo", "Hi")]
        assert got == ["\\ensuremath{0.0}", "\\ensuremath{-12.3}", "\\ensuremath{4.5}"]       # 90% on the report half


def test_every_verdict_has_a_wording():
    src = (ROOT / "scripts" / "g3_main_test.py").read_text(encoding="utf-8")
    said = set(re.findall(r'"((?:no claim|not tested|no difference|gain not)[^"]*)"', src)) | {G.BETTER, G.WORSE}
    assert said == set(O.VERDICT)
    assert all(len(O.textwrap.wrap(v, 20)) <= 2 for v in O.VERDICT.values())        # the main table has two lines for it


def test_klass_fixed_knobs_are_left_out_only_at_their_values():
    """history=2 and fallback=1 are named in the caption; a setting that differs must still show it."""
    assert O.knobs("klass[eps_kl=0.0099,fallback=1,history=2,tau=0.7901]") == "eps\\_kl=0.0099, tau=0.7901"
    assert O.knobs("klass[eps_kl=0.1,fallback=2,history=2,tau=0.8]") == "eps\\_kl=0.1, fallback=2, tau=0.8"
    assert O.knobs("klass[eps_kl=0.1,fallback=1,history=3,tau=0.8]") == "eps\\_kl=0.1, history=3, tau=0.8"
    # not the same text, not hidden: another spelling, a longer number that starts like it
    assert O.knobs("klass[eps_kl=0.1,fallback=1.0,history=2,tau=0.8]") == "eps\\_kl=0.1, fallback=1.0, tau=0.8"
    assert O.knobs("klass[eps_kl=0.1,fallback=10,history=20,tau=0.8]") == "eps\\_kl=0.1, fallback=10, history=20, tau=0.8"
    # only KLASS has fixed knobs; a knob of the same name elsewhere is printed
    assert O.knobs("c3b[adj=8.0,beta=0.654,fallback=1,history=2]") == "adj=8.0, beta=0.654, fallback=1, history=2"
    assert O.knobs("topk_conf[history=2,k=4]") == "history=2, k=4"
    assert O.knobs("pc_sampler[alpha=10.0,k=4,lam=0.25]") == "alpha=10.0, k=4, lam=0.25"


def test_the_settings_tables_hide_klass_fixed_knobs_and_nothing_else(tmp_path):
    names = {"klass[knob_x=0,y=2]": "klass[eps_kl=0.0099,fallback=1,history=2,tau=0.7901]",
             "klass[knob_x=1,y=2]": "klass[eps_kl=0.1,fallback=2,history=2,tau=0.8]",
             "klass[knob_x=2,y=2]": "klass[eps_kl=0.3,fallback=1,history=3,tau=0.2]"}
    text = json.dumps(result())
    for old, new in names.items():                      # the name is a key of n_failed too
        text = text.replace(old, new)
    f = write(tmp_path, json.loads(text))
    want = {"eps\\_kl=0.0099, tau=0.7901", "eps\\_kl=0.1, fallback=2, tau=0.8", "eps\\_kl=0.3, history=3, tau=0.2"}
    for t in O.TASK:
        for end in ("", "_split1"):
            if f"g3_settings_{t}{end}.tex" not in f:
                continue
            tex = f[f"g3_settings_{t}{end}.tex"]
            rows = re.findall(r"^KLASS & \\texttt\{(.*?)\} &", tex, re.M)
            assert len(rows) == 3 * 2 and set(rows) == want          # 3 settings, 2 models
            assert "fallback=1" not in tex and "history=2" not in tex
            assert tex.count("\\texttt{knob\\_x=0, y=2}") == 8 * 2      # the other 8 decoders are as they were
            columns_agree(tex)


def test_the_real_grids_fit_the_setting_column_and_keep_klass_fixed_knobs():
    """Every config of the grids, as the tables print it.  The fixed knobs of KLASS are at the values the caption
    names, and no setting is longer than the width measured for the tables allows: with the longest setting of the grids
    (25 characters of \\texttt: Courier, 5.4 pt each at \\footnotesize) the widest tabular is 413 pt of the 455 pt; the
    limit of 30 characters keeps 15 pt of that.  A longer setting needs a new measurement (tectonic, the preamble of
    paper/main.tex, \\the\\wd of a box around the tabular)."""
    configs = K.exact_configs()
    for grid in ("g3_knobs.json", "g3_dev_grid.json"):
        configs += json.loads((ROOT / "prereg" / grid).read_text(encoding="utf-8"))["configs"]
    assert {c["policy"] for c in configs} >= {"klass", "c3b", "osdt", "pc_sampler", "threshold"}
    for c in configs:
        key = K.config_key(c)
        shown = O.knobs(key)
        if c["policy"] == "klass":
            assert (c["history"], c["fallback"]) == (2, 1) and "history" not in shown and "fallback" not in shown
        assert len(shown.replace("\\_", "_")) <= 30, key


def test_the_budgets_have_a_table_and_macros_of_their_own(tmp_path):
    cells = [make_cell(m, t, law, seed=i) for i, (m, t) in enumerate(G.CELLS)]
    for c in cells:
        c["apart"] = _budget(c, 3.0, .8)
        name = "c3b[adj=2.0,beta=0.26371937056605127]"                # as the calibration writes them
        c["apart"]["keys"] = [name]
        c["apart"]["levels"][1]["config"] = name
    r = G.analyse(cells, {t: {d: d % 2 for d in range(n)} for t, n in N.items()}, 200)
    f = write(tmp_path, r)
    full, half = f["g3_guaranteed.tex"], f["g3_guaranteed_split1.tex"]
    for tex, said in ((full, "no"), (half, "not exact")):
        columns_agree(tex)
        assert tex.count("$0.05$ & ---") == 4 and tex.count("\\texttt{adj=2, beta=0.264} & $3.00$ & $0.25$ &") == 4
        assert len(re.findall(rf"& 0 & {said} \\\\", tex)) == 4
        assert "Step risk" in tex and "Guarantee" not in tex        # the accuracies beside it have none
    mac = dict(re.findall(r"\\newcommand\{\\CThreeGThree(\w+)\}\{(.*)\}", f["macros_g3.tex"]))
    row = r["detail"]["dream-7b-instruct/mbpp"]["split1"]["at_budget"][1]
    assert mac["DreamMbppReportAtAlphaTenSpeed"] == "3.0"
    assert mac["DreamMbppReportAtAlphaTenAccCThreeB"] == f"{row['accuracy']['value']:.3f}"
    assert not any("AlphaFive" in k for k in mac)
    (tmp_path / "none").mkdir()
    assert not {"g3_guaranteed.tex", "g3_published.tex"} & set(write(tmp_path / "none", result()))


def test_the_published_settings_have_a_table_and_macros_of_their_own(tmp_path):
    cells = [make_cell(m, t, law, seed=i) for i, (m, t) in enumerate(G.CELLS)] + [make_cell(m, "humaneval", law, n=164) for m in O.MODEL]
    keys = ["klass[eps_kl=0.015,fallback=1,history=2,tau=0.6]", "threshold[tau=0.9]"]
    for c in cells:
        n = len(c["docs"])
        right = np.tile([1., 1., 1., 0.], n)[:n]
        c["apart"] = {"keys": keys, "nfe": np.array([[256 / 3.] * n, [256 / 2.5] * n]), "right": np.array([right, right]),
                      "after_end": np.array([[32 / 3.] * n, [0.] * n]),
                      "levels": [], "published": keys}
    splits = {t: {d: d % 2 for d in range(n)} for t, n in N.items()}
    r = G.analyse(cells, splits, 200)
    f = write(tmp_path, r)
    full, half = f["g3_published.tex"], f["g3_published_split1.tex"]
    for tex, n in ((full, 6), (half, 4)):                                  # HumanEval has no halves
        columns_agree(tex)
        assert tex.count("KLASS & 0.6 & 0.015 & $3.00$ & $0.12$ & ") == n == tex.count("Threshold & 0.9 & --- & $2.50$ & $0.00$ & ")
        assert len(re.findall(r"Threshold .*\]\} & --- & 0 ", tex)) == n         # not read off its own line
    assert "g3_guaranteed.tex" not in f
    mac = dict(re.findall(r"\\newcommand\{\\CThreeGThree(\w+)\}\{(.*)\}", f["macros_g3.tex"]))
    assert len(mac) == f["macros_g3.tex"].count("\\newcommand")
    k = r["detail"]["dream-7b-instruct/mbpp"]["split1"]["published"][0]
    assert mac["DreamMbppReportPublishedKlassSpeed"] == "3.0" and mac["DreamMbppReportPublishedKlassAcc"] == f"{k['accuracy']['value']:.3f}"
    assert mac["DreamMbppReportPublishedKlassAccThreshold"] == f"{k['threshold']['value']:.3f}"
    assert mac["LladaHumanEvalPublishedThresholdAccCThreeB"] and "LladaHumanEvalPublishedThresholdAccThreshold" not in mac
    r["detail"]["dream-7b-instruct/mbpp"]["full"]["published"][0]["config"] = keys[0].replace("history=2", "history=3")
    with pytest.raises(SystemExit, match="no column for"):
        write(tmp_path, r)
