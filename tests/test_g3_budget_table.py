"""The budget table says what the transfer check decided, on the committed checks."""
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g3_budget_table as B
from test_g3_paper_outputs import columns_agree

FILES = [ROOT / f"artifacts/c3/g3_budget_transfer_{m}_{t}.json" for m in B.MODEL for t in ("gsm8k", "mbpp")]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    out = tmp_path_factory.mktemp("o")
    assert B.main([*map(str, FILES), "--out-dir", str(out)]) == 0
    return {p.name: p.read_text(encoding="utf-8") for p in out.iterdir()}


def test_every_level_has_its_numbers_and_its_scope(made):
    tex = made["g3_budgets.tex"]
    columns_agree(tex)
    rows = iter(re.findall(r"^(\$0\.\d+\$ & .*) \\\\$", tex, re.M))
    for n in B.order(B.read(p)[0] for p in FILES):
        for x in next(d for k, d in map(B.read, FILES) if k == n)["levels"]:
            row, t, s = next(rows), x["train"], x["recalibrated_on_split0"]
            assert row.startswith(f"${x['alpha']:g}$ & ") and row.endswith(f" & {B.SCOPE[x['guarantee']]}")
            assert (f"{t['risk_on_split0']:.3f}" in row and f"{t['ci'][1]:.3f}" in row) == t["usable"]
            assert not s["usable"] or f"{s['beta_hat']:.3f}" in row and f"{s['risk']:.3f}" in row
            bold = re.findall(r"mathbf\{([\d.]+)\}", row)      # the budget in use, and only that
            assert bold == ([] if x["beta"] is None else [f"{x['beta']:.3f}"])
    assert next(rows, None) is None


def test_a_kept_budget_above_alpha_is_marked(made):
    marked = [r for r in made["g3_budgets.tex"].splitlines() if "dagger" in r]
    assert len(marked) == 1 and marked[0].startswith("$0.05$") and "0.051" in marked[0]
    for tex in made.values():                       # what the caption has to say
        notes = [x for x in tex.splitlines() if x.startswith("% NOTE")]
        assert sum("kept at alpha 0.05 " in x and "dream-7b-instruct/gsm8k" in x for x in notes) == 1
        assert [x.split()[2:6] for x in notes if "not exact" in x] == [
            ["llada-8b-instruct/gsm8k:", "recalibrated", "at", "alpha"]] * 2
        assert ["dream-7b-instruct/mbpp: at alpha 0.025" in x for x in notes if "shown but not used" in x] == [True]


def test_macros(made):
    mac = re.findall(r"\\newcommand\{\\CThreeGThreeBudget(\w+)\}\{(.*)\}", made["macros_g3_budgets.tex"])
    assert len(dict(mac)) == len(mac) and all(re.fullmatch("[A-Za-z]+", k) for k, _ in mac)
    mac = dict(mac)
    assert mac["LladaGsmAlphaFiveScope"] == "report half (not exact)" and mac["DreamMbppAlphaTwoHalfScope"] == "none"
    assert "DreamMbppAlphaTwoHalfTrainRisk" not in mac
    assert int(mac["Kept"]) + int(mac["Recalibrated"]) == int(mac["Checked"])


def test_refusals(tmp_path):
    d = json.loads(FILES[0].read_text())
    bad = tmp_path / "x.json"
    bad.write_text(json.dumps({**d, "adj": 2.0}))
    with pytest.raises(SystemExit, match="neighbour cost"):
        B.main([str(bad), str(FILES[1]), "--out-dir", str(tmp_path / "o")])
    shutil.copy(FILES[0], bad)
    with pytest.raises(SystemExit, match="two files"):
        B.main([str(bad), str(FILES[0]), "--out-dir", str(tmp_path / "o")])
    d["inputs"]["fit"]["sha256"] = "0" * 64
    bad.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="has changed"):
        B.main([str(bad), "--out-dir", str(tmp_path / "o")])


def test_with_a_cutoff_the_table_gives_tau(made, tmp_path):
    files = []
    for p in FILES:
        files.append(tmp_path / p.name)
        files[-1].write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "policy": "c3b_cut"}))
    # the same losses read as cutoffs: a grid value of 0.264 is tau = 0.736
    assert B.main([*map(str, files), "--out-dir", str(tmp_path / "o")]) == 0
    tex, mac = ((tmp_path / "o" / f).read_text(encoding="utf-8") for f in ("g3_budgets.tex", "macros_g3_budgets.tex"))
    columns_agree(tex)
    assert "$\\beta$" not in tex and tex.count("$\\tau$") == 2 and "0.736" in tex and "0.264" not in tex
    assert "TrainBeta" not in mac and "TrainTau" in mac and "TrainTau" not in made["macros_g3_budgets.tex"]
    with pytest.raises(SystemExit, match="different versions"):
        B.main([str(files[0]), str(FILES[1]), "--out-dir", str(tmp_path / "x")])
