"""The development run in the paper: the committed table and macros come from the committed results, and the text may say what it says."""
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g3_dev_outputs as O
from test_g3_paper_outputs import columns_agree

FOLDER = ROOT / "artifacts" / "t12" / "g3-dev-choice"


def test_committed_files_are_up_to_date(tmp_path):
    assert O.main([str(FOLDER), "--out-dir", str(tmp_path)]) == 0
    assert {p.name for p in tmp_path.iterdir()} == {"g3_dev.tex", "macros_g3_dev.tex"}
    for p in tmp_path.iterdir():
        assert p.read_bytes() == (ROOT / "artifacts" / "c3" / "g3" / p.name).read_bytes(), p.name


def test_the_table_has_every_variant_and_the_macros_those_of_deviation_39():
    r = O.read(FOLDER)
    tex = O.table(r)
    columns_agree(tex)
    assert sum(" & " in x and "$0." in x for x in tex.splitlines()) == 8 and tex.count("\\textbf") == 1
    m = dict(O.macros(r))
    text = (ROOT / "prereg" / "deviations.md").read_text(encoding="utf-8")
    for words, key in ((r"(-0\.1) \[(-2\.8), (2\.4)\] averaged", "MinusThreshold"), (r"(\+2\.5) \[(-0\.5), (5\.5)\] at 4 tokens", "MinusThresholdFour"),
                       (r"(-2\.8) \[(-7\.2), (1\.6)\] at 8", "MinusThresholdEight"), (r"Minus top-k: (\+13\.2) \[(10\.1), (16\.3)\]", "MinusTopK")):
        found = re.search(words, text)
        if found:                                                    # deviation 39 is merged
            assert [float(x) for x in found.groups()] == pytest.approx([100 * float(m[key + k]) for k in ("", "Lo", "Hi")], abs=.11)


def test_the_text_may_say_what_it_says():
    """Chosen: the budget without a neighbour cost.  Level with the threshold and short of the 0.010; ahead of top-k.  The whole
    answer's ECE and Brier score are better at 4 only, and leaving out a fifth of the answers gives no clear gain at either speed."""
    r = O.read(FOLDER)
    c, m = r["choice"], {k: float(v) for k, v in O.macros(r)}
    assert c["chosen"] == {"policy": "c3b", "adj": 0.0} and c["sweep"] == "diagnose" and m["MinusThreshold"] < .010
    for k in ("", "Four", "Eight"):
        assert m[f"MinusThreshold{k}Lo"] < 0 < m[f"MinusThreshold{k}Hi"] and m[f"MinusTopK{k}Lo"] > 0
    for k in ("OwnEce", "OwnBrier"):
        assert m[f"{k}FourHi"] < 0 and m[f"{k}EightLo"] < 0 < m[f"{k}EightHi"]
    for t in ("Four", "Eight"):
        assert m[f"KeepEighty{t}Lo"] < 0 < m[f"KeepEighty{t}Hi"]
    assert all(abs(s["tokens_per_step"] / float(t) - 1) <= .05 for x in c["rows"] for t, s in x["by_speed"].items())


def test_files_about_other_runs_are_refused(tmp_path):
    for f in O.FILES:
        shutil.copy(FOLDER / f, tmp_path)
    d = json.loads((tmp_path / "diagnostics.json").read_text(encoding="utf-8"))
    d["inputs"]["records"] = d["inputs"]["records"][:-1]
    (tmp_path / "diagnostics.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="not about the same runs"):
        O.read(tmp_path)
