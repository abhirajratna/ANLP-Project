"""Sec. 6 and its appendix: every number and table they ask for is one that the G3 scripts write."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g3_budget_table as B
import g3_dev_outputs as D
import g3_fit_outputs as F
import g3_label_outputs as L
import g3_osdt_outputs as Q
import g3_paper_outputs as O
from test_g3_paper_outputs import result

SECTIONS = [ROOT / "paper" / "sections" / f for f in ("06_c3.tex", "appendix_c3.tex")]
PAPER = [ROOT / "paper" / "main.tex", *sorted((ROOT / "paper" / "sections").glob("*.tex"))]
C3 = ROOT / "artifacts" / "c3"


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """(macro names, files) of the six scripts: made-up results, the committed fits, budgets, labels, development run and OSDT speeds."""
    d = tmp_path_factory.mktemp("g3")
    (d / "r.json").write_text(json.dumps(result(apart=True)))
    O.main([str(d / "r.json"), "--out-dir", str(d / "o")])
    F.main([*map(str, sorted(C3.glob("g3_*_c3b-*-train.json"))), "--out-dir", str(d / "o")])
    B.main([*map(str, sorted(C3.glob("g3_budget_transfer_*-instruct_*.json"))), "--out-dir", str(d / "o")])
    L.main([*map(str, sorted(C3.glob("g3_safe_label_*-train.json"))), "--out-dir", str(d / "o")])
    D.main([str(ROOT / "artifacts" / "t12" / "g3-dev-choice"), "--out-dir", str(d / "o")])
    Q.main(["--speeds", str(ROOT / "artifacts" / "t12"), "--out-dir", str(d / "o")])
    text = "".join(p.read_text(encoding="utf-8") for p in (d / "o").glob("macros_*.tex"))
    names = re.findall(r"\\newcommand\{\\(CThreeGThree\w+)\}", text)
    assert len(names) == len(set(names)), "a macro has two sources"
    return set(names), {p.name for p in (d / "o").iterdir()}


def test_every_macro_exists(written):
    """Comments too: the wordings that wait for a result are in them."""
    used = set()
    for p in PAPER:
        for ci, name in re.findall(r"\\Cres(CI)?\{(CThreeGThree\w+)\}", p.read_text(encoding="utf-8")):
            used |= {name, name + "Lo", name + "Hi"} if ci else {name}
    assert len(used) >= 15 and not used - written[0]


def test_every_table_exists(written):
    text = "".join(p.read_text(encoding="utf-8") for p in SECTIONS)
    asked = {f + ".tex" for f in re.findall(r"^\s*\\CthreeTable\{(\w+)\}", text, re.M)}
    inputs = set(re.findall(r"artifacts/c3/g3/(macros_\w+\.tex)", (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")))
    assert "g3_main.tex" in asked and len(inputs) == 6 and not (asked | inputs) - written[1]


def test_the_features_named_in_the_appendix_are_the_chosen_ones():
    chosen = {tuple(p.stem.removeprefix("g3_feature_choice_").split("_")): json.loads(p.read_text(encoding="utf-8"))["chosen"]
              for p in C3.glob("g3_feature_choice_*-train.json")}
    assert chosen == {("llada-8b-instruct", "gsm8k-train"): "F2", ("llada-8b-instruct", "mbpp-train"): "F2",
                      ("dream-7b-instruct", "gsm8k-train"): "F2", ("dream-7b-instruct", "mbpp-train"): "F1"}


def test_c3a_is_the_better_calibrated_one_in_every_cell():
    """The appendix says so, and that what C3b gains is the order."""
    for _, d in map(F.read, C3.glob("g3_*_c3b-*-train.json")):
        assert d["dev_check"]["ece"]["c3a"]["value"] < d["dev_check"]["ece"]["c3b"]["value"] < d["dev_check"]["ece"]["raw"]["value"]
