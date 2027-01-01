"""The ranges the abstract and Sec. 6 quote (scripts/c3_text_macros.py)."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import c3_text_macros as T

MACROS = ROOT / "artifacts/c3/macros_c3.tex"
RISK = ROOT / "artifacts/c3/realised_risk_llada-8b-instruct_fp16_v2.json"


def test_the_committed_file_is_what_the_results_give(tmp_path):
    T.main(["--out", str(tmp_path / "m.tex")])
    assert (tmp_path / "m.tex").read_text() == (ROOT / "artifacts/c3/macros_c3_text.tex").read_text()


def test_the_ranges_in_the_abstract_exist():
    """Sec. 6 no longer quotes October's ranges; the abstract does until the full sweep replaces them."""
    have = T.read_macros(ROOT / "artifacts/c3/macros_c3_text.tex")
    used = set(re.findall(r"\\Cres\{(CThreeT\w+)\}", (ROOT / "paper/main.tex").read_text(encoding="utf-8")))
    assert len(have) == 11 and used <= set(have)


@pytest.mark.parametrize("name,value,claim", [
    ("GsmMatchedDiffMarginSpeedTwoLo", -.001, "beats every fixed-count"),
    ("MbppMatchedDiffTopKSpeedThree", -.01, "speeds 1 and 3 on MBPP"),
    ("MbppMatchedDiffTopKSpeedTwo", .05, "unpaired")])
def test_a_result_that_breaks_the_sentence_stops_it(name, value, claim):
    m = T.read_macros(MACROS)
    T.speed_ranges(m)
    m["CThreeTTwelve" + name] = value
    with pytest.raises(SystemExit, match=claim):
        T.speed_ranges(m)


def test_a_risk_above_alpha_stops_it():
    d = json.loads(RISK.read_text())
    d["tasks"]["mbpp"]["arms"]["k8"]["block32"]["rules"]["c3a"][0]["risk_unforced"]["value"] = .02
    with pytest.raises(SystemExit, match="less often than alpha"):
        T.risk_ranges(d)
