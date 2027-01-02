"""C3b's fits in the paper: the committed table and macros are the fits' own numbers."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g3_fit_outputs as F
from test_g3_paper_outputs import columns_agree

FITS = sorted((ROOT / "artifacts" / "c3").glob("g3_*_c3b-*-train.json"))


def test_committed_files_are_up_to_date(tmp_path):
    assert len(FITS) == 4
    assert F.main([*map(str, FITS), "--out-dir", str(tmp_path)]) == 0
    for p in tmp_path.iterdir():
        assert p.read_bytes() == (ROOT / "artifacts" / "c3" / "g3" / p.name).read_bytes(), p.name


def test_numbers_are_the_fits_own(tmp_path):
    F.main([*map(str, FITS), "--out-dir", str(tmp_path)])
    tex = (tmp_path / "g3_fit.tex").read_text(encoding="utf-8")
    columns_agree(tex)
    mac = dict(re.findall(r"\\newcommand\{\\CThreeGThreeFit(\w+)\}\{(.*)\}", (tmp_path / "macros_g3_fit.tex").read_text()))
    d = json.loads((ROOT / "artifacts/c3/g3_dream-7b-instruct_fp16_c3b-mbpp-train.json").read_text())
    acc, row = d["dev_check"]["commit_accuracy"], next(r for r in tex.splitlines() if r.startswith("Dream MBPP"))
    for x in (acc["ell"]["top1"], acc["c3b"]["top1"], acc["ell"]["top4"], acc["c3b"]["top4"], d["dev_check"]["ece"]["c3a"]["value"]):
        assert f"${x:.3f}$" in row
    gain = acc["c3b"]["top1"] - acc["ell"]["top1"]
    assert float(mac["DreamMbppGain"]) == pytest.approx(gain, abs=6e-4)
    assert float(mac["FirstGainPtsMax"]) == pytest.approx(100 * gain, abs=.06)     # the largest of the four
    assert int(mac["DreamMbppModelDocs"]) + int(mac["DreamMbppBudgetDocs"]) == int(mac["DreamMbppDocs"]) == 459


def test_the_text_may_say_all_four_cells():
    """Sec. 6 says that C3b's first token is right more often in every cell."""
    mac = dict(F.macros(dict(map(F.read, FITS))))
    assert mac["CellsGain"] == mac["Cells"] == "4"


def test_other_files_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="not a C3b fit"):
        F.read(next((ROOT / "artifacts" / "c3").glob("g3_*_c3a-gsm8k-train.json")))
    with pytest.raises(SystemExit, match="two files"):
        F.main([str(FITS[0]), str(FITS[0]), "--out-dir", str(tmp_path)])
