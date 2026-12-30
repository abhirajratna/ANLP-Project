"""The mask-rate table and macros say what the result files hold."""
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import c1_mask_rate_outputs as O  # noqa: E402

RES = ROOT / "artifacts/c1/mask_rate"


def run(res, tmp_path):
    O.main(["--results", str(res), "--out-tables", str(tmp_path)])
    mac = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", (tmp_path / "macros_c1_mask_rate.tex").read_text()))
    return (tmp_path / "c1_mask_rate.tex").read_text(), mac


def test_table_and_macros(tmp_path):
    tex, mac = run(RES, tmp_path)
    assert all(n.isalpha() for n in mac) and len(mac) == 16
    assert tex.count("dec. $k{=}4$") == len(O.ARMS) == 10
    top = [json.loads((RES / f"{a}_report.json").read_text())["by_mask_kind"]["decoder:topk_conf:k4"][-1]["E1"]["value"]
           for a in ("LladaInstructGsm", "LladaInstructMbpp", "DreamInstructGsm", "DreamInstructMbpp")]
    assert (mac["COneRateInstructTopMin"], mac["COneRateInstructTopMax"]) == (f"{min(top):.3f}", f"{max(top):.3f}")
    # what the text says: the instruct arms' growth sits above 0.9 in both halves, the base arms' does not
    assert float(mac["COneRateInstructTopMin"]) > 3 * float(mac["COneRateInstructBelowMax"])
    assert float(mac["COneRateInstructTopFitMin"]) > 3 * float(mac["COneRateInstructBelowFitMax"])
    assert float(mac["COneRateBaseMin"]) > 0
    assert (mac["COneRateInstructTopShareMin"], mac["COneRateInstructTopShareMax"]) == ("90", "156")
    assert (mac["COneRateInstructTopShareFitMin"], mac["COneRateInstructTopShareFitMax"]) == ("88", "126")


def test_a_file_of_another_half_is_refused(tmp_path):
    bad = tmp_path / "r"
    shutil.copytree(RES, bad)
    shutil.copy(RES / "Mdlm_fit.json", bad / "Mdlm_report.json")
    with pytest.raises(SystemExit, match="holds Mdlm, fit"):
        run(bad, tmp_path / "t")
