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
    res = {"documents": {t: {"n_fit": 3, "n_report": 4} for t in ("fineweb", "gsm8k")}, "by_mask_kind": {}}
    for i, mask in enumerate(F.MASKS):
        cells = {}
        for j, c in enumerate(F.CELLS):
            own, field, third = .01 * j, -.02 * i, .03
            cells[c] = {"delta_own": est(own), "field": est(field), "residual": est(third),
                        "E1": est(own + field + third), "E1_matched": est(.005 * j),
                        **{f"delta_{m}": est(.001 * m) for m in O.MS}}
        eff = {n: {q: est(sum(w * cells[c][q]["value"] for c, w in combo.items())) for q in cells["base_gsm8k"]}
               for n, combo in F.EFFECTS.items()}
        res["by_mask_kind"][mask] = {"cells": cells, "effects": eff, "contributing": {c: {"ece": .02} for c in cells}}
    p = tmp_path / "a.json"
    p.write_text(json.dumps(res))
    return p


def test_outputs(artifact, tmp_path):
    O.main(["--factorial", str(artifact), "--out-tables", str(tmp_path / "t"), "--out-figures", str(tmp_path / "f")])
    assert (tmp_path / "f/c1_main.pdf").stat().st_size > 5000
    tex = (tmp_path / "t/c1_factorial.tex").read_text()
    assert tex.count("dec. $k{=}4$") == len(F.EFFECTS) == len(O.EFFECT_NAME)
    assert "scripts/c1_factorial_outputs.py" in tex and "---" not in tex.split("\\midrule")[1]
    mac = (tmp_path / "t/macros_c1_factorial.tex").read_text()
    names = re.findall(r"\\newcommand\{\\(\w+)\}", mac)
    assert len(names) == len(set(names)) == 2 * (len(F.CELLS) + len(F.EFFECTS)) * len(O.QUANTITY) * 3 + 4
    assert all(n.isalpha() for n in names)                      # TeX control words take letters only
    assert "\\newcommand{\\COneFacTuningOnGsmEOneUni}{0.010}" in mac


def test_the_figure_shows_the_four_cells_of_the_design():
    assert {c for c, _ in O.GRID} == set(F.CELLS) - {"instruct_gsm8k_chat"}
    assert set(O.EFFECT_NAME) == set(F.EFFECTS)
