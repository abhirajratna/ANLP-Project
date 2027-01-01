"""The speed figure of the full sweep, on made-up results: what is drawn is what the main test holds."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g3_main_test as G
import g3_speed_figure as S
from test_g3_paper_outputs import result


def drawn(ax, color):
    return [line.get_xydata().tolist() for line in ax.lines if line.get_color() == color and len(line.get_xdata()) > 1]


@pytest.mark.parametrize("part,panels", [("full", 6), ("split1", 4)])
def test_every_setting_is_drawn_where_it_ran(part, panels):
    r = result()
    fig = S.figure(r, part)
    assert len(fig.axes) == panels
    for ax in fig.axes:
        name = next(n for n in r["detail"] if ax.get_title(loc="left").startswith(S.label(n) + " "))
        d = r["detail"][name][part]
        assert f"{d['n']:,}" in ax.get_title(loc="left")
        for p, (color, _) in S.STYLE.items():
            want = sorted([x["tokens_per_step"], x["accuracy"]["value"]] for x in d["settings"][p])
            assert want in drawn(ax, color)
        assert len(drawn(ax, S.F.AXIS)) == len(G.BASELINES) - 1
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["C3b", "Threshold", "other baselines"]


def test_a_missing_cell_says_so_and_the_files_are_written(tmp_path):
    (tmp_path / "r.json").write_text(json.dumps(result(drop=(G.CELLS[0],), humaneval=False)))
    assert S.main([str(tmp_path / "r.json"), "--out-dir", str(tmp_path / "o")]) == 0
    assert {p.name for p in (tmp_path / "o").iterdir()} == {f"g3_speed{h}.{e}" for h in ("", "_split1") for e in ("pdf", "png")}
    fig = S.figure(json.loads((tmp_path / "r.json").read_text()), "full")
    assert sum("not run" in [t.get_text() for t in ax.texts] for ax in fig.axes) == 1
