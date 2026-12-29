"""The 2x2: paired within a text, independent across texts, effects add up."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import c1_factorial as F  # noqa: E402

from c3.sim.positions import simulate_positions  # noqa: E402


@pytest.fixture(scope="module")
def result():
    import pandas as pd

    def frame(scenario, seed):
        parts = []
        for i, mask in enumerate(F.MASKS):
            d = simulate_positions(scenario, n_docs=30, states_per_doc=2, n_positions=64, seed=seed + i)
            d = d[0] if isinstance(d, tuple) else d
            parts.append(d.assign(arm=mask))
        return pd.concat(parts, ignore_index=True)
    fw, gs = frame("context", 0), frame("uniform", 10)
    frames = {"base_fineweb": fw, "instruct_fineweb": fw, "base_gsm8k": gs,
              "instruct_gsm8k": gs[gs.doc_id != 5], "instruct_gsm8k_chat": gs}
    half = {t: {d: d % 2 for d in range(30)} for t in ("fineweb", "gsm8k")}
    return F.analyse(frames, {c: t for c, (_, t) in F.CELLS.items()}, half, n_boot=200, cal_boot=60)


def test_identical_checkpoints_have_exactly_no_tuning_effect(result):
    for r in result["by_mask_kind"].values():
        for eff in ("tuning_on_fineweb", "tuning_on_gsm8k", "tuning_main", "interaction", "chat_format"):
            for q, e in r["effects"][eff].items():
                assert abs(e["value"]) < 1e-12 and max(map(abs, e["ci"])) < 1e-12, (eff, q)


def test_text_effect_has_both_texts_noise(result):
    r = result["by_mask_kind"]["uniform"]
    width = lambda e: e["ci"][1] - e["ci"][0]  # noqa: E731
    text = r["effects"]["text_in_base"]["E1"]
    a, b = r["cells"]["base_gsm8k"]["E1"], r["cells"]["base_fineweb"]["E1"]
    assert text["value"] == pytest.approx(a["value"] - b["value"])
    assert width(text) > 0.9 * max(width(a), width(b))


def test_a_document_missing_from_one_cell_is_dropped_from_its_text(result):
    assert result["documents"]["gsm8k"]["dropped"] == [5]
    assert result["documents"]["fineweb"]["dropped"] == []


def test_parts_sum_to_e1(result):
    for r in result["by_mask_kind"].values():
        for e in [*r["cells"].values(), *r["effects"].values()]:
            assert e["delta_own"]["value"] + e["field"]["value"] + e["residual"]["value"] == pytest.approx(e["E1"]["value"])
            assert e["delta_32"]["value"] - e["delta_1"]["value"] == pytest.approx(e["E1"]["value"])


def test_effect_weights_sum_to_zero():
    assert all(abs(sum(c.values())) < 1e-12 and set(c) <= set(F.CELLS) for c in F.EFFECTS.values())
