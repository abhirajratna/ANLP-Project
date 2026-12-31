"""D_par by adjacency: is a commit next to an earlier one more shifted than a distant one?"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "c2_adjacency", Path(__file__).resolve().parents[1] / "scripts/c2_adjacency.py")
adj = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(adj)


def _state(doc, rate_idx, positions, kl, target_rate=0.5):
    return [{"doc_id": doc, "rate_idx": rate_idx, "target_rate": target_rate, "rank": r + 1,
             "position": p, "kl": v} for r, (p, v) in enumerate(zip(positions, kl))]


def test_adjacent_means_next_to_any_earlier_rank_of_the_same_state():
    rows = _state(0, 4, [10, 20, 11, 19], [0.0, 1.0, 2.0, 3.0]) + _state(1, 4, [12, 30], [0.0, 1.0])
    # the order of the file must not matter
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=0)
    got = adj.mark_adjacent(df).sort_values(["doc_id", "rank"])
    assert got["adjacent"].tolist() == [False, False, True, True, False, False]


def test_the_contrast_is_within_mask_rate_and_rank():
    # kl depends on the cell only, plus 0.5 when adjacent.  Cell (rate 8) is both larger and
    # mostly adjacent, so the raw means differ by far more than 0.5.
    rows = []
    for d in range(40):
        near_hi, near_lo = d % 4 != 0, d % 4 == 0
        rows += _state(d, 8, [5, 6 if near_hi else 50], [0.0, 10.0 + 0.5 * near_hi], 0.9)
        rows += _state(d, 1, [5, 6 if near_lo else 50], [0.0, 1.0 + 0.5 * near_lo], 0.2)
        rows += _state(d, 9, [5, 6], [0.0, 99.0], 1.0)          # all-[MASK]: left out
    out = adj.contrast(pd.DataFrame(rows), n_boot=200)
    assert out["diff"]["mean"] == pytest.approx(0.5)
    assert out["diff"]["ci95"] == pytest.approx([0.5, 0.5])
    assert out["n_adjacent"] == 40 and out["n_other"] == 40
    assert out["adjacent_mean"] - out["other_mean_same_cells"] == pytest.approx(0.5)


def test_distance_is_to_the_nearest_earlier_commit():
    df = pd.DataFrame(_state(0, 4, [10, 30, 13, 29], [0.0] * 4))
    got = adj.mark_adjacent(df).sort_values("rank")["distance"].tolist()
    assert np.isnan(got[0]) and got[1:] == [20, 3, 1]


def test_controls_match_confidence_and_bin_the_distance():
    # kl depends on confidence (more for unsure commits) plus 0.5 at distance 1 and 0.2 at
    # distance 3; unsure commits are mostly the near ones, so unmatched means overstate both.
    rows = []
    for d in range(60):
        for start, dist, bonus in ((100, 1, 0.5), (200, 3, 0.2), (300, 40, 0.0)):
            unsure = (d % 3 != 0) if dist < 40 else (d % 3 == 0)
            conf = 0.6 if unsure else 0.99
            block = _state(d, 1 + (start // 100), [start, start + dist],
                           [0.0, (5.0 if unsure else 1.0) + bonus], 0.3)
            for r in block:
                r["conf"] = conf
            rows += block
    df = pd.DataFrame(rows)
    df["rate_idx"] = 1                       # one rate group; states keyed by doc and start
    df["doc_id"] = df["doc_id"] * 1000 + df["position"] // 100
    out = adj.controls(df, n_boot=200, conf_bins=2)
    assert out["adjacent_vs_rest"]["diff"]["mean"] > 0.3
    by = {b["distance"]: b for b in out["by_distance"]}
    assert by["1"]["diff"]["mean"] == pytest.approx(0.5)
    assert by["3-4"]["diff"]["mean"] == pytest.approx(0.2)
