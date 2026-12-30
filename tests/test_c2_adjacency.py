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
