"""The comparison of one-step and exact two-stage draws measures what it says."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import two_stage_error as T  # noqa: E402

from c3.sim.positions import simulate_positions  # noqa: E402


@pytest.fixture(scope="module")
def frame():
    d = simulate_positions("context", n_docs=80, seed=3)
    return d[0] if isinstance(d, tuple) else d


def test_close_to_the_exact_refits(frame):
    r = T.cell(frame, {d: d % 2 for d in range(80)}, 12, 200)["terms"]
    assert set(r) == {"delta_own", "field", "residual", "curse"}
    for t, v in r.items():
        assert 0 < v["rms_over_width"] < .1 and .8 < v["sd_ratio"] < 1.25, (t, v)


def test_an_error_in_the_one_step_draws_shows(frame, monkeypatch):
    real = T.exact_refit_draws
    monkeypatch.setattr(T, "exact_refit_draws", lambda *a, **k: {n: np.asarray(v) * 2 for n, v in real(*a, **k).items()})
    r = T.cell(frame, {d: d % 2 for d in range(80)}, 12, 200)["terms"]
    assert all(v["sd_ratio"] < .65 for v in r.values())
