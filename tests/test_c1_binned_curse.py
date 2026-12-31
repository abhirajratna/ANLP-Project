"""The spline-free curse: zero when confidence says everything, the right sign when it does not."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import c1_binned_curse as B  # noqa: E402

from c3.sim.positions import simulate_positions  # noqa: E402

HALF = {d: d % 2 for d in range(200)}


def frame(flip=0.0):
    d = simulate_positions("context", n_docs=200, states_per_doc=3, n_positions=64, seed=3)
    d = (d[0] if isinstance(d, tuple) else d).copy()
    rng = np.random.default_rng(0)
    p = d["conf"].to_numpy()
    top = d.groupby("state_id")["conf"].rank(ascending=False).to_numpy() <= 3
    d["agree"] = (rng.random(len(d)) < np.clip(p * .8 + flip * top, 0, 1)).astype(int)
    return d


@pytest.mark.parametrize("flip,sign", [(0.0, 0), (-.3, 1), (.2, -1)])
def test_sign(flip, sign):
    c = B.cell(frame(flip), HALF, 15, 300)["curse"]
    lo, hi = c["ci"]
    assert (lo < 0 < hi) if sign == 0 else (min(lo * sign, hi * sign) > 0)
