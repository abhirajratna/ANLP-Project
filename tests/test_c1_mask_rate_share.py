"""The bands' contributions sum to E1, and each is what E1 loses when its band is made calibrated."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import c1_mask_rate as R  # noqa: E402
import c1_mask_rate_share as W  # noqa: E402

from c3.sim.positions import simulate_positions  # noqa: E402


def test_contributions():
    d = simulate_positions("uniform", n_docs=30, states_per_doc=3, n_positions=64, seed=0)
    d = (d[0] if isinstance(d, tuple) else d).copy()
    d["mask_rate"] = np.where(d["state_id"] % 3 == 0, 1.0, .5)          # unequal numbers of states per band
    d.loc[d["mask_rate"] == 1.0, "conf"] *= 1.5
    out = W.contributions(d, 50)
    got = {tuple(b["rates"]): b["contribution"]["value"] for b in out["bands"]}
    assert abs(sum(got.values()) - R.bands(d, 50)[0]["E1"]["value"]) < 1e-9
    assert abs(sum(b["share"]["value"] for b in out["bands"]) - 1) < 1e-9
    assert got[(0.0, .35)] == got[(.55, .75)] == 0
    flat = d.copy()
    hot = flat["mask_rate"] == 1.0
    flat["conf"] = np.where(hot, flat["agree"], flat["conf"])           # calibrated there: Delta(m) = 0 in the band
    lost = out["E1"]["value"] - W.contributions(flat, 50)["E1"]["value"]
    assert abs(lost - got[(.9, 1.0)]) < 1e-9 and got[(.9, 1.0)] > .05
