"""E1 by mask rate finds an effect in the band that has it, and the first row is the plain E1."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import c1_mask_rate as R  # noqa: E402

from c3.sim.positions import simulate_positions  # noqa: E402


def test_the_band_that_carries_the_effect_is_found():
    d = simulate_positions("uniform", n_docs=30, states_per_doc=2, n_positions=64, seed=0)
    d = (d[0] if isinstance(d, tuple) else d).copy()
    d["mask_rate"] = np.where(d["state_id"] % 2, 1.0, .5)
    base = R.bands(d, 100)
    hot = d["mask_rate"] == 1.0
    d.loc[hot, "conf"] *= 1.5
    rows = R.bands(d, 100)
    by = {tuple(r["rates"]): r for r in rows}
    was = {tuple(r["rates"]): r for r in base}
    assert by[(.35, .55)]["E1"] == was[(.35, .55)]["E1"]
    assert by[(.9, 1.0)]["E1"]["value"] > was[(.9, 1.0)]["E1"]["value"] + .05
    mean = (by[(.35, .55)]["E1"]["value"] + by[(.9, 1.0)]["E1"]["value"]) / 2     # one state each per document
    assert abs(rows[0]["E1"]["value"] - mean) < 1e-9 and rows[0]["share_of_states"] == 1
    assert "E1" not in by[(0.0, .35)] and by[(0.0, .35)]["n_docs"] == 0
