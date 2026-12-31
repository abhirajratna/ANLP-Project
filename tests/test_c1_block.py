"""C1 with pools from the active block (scripts/c1_block.py), on simulated states."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import c1_block as B  # noqa: E402

FIT, REP = list(range(0, 120, 2)), list(range(1, 120, 2))


def frame(inside: float = 0.0, outside: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Two blocks of 32 per document, four states each.  ``inside`` lowers the accuracy of an active
    block's most confident rows, ``outside`` that of the waiting block's."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(120):
        for s in range(8):
            active, step = divmod(s, 4)
            n_el = 32 - 4 * step
            for b in range(active, 2):
                n = n_el if b == active else 32
                p = rng.uniform(.05, .95, n)
                top = np.argsort(-p).argsort() < 3
                acc = np.clip(p - (inside if b == active else outside) * top, 0, 1)
                rows.append(pd.DataFrame({
                    "doc_id": d, "state_id": d * 100 + s, "position": b * 32 + np.arange(n), "conf": p,
                    "ell": np.log(p / (1 - p)), "agree": (rng.random(n) < acc).astype(int), "step": s,
                    "mask_kind": "decoder", "policy": "topk_conf", "k": 4, "active_block": active,
                    "block": b, "eligible": b == active, "n_eligible": n_el,
                    "n_masked": n_el + 32 * (1 - active), "mask_rate": (n_el + 32 * (1 - active)) / 64}))
    return pd.concat(rows, ignore_index=True)


def test_the_block_field_ignores_what_waiting_blocks_do():
    df = frame(outside=.6)
    r = B.analyse(df, 16, FIT, FIT, 300)["all"]
    lo, hi = r["block"]["E1"]["ci"]
    assert lo < 0 < hi and r["span"]["E1"]["ci"][0] > 0 and r["block_minus_span"]["ci"][1] < 0


def test_a_curse_inside_the_block_is_found_with_its_sign():
    r = B.analyse(frame(inside=.4), 16, FIT, REP, 300, cal_boot=100)
    assert r["all"]["block"]["E1"]["ci"][0] > 0 and r["curse_block"]["spline"]["ci"][0] > 0
    none = B.analyse(frame(), 16, FIT, REP, 300, cal_boot=100)
    lo, hi = none["curse_block"]["spline"]["ci"]
    assert lo < 0 < hi


def test_in_the_last_block_the_two_fields_are_one():
    r = B.analyse(frame(inside=.3), 16, FIT, FIT, 200)["later_blocks"]
    assert r["block"]["E1"]["value"] == pytest.approx(r["span"]["E1"]["value"], abs=1e-12)


def test_only_full_blocks_enter_at_32():
    r = B.analyse(frame(), 32, FIT, FIT, 200)["all"]["block"]
    assert r["n_states"] == 2 * len(FIT) and set(r["delta"]) == {"1", "2", "4", "8", "16", "32"}


def test_the_target_half_alone_sets_the_numbers():
    a = frame(inside=.3)
    b = a.copy()
    b.loc[b.doc_id % 2 == 1, "agree"] = 0
    x, y = (B.analyse(f, 16, FIT, FIT, 200)["all"] for f in (a, b))
    assert x == y


def fake(pooled, full, later, curse=None):
    def cell(ci):
        return {"missing": "x"} if ci is None else {"block": {"E1": {"ci": ci}}}
    r = {"all": cell(pooled), "later_blocks": cell(later), "by_fill": {"32-32": cell(full)}}
    return r | ({"curse_block": {f: {"ci": c} for f, c in zip(("spline", "spline_tail"), curse)}} if curse else {})


UP, ZERO, DOWN = (.1, .2), (-.1, .1), (-.2, -.1)


@pytest.mark.parametrize("args,says", [
    ((UP, UP, UP), "overconfidence grows with the field inside a block"),
    ((UP, UP, ZERO), "overconfidence grows with the field inside a block, in the first block only"),
    ((UP, UP, DOWN), "overconfidence grows with the field inside a block, in the first block only"),
    ((UP, UP, None), "overconfidence grows with the field inside a block; later blocks not measured"),
    ((UP, ZERO, UP), "depends on how full the block is"),
    ((DOWN, UP, DOWN), "depends on how full the block is"),
    ((DOWN, DOWN, DOWN), "overconfidence falls with the field inside a block"),
    ((ZERO, UP, UP), "no change with the field detected inside a block")])
def test_the_rule(args, says):
    assert B.decide(fake(*args))["E1"] == says


def test_the_curse_needs_both_knot_sets():
    assert B.decide(fake(UP, UP, UP, (UP, UP)))["curse"] == "above 0"
    assert B.decide(fake(UP, UP, UP, (UP, ZERO)))["curse"].startswith("not determined")


def test_own_miscalibration_is_said_only_when_the_curse_is_determined():
    def says(*a):
        return B.decide(fake(*a))["growth_is_own_miscalibration"]
    assert says(UP, UP, UP, (ZERO, ZERO)) and says(UP, UP, UP, (DOWN, DOWN))
    assert not says(UP, UP, UP, (UP, ZERO)) and not says(UP, UP, UP, (UP, UP)) and not says(ZERO, UP, UP, (ZERO, ZERO))


def test_a_partial_run_is_refused_and_recorded_exclusions_are_not():
    meta = {"excluded_too_long": [{"doc_id": 3}], "doc_ids_failed": [5]}
    assert B.check_coverage(range(8), [0, 1, 2, 4, 6, 7], meta, "k = 4") == [3, 5]
    with pytest.raises(SystemExit, match="lacks 1 of 8"):
        B.check_coverage(range(8), [0, 1, 2, 4, 6], meta, "k = 4")


def test_e1_by_fill_covers_the_states_and_a_thin_cell_is_recorded_not_fatal():
    df = frame(inside=.3)
    r = B.analyse(df, 16, FIT, FIT, 200)
    got = r["by_fill"]
    assert [k for k, v in got.items() if "missing" in v] == ["16-19"]          # the frame stops at 20
    assert sum(v["block"]["n_states"] for v in got.values() if "block" in v) == r["all"]["block"]["n_states"]
    thin = B.analyse(df[(df.active_block == 0) | (df.doc_id < 20)], 16, FIT, FIT, 200)
    assert thin["later_blocks"] == {"missing": "only 10 documents"} and "block" in thin["all"]
    assert thin["decision"]["later_blocks"] == "not measured"


def test_a_trace_without_blocks_or_of_another_task_is_refused(tmp_path, monkeypatch):
    t, m = tmp_path / "t.dataset.json", tmp_path / "s.json"
    m.write_text("{}")
    m.with_suffix(".meta.json").write_text(json.dumps({"task": "gsm8k"}))
    args = ["--traces", str(t), "--manifest", str(m), "--half", "fit", "--out", str(tmp_path / "o.json")]
    ok = {**B.EXPECT, "config": {"block_length": 32}, "parts": []}
    for bad in ({"precision": "4bit"}, {"task_format": "fewshot"}, {"model": "llada-8b-base"}):
        t.write_text(json.dumps({**ok, **bad}))
        with pytest.raises(SystemExit, match="the rule is for"):
            B.main(args)
    t.write_text(json.dumps({**ok, "config": {}}))
    with pytest.raises(SystemExit, match="blocks of 32"):
        B.main(args)
    monkeypatch.setitem(B.EXPECT, "dataset", "gsm8k-train")
    t.write_text(json.dumps({**ok, "dataset": "gsm8k-train"}))
    with pytest.raises(SystemExit, match="collide"):
        B.main(args)
