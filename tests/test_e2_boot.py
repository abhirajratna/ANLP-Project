"""Two-stage E2 bootstrap: refit changes against brute force, and the target population."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from c3 import N_POOLS, POOL_SIZES, RETAIN
from c3.assemble import position_and_pool_frames
from c3.calibrators import eligible_states, fit_on_half
from c3.endpoints.e1 import delta_m, doc_codes_of
from c3.endpoints.e2 import decompose
from c3.endpoints.e2_boot import exact_refit_draws, two_stage
from c3.frame import hash_halves
from c3.sim.positions import simulate_positions
from c3.stats import doc_boot_counts

ROOT = Path(__file__).resolve().parents[1]
TERMS = ("delta_own", "field", "residual", "delta_ctx")


def _unequal(df, seed=0):
    """Shrink every other state to about 20 positions: too small for the endpoints."""
    rng = np.random.default_rng(seed)
    keep = (df.state_id % 2 == 0) | (rng.random(len(df)) < 0.15)
    df = df[keep].reset_index(drop=True)
    df["n_masked"] = df.groupby("state_id")["position"].transform("size").to_numpy(np.int64)
    return df


def _setup(scenario="context", n_docs=160, B=12, method="mc", fit_min=1, unequal=False,
           own_form="isotonic", sd=1.5):
    df = simulate_positions(scenario, n_docs=n_docs, seed=3, sd=sd)
    df["ell"] = df["ell"].clip(-13.8, 13.8)          # where float16 confidences saturate
    df = _unequal(df) if unequal else df
    pos, pools = position_and_pool_frames(df, pool_sizes=POOL_SIZES, n_pools_per_size=N_POOLS,
                                          seed=0, retain=RETAIN, min_state_size=32)
    codes = doc_codes_of(pos)
    counts = doc_boot_counts(codes.size, B, seed=0)
    half = hash_halves(codes, 0)
    fit_docs, report = codes[half == 0], np.isin(pos.doc_id, codes[half == 1])
    po, pc, _, models = fit_on_half(pos, fit_docs, min_state_size=fit_min, return_models=True,
                                     own_form=own_form)
    kw = dict(method=method, pool_sizes=POOL_SIZES, min_state_size=32)
    dec = decompose(pools, pos, po, pc, codes, counts, pos_mask=report, **kw)
    return pos, pools, codes, counts, fit_docs, report, models, dec, kw


@pytest.mark.parametrize("method,fit_min,unequal,own_form,sd", [
    ("mc", 1, False, "isotonic", 1.5), ("exact", 32, True, "spline", 1.5),
    ("mc", 1, False, "spline", 6.0),                        # sd=6: saturated scores
    ("exact", 32, False, "spline_tail", 1.5)])
def test_two_stage_draws_match_brute_force_refits(method, fit_min, unequal, own_form, sd):
    pos, pools, codes, counts, fit_docs, report, models, dec, kw = _setup(
        method=method, fit_min=fit_min, unequal=unequal, own_form=own_form, sd=sd)
    ts = two_stage(dec, pools, pos, *models, codes, counts, fit_docs, report,
                   fit_min_state_size=fit_min, **kw)
    ref = exact_refit_draws(pools, pos, codes, counts, fit_docs, report,
                            fit_min_state_size=fit_min, own_form=own_form, **kw)
    rms = lambda x: np.sqrt(np.mean(x ** 2))
    change = {name: rms(ref[name] - getattr(dec, name).draws) for name in TERMS}
    # The field term's change is the difference of the other two, which nearly cancel when the
    # calibrators share a form; its error is judged on their scale.
    change["field"] = max(change["delta_own"], change["delta_ctx"])
    for name in TERMS:
        assert rms(getattr(ts, name).draws - ref[name]) < 0.08 * change[name], name
    assert np.array_equal(ts.delta.draws, dec.delta.draws)
    assert np.array_equal(ts.field.point, dec.field.point)


@pytest.mark.parametrize("own_form", ["isotonic", "spline"])
def test_no_change_when_every_document_is_drawn_once(own_form):
    pos, pools, codes, counts, fit_docs, report, models, dec, kw = _setup(B=2, own_form=own_form)
    ones = np.ones_like(counts)
    po, pc = models[0].predict(pos.ell), models[1].predict(pos)
    dec = decompose(pools, pos, po, pc, codes, ones, pos_mask=report, **kw)
    ts = two_stage(dec, pools, pos, *models, codes, ones, fit_docs, report, **kw)
    for name in TERMS:
        assert np.allclose(getattr(ts, name).draws, getattr(dec, name).point, atol=1e-12)


def test_two_stage_rejects_overlapping_halves():
    pos, pools, codes, counts, _, report, models, dec, kw = _setup(B=2)
    with pytest.raises(ValueError, match="disjoint"):
        two_stage(dec, pools, pos, *models, codes, counts, codes, report, **kw)


def test_target_population_fit_zeroes_both_m1_terms():
    """Small states (|M| < 32) are fitted by default but never averaged over; leaving
    them out is what makes the m=1 field and third terms zero (here in-sample)."""
    pos, pools, codes, counts, *_ = _setup(B=2, unequal=True)
    assert 0 < (~eligible_states(pos, 32)).sum() < len(pos)
    got = {}
    for fit_min in (1, 32):
        po, pc, _ = fit_on_half(pos, codes, min_state_size=fit_min)
        dec = decompose(pools, pos, po, pc, codes, counts, method="exact", min_state_size=32)
        got[fit_min] = abs(dec.field.point[0]) + abs(dec.residual.point[0])
    assert got[32] < 1e-6 < 1e-3 < got[1]


def test_matched_forms_remove_the_field_terms_null_bias():
    """'uniform' has no field term.  Isotonic minus logistic reads high; same-form does not."""
    f = {form: _setup("uniform", B=2, own_form=form)[7].field.point[-1]
         for form in ("isotonic", "spline")}
    assert f["isotonic"] > 0.001 and abs(f["spline"]) < 0.001


def test_tail_knots_change_the_own_calibrator_only():
    """They sit above the 95th percentile, and ties of a saturated score are merged."""
    pos, _, _, _, fit_docs, *_ = _setup(B=2)
    plain, tail = (fit_on_half(pos, fit_docs, own_form=f, return_models=True) for f in ("spline", "spline_tail"))
    k9, k12 = plain[3][0].spline.knots, tail[3][0].spline.knots
    assert np.array_equal(k12[:9], k9) and k12.size == 12 and k12[9] > k9[-1]
    assert np.array_equal(plain[1], tail[1]) and not np.array_equal(plain[0], tail[0])
    from c3.splines import Spline
    x = np.r_[np.linspace(-3, 3, 95), np.full(5, 9.0)]
    assert np.unique(k := Spline.fit(x, 9, tail=(.98, .99, .998)).knots).size == k.size and k[-1] == 9.0


def test_endpoints_leave_the_callers_mask_alone():
    """winner_gap once edited pos_mask in place, so ECE and ICC computed after it silently
    dropped every state too small for the pools."""
    pos, pools, codes, counts, _, report, *_ = _setup(n_docs=20, B=2, unequal=True)
    before = report.copy()
    delta_m(pools, pos, codes, counts, pos_mask=report)
    assert np.array_equal(report, before)


def test_analyze_traces_reports_both_intervals(tmp_path):
    cmd = [sys.executable, str(ROOT / "scripts" / "analyze_traces.py"), "--traces",
           "sim:context,n_docs=40", "--split", "half", "--n-boot", "200", "--cal-boot", "100",
           "--calibrator-population", "eval", "--own-form", "spline", "--skip-regression", "--no-smooth-ece",
           "--no-figures", "--out", str(tmp_path)]
    subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=ROOT)
    res = json.loads((tmp_path / "results.json").read_text())
    r = res["by_mask_kind"]["uniform"]
    assert res["config"]["cal_boot"] == 100 and res["config"]["calibrator_population"] == "eval"
    for a, b in zip(r["decomposition"], r["decomposition_two_stage"]):
        assert a["field"] == b["field"] and a["field_ci"] != b["field_ci"]
    c = r["contrasts_two_stage"]
    assert set(c) == {"delta_own", "field", "residual", "curse"}
    assert c["curse"]["value"] == pytest.approx(c["field"]["value"] + c["residual"]["value"])
    assert c["curse"]["value"] == pytest.approx(r["contrast"]["value"] - c["delta_own"]["value"])
    lo, hi = c["curse"]["ci"]
    assert lo < c["curse"]["value"] < hi
    # The parts trade off across resamples, so the interval of the sum is not the sum of the intervals.
    assert hi - lo != pytest.approx(sum(c[k]["ci"][1] - c[k]["ci"][0] for k in ("field", "residual")))


def test_mask_kinds_reads_only_those_arms_and_keeps_their_names(tmp_path):
    """Filtering while reading must give the numbers of the full read, under the full read's names."""
    pytest.importorskip("torch")
    from c3.traces.collect import CollectConfig, Document, collect
    from c3.traces.models import ToyDiffusionLM
    rng = np.random.default_rng(0)
    docs = [Document(i, rng.integers(0, 60, 40), dataset="toy") for i in range(8)]
    trace = collect(ToyDiffusionLM(), docs, CollectConfig(mask_rates=(0.9,), masks_per_rate=2, decoder_k=(2, 4)),
                    tmp_path / "t.parquet", progress_every=0)
    arms, got = ["uniform", "decoder:topk_conf:k4"], []
    for extra in ([], ["--mask-kinds", *arms]):
        out = tmp_path / f"o{len(extra)}"
        subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_traces.py"), "--traces", str(trace),
                        "--split", "half", "--n-boot", "50", "--min-masked", "32", "--skip-regression",
                        "--no-smooth-ece", "--no-figures", "--out", str(out), *extra],
                       check=True, capture_output=True, text=True, cwd=ROOT)
        got.append(json.loads((out / "results.json").read_text())["by_mask_kind"])
    assert set(got[1]) == set(arms) < set(got[0])
    assert all(got[0][a] == got[1][a] for a in arms)
