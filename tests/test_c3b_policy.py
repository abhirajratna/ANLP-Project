"""C3b: a per-position ranker under a step-risk budget (G1).

C3a cannot reorder the positions of a step.  Its calibrator gives every position of a
step the same field features, so within one step c_hat is a function of ell alone and
ranking by c_hat is ranking by ell -- which is why C3a takes only the *count* from the
calibrator.  C3b adds two things, and these tests pin down each of them separately,
including that each really does differ from what C3a would have done:

  the order  -- pi_hat from per-position features (margin, entropy) that differ across
                the positions of a single step;
  the count  -- the largest n with sum_{j<=n} (1 - pi_hat_(j)) <= beta, an expected
                number of wrong commits for the step, rather than a per-token threshold.
"""
import numpy as np
import pytest

from c3.calibrators import PositionLogistic
from c3.decode.policies import CALIBRATED, POLICIES, C3a, C3b, C3bCut, C3bCutStrict, StepContext, Threshold


class _Fixed:
    """A calibrator with a pinned pi_hat, to exercise the selection rule on its own."""

    def __init__(self, p, used=(), feature_ranges=None):
        self.p = np.asarray(p, dtype=np.float64)
        self.used = list(used)
        self.feature_ranges = feature_ranges

    def predict_arrays(self, ell, feats):
        return self.p


def _ctx(n, **kw):
    kw.setdefault("step", 0)
    kw.setdefault("positions", np.arange(n))
    return StepContext(**kw)


def _stats(n, ell=None, **extra):
    out = {"ell": np.zeros(n) if ell is None else np.asarray(ell, dtype=np.float64)}
    out.update({k: np.asarray(v, dtype=np.float64) for k, v in extra.items()})
    return out


# --------------------------------------------------------------------------- wiring


def test_c3b_is_registered_as_a_calibrated_policy():
    assert POLICIES["c3b"] is C3b
    assert "c3b" in CALIBRATED, "run_t12.build_policy would not demand --calibrator"


def test_c3b_without_a_calibrator_refuses_rather_than_guessing():
    with pytest.raises(ValueError, match="calibrator"):
        C3b(beta=0.25).select(_stats(3), _ctx(3))


def test_beta_must_be_positive():
    for bad in (0.0, -0.1):
        with pytest.raises(ValueError, match="beta"):
            C3b(beta=bad)


# ------------------------------------------------------------------- the count


def test_the_budget_is_spent_not_thresholded():
    """Ten positions at pi_hat = 0.97 cost 0.03 each; beta = 0.25 buys eight of them.

    C3a with alpha = 0.05 commits all ten, because each clears 1 - alpha on its own.
    That difference -- a per-token threshold versus a budget the step shares -- is the
    whole point of the rule, so both halves are asserted here.
    """
    p = np.full(10, 0.97)
    order, n = C3b(beta=0.25, calibrator=_Fixed(p)).select(_stats(10), _ctx(10))
    assert n == 8                                   # 8 x 0.03 = 0.24 <= 0.25 < 0.27
    assert order.size == 10

    c3a = C3a(alpha=0.05, calibrator=_Fixed(p))
    c3a.state_features = lambda ctx: ({}, [])       # C3a's own state plumbing is not under test
    assert c3a.select(_stats(10), _ctx(10))[1] == 10


def test_one_position_commits_even_when_nothing_fits_the_budget():
    """Otherwise a step whose cheapest position costs more than beta stalls forever."""
    _, n = C3b(beta=0.25, calibrator=_Fixed([0.1, 0.2])).select(_stats(2), _ctx(2))
    assert n == 1


def test_a_bigger_budget_never_commits_fewer():
    p = np.array([0.99, 0.95, 0.9, 0.8, 0.5])
    counts = [C3b(beta=b, calibrator=_Fixed(p)).select(_stats(5), _ctx(5))[1]
              for b in (0.01, 0.05, 0.1, 0.3, 0.8, 5.0)]
    assert counts == sorted(counts)
    assert counts[0] == 1 and counts[-1] == 5       # floor, and the whole step at a loose beta


def test_the_budget_counts_the_cheapest_positions_first():
    """The sum is over the *ordered* pi_hat, so a cheap position is never priced out by
    an expensive one that would have come first in the eligible array."""
    p = np.array([0.2, 0.99, 0.99])                 # the dear one sits first
    _, n = C3b(beta=0.05, calibrator=_Fixed(p)).select(_stats(3), _ctx(3))
    assert n == 2                                   # 0.01 + 0.01 <= 0.05, not stopped at 0.8


# ------------------------------------------------------------------- the order


def test_the_order_is_pi_hat_not_ell():
    """pi_hat deliberately runs against ell: if the order still followed ell, C3b would
    be C3a with a different count."""
    ell = np.array([5.0, 1.0, -3.0])
    p = np.array([0.10, 0.50, 0.99])
    order, _ = C3b(beta=1.0, calibrator=_Fixed(p)).select(_stats(3, ell=ell), _ctx(3))
    assert list(order) == [2, 1, 0]


def test_margin_reorders_positions_that_share_a_confidence():
    """The scientific claim, fitted rather than stubbed.

    Agreement is generated to depend on margin at fixed ell, so a calibrator that sees
    only ell cannot separate the two positions below -- they have identical ell -- while
    one that sees margin ranks the clean winner first.
    """
    rng = np.random.default_rng(0)
    n = 6000
    ell = rng.normal(0.0, 3.0, n)
    margin = rng.uniform(0.0, 1.0, n)
    p = 1.0 / (1.0 + np.exp(-(0.5 * ell + 3.0 * (margin - 0.5))))
    agree = (rng.uniform(size=n) < p).astype(np.float64)

    cal = PositionLogistic(position_features=("margin",), field_features=())
    cal.fit(ell, agree, {"margin": margin})
    assert cal.converged

    same_ell = np.array([0.0, 0.0])
    got = cal.predict_arrays(same_ell, {"margin": np.array([0.1, 0.9])})
    assert got[1] > got[0], "margin carried no information the fit could use"

    order, _ = C3b(beta=1.0, calibrator=cal).select(
        _stats(2, ell=same_ell, margin=[0.1, 0.9]), _ctx(2))
    assert list(order) == [1, 0]


# ------------------------------------------------------------------- the fit


@pytest.mark.parametrize("bad", ["p_true", "agree", "logp_true"])
def test_the_label_can_never_be_a_feature(bad):
    """p_true needs the reference answer; a free-running decoder has none, so a policy
    reading it would be scoring itself on the label."""
    with pytest.raises(ValueError, match="label"):
        PositionLogistic(position_features=(bad,), field_features=()).fit(
            np.zeros(4), np.zeros(4), {bad: np.zeros(4)})


def test_duplicate_feature_names_are_refused():
    with pytest.raises(ValueError, match="duplicate"):
        PositionLogistic(position_features=("margin",), field_features=("margin",)).fit(
            np.zeros(4), np.zeros(4), {"margin": np.zeros(4)})


def test_a_feature_that_never_varies_does_not_divide_by_zero():
    rng = np.random.default_rng(1)
    ell = rng.normal(0, 2, 500)
    cal = PositionLogistic(position_features=("margin", "entropy"), field_features=())
    cal.fit(ell, (ell > 0).astype(float),
            {"margin": rng.uniform(0, 1, 500), "entropy": np.full(500, 2.0)})
    assert cal.constant == ["entropy"]
    assert cal.scale["entropy"] == 1.0
    out = cal.predict_arrays(np.zeros(3), {"margin": np.zeros(3), "entropy": np.full(3, 2.0)})
    assert np.all(np.isfinite(out))


def test_predict_names_the_feature_it_is_missing():
    rng = np.random.default_rng(2)
    ell = rng.normal(0, 2, 300)
    cal = PositionLogistic(position_features=("margin",), field_features=())
    cal.fit(ell, (ell > 0).astype(float), {"margin": rng.uniform(0, 1, 300)})
    with pytest.raises(KeyError, match="margin"):
        cal.predict_arrays(np.zeros(3), {"entropy": np.zeros(3)})


def test_an_unfitted_calibrator_refuses_to_predict():
    with pytest.raises(RuntimeError, match="not fitted"):
        PositionLogistic().predict_arrays(np.zeros(3), {})


def test_round_trip_through_json_preserves_predictions():
    rng = np.random.default_rng(3)
    n = 800
    ell = rng.normal(0, 2, n)
    feats = {"margin": rng.uniform(0, 1, n), "entropy": rng.uniform(0, 5, n),
             "mask_rate": rng.uniform(0, 1, n), "median_ell": rng.normal(0, 1, n),
             "log_n_masked": rng.uniform(0, 5, n)}
    cal = PositionLogistic().fit(ell, (rng.uniform(size=n) < 0.5).astype(float), feats)
    back = PositionLogistic.from_dict(cal.to_dict())
    assert np.allclose(cal.predict_arrays(ell, feats), back.predict_arrays(ell, feats))
    assert back.feature_ranges == cal.feature_ranges


# ------------------------------------------------------- what the loop is asked for


def test_the_policy_asks_only_for_the_state_its_fit_used():
    """A fit over per-position features alone must not make the loop compute field
    features it will never read."""
    assert C3b(beta=0.2, calibrator=_Fixed([1.0], used=["margin"])).needs_state is False
    assert C3b(beta=0.2, calibrator=_Fixed([1.0], used=["margin"])).needs_block_state is False
    assert C3b(beta=0.2, calibrator=_Fixed([1.0], used=["mask_rate"])).needs_state is True
    blocky = C3b(beta=0.2, calibrator=_Fixed([1.0], used=["block_mask_rate"]))
    assert blocky.needs_block_state is True
    assert blocky.needs_state is False


def test_a_state_feature_comes_from_the_state_and_a_position_feature_from_the_step():
    seen = {}

    class _Recorder(_Fixed):
        def predict_arrays(self, ell, feats):
            seen.update(feats)
            return self.p

    pol = C3b(beta=1.0, calibrator=_Recorder([0.9, 0.9], used=["margin", "mask_rate"]))
    pol.select(_stats(2, margin=[0.2, 0.8]), _ctx(2, state={"mask_rate": 0.5}))
    assert list(seen["margin"]) == [0.2, 0.8]       # per position
    assert float(seen["mask_rate"]) == 0.5          # per state


def test_a_block_feature_wins_over_the_region_wide_name():
    seen = {}

    class _Recorder(_Fixed):
        def predict_arrays(self, ell, feats):
            seen.update(feats)
            return self.p

    pol = C3b(beta=1.0, calibrator=_Recorder([0.9], used=["block_mask_rate"]))
    pol.select(_stats(1), _ctx(1, state={"mask_rate": 0.125},
                               block_state={"block_mask_rate": 1.0}))
    assert float(seen["block_mask_rate"]) == 1.0


def test_a_feature_the_step_cannot_supply_is_named():
    pol = C3b(beta=1.0, calibrator=_Fixed([0.9], used=["nonesuch"]))
    with pytest.raises(ValueError, match="nonesuch"):
        pol.select(_stats(1), _ctx(1))


def test_out_of_range_features_are_reported_and_optionally_clamped():
    ranges = {"margin": {"min": 0.0, "max": 0.5}}
    log = []
    pol = C3b(beta=1.0, clamp=True, log=log,
              calibrator=_Fixed([0.9, 0.9], used=["margin"], feature_ranges=ranges))
    pol.select(_stats(2, margin=[0.2, 0.9]), _ctx(2))
    assert log[0]["outside"] == ["margin"]
    assert log[0]["n_eligible"] == 2 and log[0]["budget"] == 1.0

    kept = []
    noclamp = C3b(beta=1.0, clamp=False,
                  calibrator=_Fixed([0.9, 0.9], used=["margin"], feature_ranges=ranges))
    noclamp.calibrator.predict_arrays = lambda ell, feats: (kept.append(feats["margin"].copy())
                                                            or np.full(ell.size, 0.9))
    noclamp.select(_stats(2, margin=[0.2, 0.9]), _ctx(2))
    assert kept[0][1] == 0.9, "clamp=False must leave the value alone"


def test_a_non_finite_pi_hat_is_refused():
    pol = C3b(beta=1.0, calibrator=_Fixed([0.9, np.nan]))
    with pytest.raises(ValueError, match="non-finite"):
        pol.select(_stats(2), _ctx(2))


# ------------------------------------------------------------------ end to end


def test_c3b_decodes_a_toy_canvas():
    pytest.importorskip("torch")
    from c3.decode.loop import decode
    from c3.traces.models import ToyDiffusionLM

    rng = np.random.default_rng(0)
    x0 = rng.integers(0, 60, 40)
    model = ToyDiffusionLM(noise_dispersion=0.3)
    model.set_reference(x0)

    fit_rng = np.random.default_rng(4)
    n = 1200
    ell = fit_rng.normal(0, 3, n)
    margin = fit_rng.uniform(0, 1, n)
    agree = (fit_rng.uniform(size=n)
             < 1 / (1 + np.exp(-(0.5 * ell + 2 * (margin - 0.5))))).astype(float)
    cal = PositionLogistic(position_features=("margin",), field_features=()).fit(
        ell, agree, {"margin": margin})

    log = []
    x = x0.copy()
    x[8:] = model.mask_token_id
    out = decode(model, x, C3b(beta=0.5, calibrator=cal, log=log), block_length=16)
    assert not np.any(np.asarray(out.tokens) == model.mask_token_id), "the canvas did not fill"
    assert log and all(r["n_commit"] >= 1 for r in log)
    # Every step either fits the budget or is the forced single commit.
    assert all(r["spent"] <= 0.5 or r["n_commit"] == 1 for r in log)


# --------------------------------------------------------------- the cutoff (deviation 35)


@pytest.mark.parametrize("cls", [C3bCut, C3bCutStrict])
def test_the_cutoff_commits_every_position_at_or_above_tau(cls):
    p = [.3, .9, .5, .95, .5]
    policy = cls(tau=.5, calibrator=_Fixed(p), log=[])
    order, n = policy.select(_stats(5), _ctx(5))
    assert order[:n].tolist() == [3, 1, 2, 4] and policy.last_pi.tolist() == p
    assert policy.log[0]["tau"] == .5 and "budget" not in policy.log[0]
    assert policy.log[0]["spent"] == pytest.approx(.05 + .1 + .5 + .5)
    order, n = cls(tau=.99, calibrator=_Fixed(p)).select(_stats(5), _ctx(5))
    assert order[:n].tolist() == [3]                # never none, or the decode would stall
    assert POLICIES[policy.name] is cls and policy.name in CALIBRATED


def test_with_pi_equal_to_conf_the_cutoff_is_the_threshold_policy():
    rng = np.random.default_rng(0)
    for _ in range(50):
        conf = rng.random(12).round(1)
        stats = {"conf": conf, "ell": np.log((conf + .01) / (1.01 - conf))}
        a, n = C3bCut(tau=.6, calibrator=_Fixed(conf)).select(stats, _ctx(12))
        b, m = Threshold(tau=.6).select(stats, _ctx(12))
        assert n == m and a[:n].tolist() == b[:m].tolist()


def test_the_cutoff_takes_no_budget_and_no_neighbour_cost():
    for kw in ({"beta": .5}, {"adj": 2.0}):
        with pytest.raises(TypeError):
            C3bCut(tau=.5, **kw)
    for tau in (0, 1, 1.5):
        with pytest.raises(ValueError, match="tau"):
            C3bCut(tau=tau)
