"""Conformal risk control for C3b's step-risk budget (G1).

The guarantee is only as good as its hypotheses, and the one that is easy to break here
is monotonicity of the loss.  These tests pin down that the right risk is monotone, that
the obvious wrong one is not and is refused rather than silently accepted, that the bound
is the published formula, and -- the point of the exercise -- that the calibrated budget
really does control risk on a held-out document in simulation.
"""
import numpy as np
import pytest

from c3.crc import budget_loss_matrix, crc_threshold
from c3.decode.policies import budget_prefix

BETAS = np.linspace(0.02, 2.0, 40)


def _states(rng, n_docs, states_per_doc=4, width=12, miscal=1.0):
    """Documents of states; ``miscal`` > 1 makes pi_hat over-confident."""
    p, y, sid, did = [], [], [], []
    s = 0
    for doc in range(n_docs):
        for _ in range(states_per_doc):
            k = int(rng.integers(width // 2, width + 1))
            phat = rng.uniform(0.6, 0.999, k)
            truth = np.clip(1.0 - miscal * (1.0 - phat), 1e-6, 1.0)
            p.append(phat)
            y.append((rng.uniform(size=k) < truth).astype(float))
            sid.append(np.full(k, s))
            did.append(np.full(k, doc))
            s += 1
    return (np.concatenate(p), np.concatenate(y), np.concatenate(sid), np.concatenate(did))


# ------------------------------------------------------------------ the loss


def test_the_budget_loss_is_monotone_and_bounded():
    rng = np.random.default_rng(0)
    L, docs = budget_loss_matrix(*_states(rng, 30), BETAS)
    assert L.shape == (30, BETAS.size) and docs.size == 30
    assert np.all(np.diff(L, axis=1) >= -1e-12), "not non-decreasing in beta"
    assert L.min() >= 0.0 and L.max() <= 1.0


def test_the_committed_error_rate_is_not_monotone_and_is_refused():
    """The obvious risk -- wrong commits over committed tokens -- can fall as beta grows,
    because widening a step adds mostly-correct tokens to the denominator.  Using it would
    void the theorem, so crc_threshold refuses it rather than returning a number."""
    rng = np.random.default_rng(1)
    p, y, sid, did = _states(rng, 40)
    rate = np.zeros((40, BETAS.size))
    counts = np.zeros(40)
    for s in np.unique(sid):
        m = sid == s
        pp, yy = p[m], y[m]
        doc = int(did[m][0])
        for j, b in enumerate(BETAS):
            o, n, _ = budget_prefix(pp, b)
            rate[doc, j] += float((1 - yy[o[:n]]).sum()) / n
        counts[doc] += 1
    rate /= counts[:, None]
    assert np.any(np.diff(rate, axis=1) < -1e-9), "the premise of this test is gone"
    with pytest.raises(ValueError, match="non-decreasing"):
        crc_threshold(rate, BETAS, alpha=0.1)


def test_a_state_may_not_span_two_documents():
    p = np.array([0.9, 0.9]); y = np.array([1.0, 1.0])
    with pytest.raises(ValueError, match="more than one document"):
        budget_loss_matrix(p, y, np.array([0, 0]), np.array([0, 1]), BETAS)


# ------------------------------------------------------------------ the bound


def test_the_bound_is_the_published_formula():
    """(n / (n + 1)) R_n(lambda) + B / (n + 1), with B the loss's upper bound."""
    L = np.array([[0.0, 0.2, 0.4], [0.0, 0.1, 0.5]])
    got = crc_threshold(L, np.array([0.1, 0.2, 0.3]), alpha=1.0, B=1.0)
    n = 2
    want = [(n / (n + 1)) * c + 1.0 / (n + 1) for c in L.mean(axis=0)]
    assert got.bound_curve == pytest.approx(want)
    assert got.risk_curve == pytest.approx(L.mean(axis=0).tolist())


def test_the_largest_budget_that_clears_alpha_is_chosen():
    L = np.array([[0.0, 0.1, 0.3, 0.9], [0.0, 0.1, 0.5, 0.9]])
    lam = np.array([0.5, 1.0, 1.5, 2.0])
    n = 2
    bound = (n / (n + 1)) * L.mean(axis=0) + 1.0 / (n + 1)
    alpha = float(bound[2])                      # exactly affordable at the third point
    got = crc_threshold(L, lam, alpha=alpha)
    assert got.achieved and got.lam == pytest.approx(1.5)
    tighter = crc_threshold(L, lam, alpha=alpha - 1e-9)
    assert tighter.lam == pytest.approx(1.0)


def test_no_budget_clearing_alpha_is_reported_not_hidden():
    """The theorem's side condition fails; the caller has to be told, not handed a number
    that looks calibrated."""
    L = np.full((5, 3), 0.4)
    got = crc_threshold(L, np.array([0.1, 0.2, 0.3]), alpha=0.05)
    assert got.achieved is False
    assert got.lam == pytest.approx(0.1)         # the safest point on the grid
    assert got.bound > 0.05


def test_a_larger_alpha_never_gives_a_smaller_budget():
    rng = np.random.default_rng(2)
    L, _ = budget_loss_matrix(*_states(rng, 50), BETAS)
    lams = [crc_threshold(L, BETAS, alpha=a).lam for a in (0.01, 0.02, 0.05, 0.1, 0.3)]
    assert lams == sorted(lams)


def test_the_finite_sample_correction_shrinks_with_n():
    """B / (n + 1) is what makes the bound exact rather than asymptotic."""
    small = crc_threshold(np.full((4, 2), 0.1), np.array([0.1, 0.2]), alpha=1.0)
    large = crc_threshold(np.full((400, 2), 0.1), np.array([0.1, 0.2]), alpha=1.0)
    assert small.bound_curve[0] > large.bound_curve[0]
    assert large.bound_curve[0] == pytest.approx(0.1, abs=0.01)


def test_the_paper_orientation_is_available():
    """increasing=False is the published direction: the smallest lambda that clears."""
    L = np.array([[0.9, 0.3, 0.0], [0.9, 0.1, 0.0]])
    lam = np.array([0.5, 1.0, 1.5])
    n = 2
    bound = (n / (n + 1)) * L.mean(axis=0) + 1.0 / (n + 1)
    got = crc_threshold(L, lam, alpha=float(bound[1]), increasing=False)
    assert got.achieved and got.lam == pytest.approx(1.0)
    with pytest.raises(ValueError, match="non-increasing"):
        crc_threshold(np.array([[0.0, 0.5]]), np.array([0.1, 0.2]), alpha=1.0,
                      increasing=False)


# ------------------------------------------------------------- input guards


def test_losses_outside_the_declared_bound_are_refused():
    with pytest.raises(ValueError, match=r"\[0, B"):
        crc_threshold(np.array([[0.0, 1.4]]), np.array([0.1, 0.2]), alpha=0.5, B=1.0)


def test_non_finite_losses_are_refused():
    with pytest.raises(ValueError, match="finite"):
        crc_threshold(np.array([[0.0, np.nan]]), np.array([0.1, 0.2]), alpha=0.5)


def test_unsorted_lambdas_are_refused():
    with pytest.raises(ValueError, match="strictly increasing"):
        crc_threshold(np.zeros((2, 2)), np.array([0.3, 0.1]), alpha=0.5)


def test_shape_mismatch_is_named():
    with pytest.raises(ValueError, match="3 lambdas for 2 loss columns"):
        crc_threshold(np.zeros((2, 2)), np.array([0.1, 0.2, 0.3]), alpha=0.5)


# --------------------------------------------------- the guarantee itself


@pytest.mark.parametrize("alpha,miscal", [(0.05, 1.0), (0.05, 3.0), (0.02, 2.0)])
def test_the_calibrated_budget_controls_risk_on_a_held_out_document(alpha, miscal):
    """The claim, checked by simulation: calibrate beta on n documents, then score one
    unseen document at that beta.  Averaged over trials, its loss must not exceed alpha.

    ``miscal`` > 1 makes pi_hat over-confident, which is the case the budget alone cannot
    handle -- beta would promise errors it does not deliver -- and the case conformal
    calibration exists for.
    """
    rng = np.random.default_rng(7)
    n_cal, trials = 40, 300
    realised = []
    for _ in range(trials):
        L, _ = budget_loss_matrix(*_states(rng, n_cal + 1, miscal=miscal), BETAS)
        got = crc_threshold(L[:n_cal], BETAS, alpha=alpha)
        j = int(np.searchsorted(BETAS, got.lam))
        realised.append(L[n_cal, j])
    assert np.mean(realised) <= alpha, (
        f"E[L] = {np.mean(realised):.4f} exceeded alpha = {alpha}")


def test_an_overconfident_calibrator_is_given_a_smaller_budget():
    """Conformal calibration has to react to miscalibration; if it did not, it would be
    reporting the same beta whatever pi_hat was worth."""
    rng = np.random.default_rng(11)
    honest, _ = budget_loss_matrix(*_states(rng, 60, miscal=1.0), BETAS)
    rng = np.random.default_rng(11)
    cocky, _ = budget_loss_matrix(*_states(rng, 60, miscal=4.0), BETAS)
    a = crc_threshold(honest, BETAS, alpha=0.05)
    b = crc_threshold(cocky, BETAS, alpha=0.05)
    assert b.lam < a.lam


def test_the_result_round_trips_to_json():
    import json

    rng = np.random.default_rng(3)
    L, _ = budget_loss_matrix(*_states(rng, 20), BETAS)
    d = crc_threshold(L, BETAS, alpha=0.1).to_dict()
    assert json.loads(json.dumps(d))["lambda"] == d["lambda"]
    assert set(d) >= {"lambda", "alpha", "risk", "bound", "n_units", "B", "achieved"}
