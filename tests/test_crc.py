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


def test_relabelling_each_document_s_states_from_zero_changes_nothing():
    """A state id names a state only inside its document.  Two shards of one G3 run
    each number their states from zero, so concatenating them makes ids collide across
    documents -- and grouping by the id alone would then average two documents'
    positions into a single unit.  Grouping by the pair makes the loss invariant to
    the numbering, which is the property a sharded run needs."""
    rng = np.random.default_rng(5)
    p, y, sid, did = _states(rng, 6, states_per_doc=3)
    local = np.zeros_like(sid)
    for doc in np.unique(did):
        m = did == doc
        local[m] = np.unique(sid[m], return_inverse=True)[1]
    assert np.unique(local).size < np.unique(sid).size, "the premise of this test is gone"
    want, docs_want = budget_loss_matrix(p, y, sid, did, BETAS)
    got, docs_got = budget_loss_matrix(p, y, local, did, BETAS)
    assert np.array_equal(docs_want, docs_got)
    assert np.allclose(got, want)


def test_a_state_id_shared_by_two_documents_scores_both_of_them():
    """What grouping by the id alone costs, concretely: the merged unit is credited to
    whichever document owns its first row, and the other is left with no states at all
    -- a nan in the loss matrix, or a ValueError before this grouping existed.  Neither
    is the answer.  Both documents have a state here, and each is scored on its own."""
    p = np.array([0.99, 0.99, 0.5, 0.5])
    y = np.array([1.0, 1.0, 0.0, 0.0])
    sid = np.array([0, 0, 0, 0])
    did = np.array([0, 0, 1, 1])
    L, docs = budget_loss_matrix(p, y, sid, did, BETAS)
    assert docs.tolist() == [0, 1]
    assert np.all(np.isfinite(L)), "a document lost its states to the other one"
    assert np.all(L[0] == 0.0), "doc 0 commits nothing wrongly at any budget"
    assert L[1][-1] > 0.0, "doc 1 commits wrongly and should say so"


def test_two_states_of_one_document_still_may_not_share_an_id():
    """The pair rescues ids reused ACROSS documents.  Two distinct states of the SAME
    document sharing an id are still indistinguishable from one state, and no grouping
    can separate them -- so this is a property of the traces, not of this function."""
    p = np.array([0.9, 0.9]); y = np.array([1.0, 1.0])
    L, docs = budget_loss_matrix(p, y, np.array([0, 0]), np.array([0, 0]), BETAS)
    assert docs.size == 1 and L.shape == (1, BETAS.size)


def test_no_rows_give_no_documents_rather_than_an_index_error():
    """A filter -- ``--active-block-only`` on a split with no eligible rows, say -- can
    hand this an empty table.  Nothing to average is not a crash."""
    e = np.array([], dtype=float)
    L, docs = budget_loss_matrix(e, e, e.astype(np.int64), e.astype(np.int64), BETAS)
    assert L.shape == (0, BETAS.size) and docs.size == 0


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
    L, _ = budget_loss_matrix(*_states(rng, 400), BETAS)
    got = [crc_threshold(L, BETAS, alpha=a) for a in (0.02, 0.05, 0.1, 0.3)]
    lams = [g.lam for g in got]
    assert lams == sorted(lams)
    # At 50 documents every tight alpha returned the floor and the ordering held
    # vacuously; with enough documents each level must actually clear and move.
    assert all(g.achieved for g in got)
    assert lams[0] < lams[-1]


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


@pytest.mark.parametrize("alpha,miscal,n_cal", [(0.05, 1.0, 40), (0.05, 3.0, 40),
                                                (0.02, 2.0, 200)])
def test_the_calibrated_budget_controls_risk_on_a_held_out_document(alpha, miscal, n_cal):
    """The claim, checked by simulation: calibrate beta on n documents, then score one
    unseen document at that beta.  Averaged over trials, its loss must not exceed alpha.

    ``miscal`` > 1 makes pi_hat over-confident, which is the case the budget alone cannot
    handle -- beta would promise errors it does not deliver -- and the case conformal
    calibration exists for.
    """
    rng = np.random.default_rng(7)
    trials = 300
    realised, achieved = [], []
    for _ in range(trials):
        L, _ = budget_loss_matrix(*_states(rng, n_cal + 1, miscal=miscal), BETAS)
        got = crc_threshold(L[:n_cal], BETAS, alpha=alpha)
        j = int(np.searchsorted(BETAS, got.lam))
        realised.append(L[n_cal, j])
        achieved.append(got.achieved)
    # Without this the test can pass through the empty-set fallback, which exercises
    # nothing: B/(n+1) alone exceeds alpha whenever n is small and alpha tight, so no
    # grid point can clear for any data and beta_hat is always the floor.
    # A hard draw may legitimately fall back; what this rules out is the degenerate
    # case, where B/(n+1) alone exceeds alpha so NO draw can ever clear.
    assert np.mean(achieved) > 0.9, (
        f"only {sum(achieved)}/{trials} runs cleared the bound; B/(n+1) = "
        f"{1/(n_cal+1):.4f} against alpha = {alpha}")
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
    assert a.achieved and b.achieved, "a floor fallback would pass this vacuously"
    assert b.lam < a.lam


def test_the_result_round_trips_to_json():
    import json

    rng = np.random.default_rng(3)
    L, _ = budget_loss_matrix(*_states(rng, 20), BETAS)
    d = crc_threshold(L, BETAS, alpha=0.1).to_dict()
    assert json.loads(json.dumps(d))["lambda"] == d["lambda"]
    assert set(d) >= {"lambda", "alpha", "risk", "bound", "n_units", "B", "achieved"}


# ------------------------------- the leak a stubbed pi_hat cannot show


def _fitted_losses(rng, n_docs, leak: bool, n_noise: int = 6, betas=BETAS):
    """Losses on ONE fixed set of documents, from a calibrator that either saw them or not.

    Every other test here draws pi_hat exogenously, independent of the calibration data,
    which is exactly the case where the in-sample/out-of-sample distinction does not
    exist -- so none of them could have caught a calibrator fitted on the documents its
    budget is calibrated on.  This builds the real thing, and varies only the fit: the
    scored documents are the same either way, or the comparison would be measuring which
    documents were drawn rather than whether the fit saw them.

    The features are pure noise, so anything the fit extracts from them is overfitting.
    """
    from c3.calibrators import PositionLogistic

    p, y, sid, did = _states(rng, 2 * n_docs, states_per_doc=6, width=10)
    q = np.clip(p, 1e-6, 1 - 1e-6)
    ell = np.log(q / (1 - q))
    names = tuple(f"noise{i}" for i in range(n_noise))
    feats = {n: rng.normal(size=p.size) for n in names}
    docs = np.unique(did)
    scored, other = docs[:n_docs], docs[n_docs:]
    m_fit = np.isin(did, scored if leak else other)
    m = np.isin(did, scored)

    cal = PositionLogistic(position_features=names, field_features=())
    cal.fit(ell[m_fit], y[m_fit], {k: v[m_fit] for k, v in feats.items()})
    p_hat = cal.predict_arrays(ell[m], {k: v[m] for k, v in feats.items()})
    return budget_loss_matrix(p_hat, y[m], sid[m], did[m], betas)[0]


def test_an_in_sample_calibrator_makes_the_calibration_risk_look_better_than_it_is():
    """The defect split conformal exists to remove, made visible.

    Scoring a fitted calibrator on its own training documents understates the risk, so
    the bound clears at a larger budget than an honest split allows.  That inflation is
    what would break the guarantee, and it is invisible to every stubbed-pi_hat test.
    """
    leaky, clean = [], []
    for seed in range(15):
        leaky.append(crc_threshold(_fitted_losses(np.random.default_rng(seed), 20, True),
                                   BETAS, alpha=0.05).risk)
        clean.append(crc_threshold(_fitted_losses(np.random.default_rng(seed), 20, False),
                                   BETAS, alpha=0.05).risk)
    wins = sum(a < b for a, b in zip(leaky, clean))
    assert np.mean(leaky) < np.mean(clean), (
        f"in-sample risk {np.mean(leaky):.5f} was not below held-out "
        f"{np.mean(clean):.5f} ({wins}/15 draws); if this ever fails the optimism "
        f"argument for split conformal needs rechecking")
    assert wins >= 10, f"only {wins}/15 draws showed the optimism"


def test_a_calibrator_that_never_saw_the_calibration_documents_still_controls_risk():
    """The honest construction, end to end with a real fit: calibrate on documents the
    calibrator did not see, then score a further unseen one."""
    from c3.calibrators import PositionLogistic

    rng = np.random.default_rng(5)
    alpha, realised = 0.05, []
    for _ in range(60):
        p, y, sid, did = _states(rng, 300, states_per_doc=6, width=10)
        ell = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        feats = {"margin": rng.uniform(0, 1, p.size), "entropy": rng.uniform(0, 5, p.size)}
        docs = np.unique(did)
        model, calib, test = docs[:100], docs[100:299], docs[299:]
        m = np.isin(did, model)
        cal = PositionLogistic(position_features=("margin", "entropy"), field_features=())
        cal.fit(ell[m], y[m], {k: v[m] for k, v in feats.items()})

        def losses(keep):
            k = np.isin(did, keep)
            ph = cal.predict_arrays(ell[k], {n: v[k] for n, v in feats.items()})
            return budget_loss_matrix(ph, y[k], sid[k], did[k], BETAS)[0]

        got = crc_threshold(losses(calib), BETAS, alpha=alpha)
        realised.append(losses(test)[0, int(np.searchsorted(BETAS, got.lam))])
    assert np.mean(realised) <= alpha
