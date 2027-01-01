"""Conformal Risk Control for C3b's step-risk budget (G1).

C3b commits the largest n with ``sum_{j<=n} (1 - pi_hat_(j)) <= beta``.  That makes beta
a *predicted* number of wrong commits per step, which is only a risk control if pi_hat
is honest -- and the committed prefix is drawn from the top of the ranking, exactly where
a calibrator is least constrained.  Conformal risk control replaces the prediction with a
finite-sample guarantee: pick beta on the fit half so that the risk on an exchangeable
unseen document is at most alpha, whatever pi_hat happens to be.

Angelopoulos, Bates, Fisch, Lei and Schuster (Conformal Risk Control, ICLR 2024) give,
for losses L_i(lambda) in (-inf, B] that are non-increasing and right-continuous in
lambda, with lambda_max achieving L_i <= alpha,

    lambda_hat = inf{ lambda : (n / (n + 1)) R_n(lambda) + B / (n + 1) <= alpha }
    =>  E[L_{n+1}(lambda_hat)] <= alpha,

over the n + 1 exchangeable units.  Our loss grows with beta rather than shrinking, so
lambda = -beta: the infimum becomes a supremum and we take the *largest* budget whose
bound still clears alpha.

THE GRID IS LOAD-BEARING, not a convenience.  Under that substitution our loss is
*left*-continuous in lambda, not right-continuous: ``n(beta)`` jumps at beta = spent_j
inclusive, because the rule uses ``searchsorted(..., side="right")``.  Right-continuity
enters the proof at exactly one step, to make the infimum attained; on a finite grid
fixed in advance the infimum is a minimum and is attained for free, so the theorem goes
through verbatim with Lambda = the grid.  Two consequences.  The grid must stay
data-independent -- derive it from observed losses and exchangeability breaks.  And
beta_hat must not be interpolated upwards between grid points, nor found by a continuous
optimiser: any beta <= beta_hat is covered, anything above it is not.

EXCHANGEABILITY IS A CONSTRAINT ON pi_hat, NOT JUST ON THE SPLIT.  Each L_i is a
functional of pi_hat, so if pi_hat is fitted on the same documents the budget is
calibrated on, the calibration losses are in-sample and an unseen document's are not:
not exchangeable, R_n optimistic, beta_hat too large.  ``scripts/fit_c3b_calibrator.py``
therefore fits the calibrator on one half of the fit half and calibrates beta on the
other, and freezes the half-fitted calibrator -- refitting on everything afterwards
because "more data is better" would calibrate beta for a pi_hat the decoder does not use
and reopen the hole.

``achieved`` IS NOT THE PAPER'S SIDE CONDITION.  That condition is pointwise --
L_i(beta_min) <= alpha for every unit, the unseen one included -- and its only role is
the empty-set fallback.  ``achieved`` instead says some grid point clears the bound,
which is a statement about the average plus B/(n + 1); neither implies the other.  The
asymmetry that matters: when ``achieved`` is true at a level fixed in advance, the
guarantee does not lean on the side condition.  (Reporting only the levels that turned
out achieved conditions on the calibration draw, which the theorem does not cover;
report every level asked for.)  When ``achieved`` is false the returned floor budget
carries a guarantee only if ``floor_risk_max <= alpha``, which is reported beside it and
is often false at small alpha.  Do not put an unachieved beta_hat in a table.

WHICH RISK.  The theorem needs L_i monotone in lambda, and the obvious quantity is not.
The error rate *among committed tokens* can fall as beta grows -- a step that commits one
wrong token out of two is at 0.5, and widening to eight correct ones takes it to 0.125 --
and on simulated states it is non-monotone in roughly three quarters of them.  Using it
would void the guarantee silently.  ``budget_loss_matrix`` therefore scores

    L_i(beta) = mean over the document's states of  (wrong commits) / (eligible positions)

whose denominator does not move with beta.  The committed set at a larger budget is a
superset of the smaller one -- the ranking is fixed and only the prefix length grows --
so the numerator is non-decreasing and L_i lies in [0, 1], giving B = 1 and the tightest
finite-sample correction available.  It reads as the share of a step's maskable positions
that the decoder fills wrongly.

WHAT THE GUARANTEE DOES NOT COVER.  Three things, all of which belong beside any beta_hat
that reaches a table.

The states are not a decoder's.  The loss is replayed on the teacher-forced states of the
traces, where the mask pattern is fixed.  A free-running decode chooses its own
trajectory, and a larger beta changes which states are ever visited.  The bound is exact
for the replay and an extrapolation to generation; the fit/report split makes it honest
about documents, not about trajectories.

The states are a mixture of arms.  The traces record every step of the k=2, k=4 and k=8
``topk_conf`` trajectories, so a k=2 run contributes about four times the states of a
k=8 one and each document's mean is dominated by k=2.  The guarantee is for that
k-weighted mixture, not for any single arm.

The controlled quantity is a macro average.  It is the mean over documents of the mean
over that document's states of wrong/eligible -- not the corpus-wide share of eligible
positions filled wrongly, which would weight documents by how many states and positions
they have.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CRCResult:
    """The calibrated budget and everything needed to check it."""

    lam: float
    alpha: float
    risk: float                 # R_n at lam, on the calibration units
    bound: float                # (n / (n + 1)) R_n(lam) + B / (n + 1)
    n: int
    B: float
    achieved: bool              # did any grid point clear the bound?
    floor_risk_max: float = float("nan")      # max_i L_i at the safest grid lambda
    floor_frac_above_alpha: float = float("nan")   # share of units above alpha there
    grid: list = field(default_factory=list)
    risk_curve: list = field(default_factory=list)
    bound_curve: list = field(default_factory=list)

    @property
    def side_condition_holds(self) -> bool:
        """The paper's own condition: every unit clears alpha at the safest lambda.

        Only needed when ``achieved`` is false, which is when the returned lambda is the
        empty-set fallback.  ``achieved`` is a statement about the average plus
        B/(n + 1) and does not imply this one, nor the other way round.
        """
        return bool(self.floor_risk_max <= self.alpha)

    @property
    def usable(self) -> bool:
        """Is there a guarantee behind ``lam``?  Consumers should refuse when not."""
        return bool(self.achieved or self.side_condition_holds)

    def to_dict(self) -> dict:
        return {"lambda": self.lam, "alpha": self.alpha, "risk": self.risk,
                "bound": self.bound, "n_units": self.n, "B": self.B,
                "achieved": self.achieved, "usable": self.usable,
                "side_condition_holds": self.side_condition_holds,
                "floor_risk_max": self.floor_risk_max,
                "floor_frac_above_alpha": self.floor_frac_above_alpha,
                "grid": list(self.grid),
                "risk_curve": list(self.risk_curve), "bound_curve": list(self.bound_curve)}


def crc_threshold(losses, lambdas, alpha: float, B: float = 1.0,
                  increasing: bool = True) -> CRCResult:
    """The largest (or smallest) grid lambda whose CRC bound clears ``alpha``.

    ``losses`` is (n units, n lambdas); a unit is whatever the split makes exchangeable,
    which here is a document.  ``increasing`` says the loss grows with lambda, as it does
    for a budget; pass False for the paper's own orientation.

    Monotonicity is checked rather than trusted: it is the theorem's hypothesis, it is
    easy to break by redefining the loss, and breaking it costs nothing visible at the
    point of the mistake.
    """
    L = np.asarray(losses, dtype=np.float64)
    if L.ndim != 2:
        raise ValueError(f"losses must be (units, lambdas), got shape {L.shape}")
    lam = np.asarray(lambdas, dtype=np.float64)
    if lam.size != L.shape[1]:
        raise ValueError(f"{lam.size} lambdas for {L.shape[1]} loss columns")
    if lam.size == 0 or L.shape[0] == 0:
        raise ValueError("need at least one unit and one lambda")
    if np.any(np.diff(lam) <= 0):
        raise ValueError("lambdas must be strictly increasing")
    if not np.all(np.isfinite(L)):
        raise ValueError("losses must be finite")
    if np.any(L > B + 1e-12) or np.any(L < -1e-12):
        raise ValueError(f"losses must lie in [0, B={B}]; got [{L.min()}, {L.max()}]")
    step = np.diff(L, axis=1)
    worst = float(step.min() if increasing else -step.max()) if step.size else 0.0
    if worst < -1e-9:
        raise ValueError(
            f"losses must be non-{'de' if increasing else 'in'}creasing in lambda "
            f"(worst step {worst:.3g}); conformal risk control has no guarantee without "
            f"it -- see the module docstring on why the committed-token error rate "
            f"cannot be used here")

    n = L.shape[0]
    risk = L.mean(axis=0)
    bound = (n / (n + 1.0)) * risk + B / (n + 1.0)
    ok = bound <= alpha
    # The safest lambda on the grid, where the empty-set fallback lands.  The paper's
    # side condition is about the losses there pointwise, not about their average, so
    # both are recorded and the caller decides.
    floor = 0 if increasing else lam.size - 1
    floor_max = float(L[:, floor].max())
    floor_frac = float((L[:, floor] > alpha).mean())

    def _result(j: int, achieved: bool) -> CRCResult:
        return CRCResult(float(lam[j]), float(alpha), float(risk[j]), float(bound[j]),
                         n, float(B), achieved, floor_max, floor_frac,
                         lam.tolist(), risk.tolist(), bound.tolist())

    if not ok.any():
        # No grid point clears the bound, so lambda_hat is the empty-set fallback.
        # Whether that carries a guarantee is exactly the side condition.
        return _result(floor, False)
    idx = np.flatnonzero(ok)
    return _result(int(idx[-1] if increasing else idx[0]), True)


def state_units(doc_id, state_id) -> np.ndarray:
    """``unit[i]``: which ``(document, state)`` pair row i belongs to, numbered from zero.

    A state id names a state only inside its document.  A sharded collection -- G3 takes
    its block-decoded traces in shards -- numbers states from zero in every shard, so
    concatenating two of them makes ids collide across documents.  Grouping by the id
    alone then merges one shard's state into another's, averages two canvases into one
    unit, and leaves the second document short of the states it owns.

    Two states of one document sharing an id stay indistinguishable; no grouping can
    separate those, so that remains a property the traces have to carry.
    """
    d = np.asarray(np.unique(doc_id, return_inverse=True)[1]).ravel().astype(np.int64)
    s = np.asarray(np.unique(state_id, return_inverse=True)[1]).ravel().astype(np.int64)
    if d.size != s.size:
        raise ValueError(f"doc_id and state_id must have the same length; "
                         f"got {d.size} and {s.size}")
    if not d.size:
        return np.zeros(0, np.int64)
    # Encoded as one integer rather than a 2-D ``np.unique``: the shape numpy returns
    # for an ``axis=0`` inverse has changed between versions, and a wrong shape here
    # would mis-group rows without raising.
    pair = s * np.int64(int(d.max()) + 1) + d
    return np.asarray(np.unique(pair, return_inverse=True)[1]).ravel().astype(np.int64)


def cutoff(lam):
    """The cutoff tau of ``C3bCut`` at the grid value ``lam``: both the loss and the decoder's setting use this one."""
    return 1.0 - lam


def budget_loss_matrix(p, agree, state_id, doc_id, betas, adj: float = 0.0,
                       position=None, cut: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """``(losses, docs)``: per document, the share of a step's eligible positions it
    commits wrongly, replayed at every budget in ``betas``.

    The ranking inside a state does not depend on beta, so the order is computed once and
    only the prefix length moves -- which is what makes the loss monotone.

    A state is the pair ``(doc_id, state_id)``: a sharded run numbers its states from
    zero in each shard, so the id alone does not name one.

    ``adj`` > 0 replays ``budget_greedy``, whose order needs every row's sequence ``position``.
    That order does not depend on beta either, so the loss stays monotone.

    ``cut`` replays the rule without a budget: every position with pi_hat >= ``cutoff(lam)`` for the values ``lam``
    of ``betas``, so a larger one still commits more.
    """
    from .decode.policies import _stable_order, budget_greedy

    if adj and cut:
        raise ValueError("the rule with a cutoff has no neighbour cost")
    if adj and position is None:
        raise ValueError("a neighbour cost needs the positions")

    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(agree, dtype=np.float64)
    s = np.asarray(state_id)
    d = np.asarray(doc_id)
    betas = np.asarray(betas, dtype=np.float64)
    if np.any(np.diff(betas) <= 0):
        raise ValueError("betas must be strictly increasing")
    if not (p.size == y.size == s.size == d.size):
        raise ValueError("p, agree, state_id and doc_id must have the same length")
    # A pi_hat outside [0, 1] makes the running cost non-monotone and searchsorted
    # meaningless; crc_threshold would then report a monotonicity failure whose cause is
    # three functions away.  Catch it where it is introduced.
    if p.size and (p.min() < 0.0 or p.max() > 1.0):
        raise ValueError(f"pi_hat must lie in [0, 1]; got [{p.min()}, {p.max()}]")
    if y.size and not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("agree must be 0 or 1; the loss counts wrong commits")

    def greedy(pp, at):
        by = np.argsort(at, kind="stable")      # the decoder lists a block left to right; ties follow that
        o, _, _, spent = budget_greedy(pp[by], at[by], np.inf, adj, full=True)
        return by[o], spent

    docs, doc_inv = np.unique(d, return_inverse=True)
    totals = np.zeros((docs.size, betas.size))
    n_states = np.zeros(docs.size)
    if not s.size:
        return totals, docs

    doc_inv = np.asarray(doc_inv).ravel()
    unit = state_units(d, s)    # the (document, state) pair, not the state id alone
    order = np.argsort(unit, kind="stable")
    for sl in np.split(np.arange(unit.size), np.flatnonzero(np.diff(unit[order])) + 1):
        rows = order[sl]
        pp, yy = p[rows], y[rows]
        if adj:
            o, spent = greedy(pp, np.asarray(position)[rows])
        else:
            o = _stable_order(pp)
            spent = np.cumsum(1.0 - pp[o])
        wrong = np.cumsum(1.0 - yy[o])
        # n(beta) for every beta at once; at least one position always commits.
        n = np.maximum(1, np.searchsorted(-pp[o], -cutoff(betas), side="right") if cut else
                       np.searchsorted(spent, betas, side="right"))
        di = doc_inv[rows[0]]
        totals[di] += wrong[n - 1] / pp.size
        n_states[di] += 1
    return totals / n_states[:, None], docs
