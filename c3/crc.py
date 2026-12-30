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
bound still clears alpha.  The substitution is exact, including the side condition, which
becomes "the smallest budget on the grid must itself clear alpha" -- reported as
``achieved``, never assumed.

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

WHAT THE GUARANTEE DOES NOT COVER.  The loss is replayed on the teacher-forced states of
the traces, where the mask pattern is fixed.  A free-running decode chooses its own
trajectory, and a larger beta changes which states are ever visited, so these states are
not the ones a deployed decoder sees.  The bound is exact for the replay and is an
extrapolation to free-running generation; the fit/report split makes it honest about
documents, not about trajectories.  Any table quoting it has to say so.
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
    achieved: bool              # did any grid point clear alpha?
    grid: list = field(default_factory=list)
    risk_curve: list = field(default_factory=list)
    bound_curve: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"lambda": self.lam, "alpha": self.alpha, "risk": self.risk,
                "bound": self.bound, "n_units": self.n, "B": self.B,
                "achieved": self.achieved, "grid": list(self.grid),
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
    if not ok.any():
        # Even the safest budget on the grid cannot promise alpha.  The theorem's side
        # condition fails, so there is nothing to return but the safest point and a flag.
        j = 0 if increasing else lam.size - 1
        return CRCResult(float(lam[j]), float(alpha), float(risk[j]), float(bound[j]),
                         n, float(B), False, lam.tolist(), risk.tolist(), bound.tolist())
    idx = np.flatnonzero(ok)
    j = int(idx[-1] if increasing else idx[0])
    return CRCResult(float(lam[j]), float(alpha), float(risk[j]), float(bound[j]),
                     n, float(B), True, lam.tolist(), risk.tolist(), bound.tolist())


def budget_loss_matrix(p, agree, state_id, doc_id, betas) -> tuple[np.ndarray, np.ndarray]:
    """``(losses, docs)``: per document, the share of a step's eligible positions it
    commits wrongly, replayed at every budget in ``betas``.

    The ranking inside a state does not depend on beta, so the order is computed once and
    only the prefix length moves -- which is what makes the loss monotone.
    """
    from .decode.policies import _stable_order

    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(agree, dtype=np.float64)
    s = np.asarray(state_id)
    d = np.asarray(doc_id)
    betas = np.asarray(betas, dtype=np.float64)
    if np.any(np.diff(betas) <= 0):
        raise ValueError("betas must be strictly increasing")
    if not (p.size == y.size == s.size == d.size):
        raise ValueError("p, agree, state_id and doc_id must have the same length")

    docs, doc_inv = np.unique(d, return_inverse=True)
    # A state belongs to one document.  If ids were ever reused across documents the
    # states would silently merge and the units would stop being exchangeable.
    pairs = np.unique(np.stack([s, doc_inv], axis=1), axis=0)
    if pairs.shape[0] != np.unique(s).size:
        raise ValueError("a state_id spans more than one document; ids must be unique")
    totals = np.zeros((docs.size, betas.size))
    n_states = np.zeros(docs.size)

    order = np.argsort(s, kind="stable")
    for sl in np.split(np.arange(s.size), np.flatnonzero(np.diff(s[order])) + 1):
        rows = order[sl]
        pp, yy = p[rows], y[rows]
        o = _stable_order(pp)
        spent = np.cumsum(1.0 - pp[o])
        wrong = np.cumsum(1.0 - yy[o])
        # n(beta) for every beta at once; at least one position always commits.
        n = np.maximum(1, np.searchsorted(spent, betas, side="right"))
        di = doc_inv[rows[0]]
        totals[di] += wrong[n - 1] / pp.size
        n_states[di] += 1
    return totals / n_states[:, None], docs
