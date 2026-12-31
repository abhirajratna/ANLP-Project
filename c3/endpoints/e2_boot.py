"""Two-stage document bootstrap for E2: calibrator uncertainty included.

``e2.decompose`` holds pi_hat(l) and pi_hat(l, s) fixed while it resamples the
report documents, so its intervals are conditional on the fit half.  Here each
resample b reweights the documents of *both* halves (the fit-half and report-half
columns of the run's one resample matrix), refits both calibrators on the
reweighted fit half, and evaluates every term of the split (prop:split) on the reweighted report
half with the refitted calibrators.

A literal refit costs one isotonic and one IRLS fit over millions of rows per
resample.  Neither is needed, because a resample only changes document weights:

* **pi_hat(l)**: scores are cut once into fine bins, at ``n_bins`` quantiles of the
  fit half and of each pool size's winners.  A resample's isotonic fit is PAVA on the count-weighted sums of the
  per-document bin totals.
* **pi_hat(l, s)**: one Newton step from the full-sample optimum, using
  per-document scores and Hessians, and the first-order change it makes to the
  report half's probabilities.  Knots, features and column scales stay fixed.

Only the *change* from the full-sample calibrators goes through these
approximations: draw = conditional draw + change.  Point estimates are untouched,
and Delta(m) itself, which uses no calibrator, keeps its draws exactly.
:func:`exact_refit_draws` is the brute-force version, for checking.

The bootstrap covers sampling error in the calibrators, not their bias.  Two biases
matter.  A context model that cannot represent pi(l, s) is off by the same amount in
every resample.  And an isotonic pi_hat(l) set against a logistic pi_hat(l, s) puts
the difference between the two forms into the field term, which then reads high even
where the truth is zero; no width repairs that.  With a spline-logistic pi_hat(l) of
the context model's own form (``fit_on_half(own_form="spline")``) the forms cancel.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .. import DEFAULT_KNOTS, POOL_SIZES
from ..calibrators import (TAIL_KNOTS, ContextLogistic, IsotonicOwn, _features_exact, eligible_states,
                           pool_weights)
from ..frame import AnalysisFrame, PositionFrame
from ..logit import _sigmoid
from .e1 import _doc_idx, winner_rows
from .e2 import FieldDecomposition


def _pava(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted non-decreasing fit on an ordered grid; empty bins are interpolated."""
    ok = np.flatnonzero(w > 0)
    bw, by, bn = [], [], []
    for cw, cy in zip(w[ok].tolist(), y[ok].tolist()):
        cn = 1
        while bw and by[-1] * cw > cy * bw[-1]:
            cw += bw.pop()
            cy += by.pop()
            cn += bn.pop()
        bw.append(cw); by.append(cy); bn.append(cn)
    fitted = np.repeat(np.array(by) / np.array(bw), bn)
    return fitted if ok.size == w.size else np.interp(np.arange(w.size), ok, fitted)


def _own_shift(pos, w_fit, fit_rows, fit_d, C_fit, rows, rep_d, g, w_rep, G, C_rep, den, n_bins):
    """Per draw and pool size: mean change of pi_hat(l) over the winners."""
    ell = pos.ell[fit_rows]
    # Equal-mass bins of the fit half alone are coarse in the top tail, where the winners
    # of large pools sit, so every pool size adds its own winner quantiles.
    grid = np.linspace(0, 1, n_bins + 1)[1:-1]
    edges = np.unique(np.concatenate(
        [np.quantile(ell, grid)] + [np.quantile(pos.ell[rows[g == j]], grid) for j in range(G)]))
    K = edges.size + 1
    nf, nr, B = C_fit.shape[1], C_rep.shape[1], C_fit.shape[0]
    flat = fit_d * K + np.searchsorted(edges, ell, side="right")
    sw = np.bincount(flat, weights=w_fit, minlength=nf * K).reshape(nf, K)
    sy = np.bincount(flat, weights=w_fit * pos.agree[fit_rows], minlength=nf * K).reshape(nf, K)
    base = _pava(sy.sum(axis=0), sw.sum(axis=0))
    bw, by = C_fit @ sw, C_fit @ sy
    change = np.stack([_pava(by[b], bw[b]) for b in range(B)]) - base

    flat = (rep_d * G + g) * K + np.searchsorted(edges, pos.ell[rows], side="right")
    mass = np.bincount(flat, weights=w_rep, minlength=nr * G * K).reshape(nr, G, K)
    out = np.empty((B, G))
    for j in range(G):
        out[:, j] = np.einsum("bk,bk->b", C_rep @ mass[:, j], change) / den[:, j]
    return out


def _ctx_shift(pos, ctx: ContextLogistic, w_fit, fit_rows, fit_d, C_fit, rows, rep_d, g, w_rep, G,
               C_rep, den):
    """Per draw and pool size: mean change of pi_hat(l, s) over the winners.

    First order throughout.  The Newton step already has a second-order error, so adding
    only the curvature of the probabilities does not help; it made the change less accurate.
    """
    feats = _features_exact(pos, ctx.used)

    def design(r):
        return np.column_stack([np.ones(r.size), ctx._design(pos.ell[r], feats[r])])

    def by_doc(d, n):
        order = np.argsort(d, kind="stable")
        return np.split(order, np.searchsorted(d[order], np.arange(1, n)))

    # Column scales and total weight as in fit_fe_logit, so that the ridge term matches.
    p = ctx.beta.size + 1
    theta = np.r_[ctx.intercept, ctx.beta]
    nf, nr, B = C_fit.shape[1], C_rep.shape[1], C_fit.shape[0]
    n = fit_rows.size
    w_fit = w_fit * (n / w_fit.sum())
    s1, s2 = np.zeros(p), np.zeros(p)
    U, H = np.zeros((nf, p)), np.zeros((nf, p, p))
    for d, r in enumerate(by_doc(fit_d, nf)):
        X = design(fit_rows[r])
        s1 += X.sum(axis=0)
        s2 += (X * X).sum(axis=0)
        mu = _sigmoid(X @ theta)
        U[d] = X.T @ (w_fit[r] * (pos.agree[fit_rows[r]] - mu))
        H[d] = X.T @ (X * (w_fit[r] * mu * (1 - mu))[:, None])
    scale = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0))
    scale[scale <= 0] = 1.0
    scale[0] = 1.0
    ridge = np.full(p, ctx.ridge)
    ridge[0] = 0.0
    U /= scale
    H /= scale[:, None] * scale[None, :]
    c = C_fit * (nf / C_fit.sum(axis=1, keepdims=True))
    Hb = (c @ H.reshape(nf, -1)).reshape(B, p, p) + np.diag(ridge)
    # The score at the full-sample optimum is zero up to IRLS tolerance; subtracting
    # it makes the change exactly zero for the unweighted sample.
    Ub = (c - 1.0) @ U
    step = np.linalg.solve(Hb, Ub[:, :, None])[:, :, 0]

    grad = np.zeros((nr, G, p))
    for d, r in enumerate(by_doc(rep_d, nr)):
        X = design(rows[r]) / scale
        mu = _sigmoid(X @ (theta * scale))
        v = w_rep[r] * mu * (1 - mu)
        for j in range(G):
            s = g[r] == j
            grad[d, j] = v[s] @ X[s]
    out = np.empty((B, G))
    for j in range(G):
        out[:, j] = np.einsum("bp,bp->b", C_rep @ grad[:, j], step) / den[:, j]
    return out


def two_stage(dec: FieldDecomposition, pools: AnalysisFrame | None, pos: PositionFrame,
              own: IsotonicOwn | ContextLogistic, ctx: ContextLogistic, codes: np.ndarray, counts: np.ndarray,
              fit_docs, pos_mask: np.ndarray, fit_min_state_size: int = 1, method: str = "mc",
              pool_sizes=POOL_SIZES, min_state_size: int = 1,
              n_bins: int = 500) -> FieldDecomposition:
    """``dec`` with draws that also carry the refitting of both calibrators.

    ``dec`` must come from :func:`e2.decompose` on the same frames and ``counts``;
    ``own`` and ``ctx`` are the calibrators fitted on ``fit_docs`` with pool weights
    and ``fit_min_state_size``.  ``own`` may also be a ``ContextLogistic(features=())``, the
    spline-logistic pi_hat(l) of the same form as ``ctx``.  The first ``len(counts)`` draws of ``dec`` are used,
    so a shorter ``counts[:B]`` gives a cheaper two-stage interval.
    """
    if (own.beta if isinstance(own, ContextLogistic) else own.fit_) is None or ctx.beta is None:
        raise ValueError("both calibrators must be fitted")
    pos_mask = np.asarray(pos_mask, bool)
    in_fit = np.isin(pos.doc_id, np.asarray(list(fit_docs)))
    if np.any(in_fit & pos_mask):
        raise ValueError("two_stage needs disjoint fit and report documents")
    fit_rows = np.flatnonzero(in_fit & eligible_states(pos, fit_min_state_size))
    w_fit = pool_weights(pos.select(fit_rows))
    fcodes, fit_d = np.unique(pos.doc_id[fit_rows], return_inverse=True)

    rows, m, w = winner_rows(pools, pos, pos_mask, method=method, pool_sizes=pool_sizes,
                             min_state_size=min_state_size)
    levels, g = np.unique(m, return_inverse=True)
    if not np.array_equal(levels, dec.delta.levels):
        raise ValueError("dec was computed with other pool sizes")
    rcodes, rep_d = np.unique(pos.doc_id[rows], return_inverse=True)
    G = levels.size
    flat = rep_d * G + g
    doc_w = np.bincount(flat, weights=w, minlength=rcodes.size * G)
    w = w / doc_w[flat]                       # each document's mean, as grouped_doc_mean

    C_fit = counts[:, _doc_idx(fcodes, codes)].astype(np.float64)
    C_rep = counts[:, _doc_idx(rcodes, codes)].astype(np.float64)
    den = C_rep @ (doc_w.reshape(-1, G) > 0).astype(np.float64)
    if np.any(den == 0) or np.any(C_fit.sum(axis=1) == 0):
        raise ValueError("a resample has no fit or no report documents; too few documents")

    args = (w_fit, fit_rows, fit_d, C_fit, rows, rep_d, g, w, G, C_rep, den)
    d_own = (_ctx_shift(pos, own, *args) if isinstance(own, ContextLogistic)
             else _own_shift(pos, *args, n_bins))
    d_ctx = _ctx_shift(pos, ctx, *args)
    B = counts.shape[0]

    def shifted(est, change):
        return replace(est, draws=est.draws[:B] + change, _ci=None)

    out = FieldDecomposition(
        delta=shifted(dec.delta, 0.0), delta_own=shifted(dec.delta_own, -d_own),
        field=shifted(dec.field, d_own - d_ctx), residual=shifted(dec.residual, d_ctx),
        delta_ctx=shifted(dec.delta_ctx, -d_ctx))
    out.check_identity()
    return out


def exact_refit_draws(pools, pos, codes, counts, fit_docs, pos_mask, fit_min_state_size: int = 1,
                      n_knots: int = DEFAULT_KNOTS, interactions: bool = True, method: str = "mc",
                      pool_sizes=POOL_SIZES, min_state_size: int = 1,
                      own_form: str = "isotonic") -> dict:
    """Brute-force two-stage draws, one full refit per row of ``counts``.

    The reference for :func:`two_stage`; slow, so for tests and spot checks.  Knots
    are held at their full-sample values, as there.  Row selection and pool weights are
    shared with the fast version, so this does not check those.
    """
    from ..logit import fit_fe_logit
    from ..splines import Spline
    from ..stats import grouped_doc_mean

    fit_rows = np.flatnonzero(np.isin(pos.doc_id, np.asarray(list(fit_docs)))
                              & eligible_states(pos, fit_min_state_size))
    tr = pos.select(fit_rows)
    w0 = pool_weights(tr)
    feats, used = tr.field_features(ContextLogistic().features)
    sp = Spline.fit(tr.ell, n_knots=n_knots)
    sp_own = Spline.fit(tr.ell, n_knots=n_knots, tail=TAIL_KNOTS) if own_form == "spline_tail" else sp
    none = np.empty((len(tr), 0))

    def logistic(F, names, w, sp=sp):
        mod = ContextLogistic(interactions=interactions, spline=sp, used=names)
        fit = fit_fe_logit(tr.agree, mod._design(tr.ell, F), np.zeros(len(tr), np.int64), n_groups=1,
                           ridge_fe=0.0, ridge_beta=mod.ridge, weights=w * (w.size / w.sum()))
        mod.intercept, mod.beta = float(fit.alpha[0]), fit.beta
        return mod

    col = _doc_idx(tr.doc_id, codes)
    rows, m, w = winner_rows(pools, pos, pos_mask, method=method, pool_sizes=pool_sizes,
                             min_state_size=min_state_size)
    urows, inv = np.unique(rows, return_inverse=True)
    sub_ell, sub_feats = pos.ell[urows], _features_exact(pos, used)[urows]
    didx = _doc_idx(pos.doc_id[rows], codes)
    out = {k: [] for k in ("delta_own", "field", "residual", "delta_ctx")}
    for cb in counts:
        wb = w0 * cb[col]
        po = (IsotonicOwn().fit(tr.ell, tr.agree, wb).predict(sub_ell) if own_form == "isotonic"
              else logistic(none, [], wb, sp_own).predict_arrays(sub_ell))[inv]
        ctx = logistic(feats, used, wb)
        pc = _sigmoid(ctx.intercept + ctx._design(sub_ell, sub_feats) @ ctx.beta)[inv]
        c, a = pos.conf[rows], pos.agree[rows]
        for name, v in (("delta_own", c - po), ("field", po - pc), ("residual", pc - a),
                        ("delta_ctx", c - pc)):
            out[name].append(grouped_doc_mean(v, didx, codes.size, m, cb[None], weights=w).draws[0])
    return {k: np.array(v) for k, v in out.items()}
