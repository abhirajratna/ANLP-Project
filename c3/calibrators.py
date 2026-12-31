"""The two calibrators behind E2 (plan v2 T6) and C3a (T11).

``IsotonicOwn`` estimates pi(l) = Pr(a=1 | l), the ordinary calibration curve,
from a token's own confidence only.  ``ContextLogistic`` estimates pi(l, s) by
adding per-state field features (the median confidence of the state's masked
positions, the mask rate, |M| and the step).  prop:split splits the committed-token
gap into E_m[sigma(l) - pi(l)] plus the field term E_m[pi(l) - pi(l, s)], and
these two fits are the plug-in estimates of pi(l) and pi(l, s).

Both are fitted on one set of documents and applied to another.  Fitting and
reporting on the same documents would let the isotonic curve chase the very
winners it is meant to predict and pull the field term towards zero.

Both are fitted with *pool weights* by default: each position counts
1 / (|state| x states in its document).  That is the population the endpoints
average over -- pools are drawn per state and documents are weighted equally --
and the decomposition is only exact at m=1 (field term = 0) when pi_hat(l) and
pi_hat(l, s) are calibrated for that same population.  Weighting every position
equally instead lets large states (high mask rates) dominate the fit; when the
field features track state size, as mask rate does, the m=1 field term then
comes out nonzero by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import DEFAULT_KNOTS
from .frame import FIELD_FEATURES, PositionFrame
from .logit import _sigmoid, fit_fe_logit
from .metrics import IsotonicFit, isotonic_fit
from .splines import Spline


def pool_weights(pos: PositionFrame) -> np.ndarray:
    """1 / (|state| x number of states in the document), per position.

    Every document then carries total weight 1 and every state within a document
    the same share -- the weighting the pooled endpoints use.
    """
    s_idx, n_states = pos.state_index
    n_in_state = np.bincount(s_idx, minlength=n_states)[s_idx].astype(np.float64)
    first = np.zeros(n_states, dtype=np.int64)
    first[s_idx[::-1]] = np.arange(len(pos))[::-1]
    doc_of_state = pos.doc_id[first]
    docs, inv = np.unique(doc_of_state, return_inverse=True)
    states_per_doc = np.bincount(inv)[inv]            # per state
    return 1.0 / (n_in_state * states_per_doc[s_idx])


def eligible_states(pos: PositionFrame, min_state_size: int = 1) -> np.ndarray:
    """Per position: does its state have at least ``min_state_size`` masked positions?

    With the endpoints' ``min_state_size`` this selects the states Delta(m) averages
    over (``assemble.frame_from_arrays``).  Calibrators fitted on that population make
    the m=1 field and third terms zero in expectation; fitted on all states they do not.
    """
    if min_state_size <= 1:
        return np.ones(len(pos), dtype=bool)
    s_idx, n_states = pos.state_index
    return np.bincount(s_idx, minlength=n_states)[s_idx] >= min_state_size


@dataclass
class IsotonicOwn:
    """pi_hat(l): non-decreasing in the token's own confidence log-odds."""

    fit_: IsotonicFit | None = None

    def fit(self, ell: np.ndarray, agree: np.ndarray,
            weights: np.ndarray | None = None) -> "IsotonicOwn":
        self.fit_ = isotonic_fit(ell, agree, weights)
        return self

    def predict(self, ell: np.ndarray) -> np.ndarray:
        if self.fit_ is None:
            raise RuntimeError("IsotonicOwn is not fitted")
        return self.fit_.predict(ell)

    def to_dict(self) -> dict:
        return {"kind": "isotonic_own", **self.fit_.to_dict()}


@dataclass
class ContextLogistic:
    """pi_hat(l, s) = sigma(alpha + f(l) + g(s) @ gamma [+ l * g(s) @ delta]).

    ``f`` is the same restricted cubic spline as Eq. 2, with knots frozen on the
    fit documents; ``g(s)`` are the per-state field features.  Features that are
    constant in the fit data are dropped (their names are recorded), and a small
    ridge keeps the fit finite when mask rate, |M| and step are nearly collinear,
    as they are on fixed-length text.

    ``interactions=True`` (the default) adds l x feature terms, so the slope of
    the calibration curve can differ between states, not just its level.  Plan v2
    T6(2) writes the additive model, kept as ``interactions=False``.  The
    interacted form is the default because noise whose scale varies by state --
    the mechanism behind the field term -- changes the *slope* of pi(l, s), and an
    additive fit then misstates pi(l, s) exactly where large-m winners sit.  On
    ``c3.sim.positions`` 'context' the additive fit inflates the m=32 field term
    about fourfold, and the prop:select residual E_m[pi_hat(l, s) - a] exposes it
    (-0.028 additive vs -0.007 interacted).  Which form is pre-registered is a
    team decision; report the residual either way, as a specification check.
    """

    features: tuple = FIELD_FEATURES
    n_knots: int = DEFAULT_KNOTS
    ridge: float = 1e-4
    interactions: bool = True
    tail_knots: tuple = ()        # quantiles of extra knots above the default ones (deviation 24)
    spline: Spline | None = None
    used: list = field(default_factory=list)
    intercept: float = 0.0
    beta: np.ndarray | None = None
    converged: bool = False
    feature_ranges: dict | None = None    # name -> {"min", "max"} over the fit states, if recorded

    def _design(self, ell: np.ndarray, X_field: np.ndarray) -> np.ndarray:
        cols = [self.spline.transform(ell)]
        if X_field.size:
            cols.append(X_field)
            if self.interactions:
                cols.append(ell[:, None] * X_field)
        return np.column_stack(cols)

    def fit(self, pos: PositionFrame, weights: np.ndarray | None = None) -> "ContextLogistic":
        X_field, self.used = pos.field_features(self.features)
        self.spline = Spline.fit(pos.ell, n_knots=self.n_knots, tail=self.tail_knots)
        X = self._design(pos.ell, X_field)
        if weights is not None:
            # Rescale to mean 1 so the ridge keeps the same strength.
            weights = np.asarray(weights, dtype=np.float64)
            weights = weights * (weights.size / weights.sum())
        names = self.spline.names() + list(self.used)
        if self.interactions and self.used:
            names += [f"ell*{u}" for u in self.used]
        res = fit_fe_logit(pos.agree, X, np.zeros(len(pos), dtype=np.int64), n_groups=1,
                           names=names, ridge_fe=0.0, ridge_beta=self.ridge, weights=weights)
        self.intercept = float(res.alpha[0])
        self.beta = res.beta
        self.converged = bool(res.converged)
        return self

    def predict(self, pos: PositionFrame | np.ndarray) -> np.ndarray:
        """pi_hat for every row.  Without features a plain ell array will do, as in
        :meth:`IsotonicOwn.predict`."""
        if self.beta is None:
            raise RuntimeError("ContextLogistic is not fitted")
        if not isinstance(pos, PositionFrame):
            return self.predict_arrays(pos)        # raises if a feature is needed
        X_field, used = pos.field_features(self.used)
        if used != list(self.used):
            # A feature that varied in the fit documents is constant here; it
            # still has a coefficient, so evaluate it rather than dropping it.
            X_field = _features_exact(pos, self.used)
        eta = self.intercept + self._design(pos.ell, X_field) @ self.beta
        return _sigmoid(eta)

    def predict_arrays(self, ell: np.ndarray, field: dict | None = None) -> np.ndarray:
        """pi_hat from raw arrays: ``field`` maps each used feature name to a value
        or an array broadcastable to ``ell`` (what a decoder has at a step)."""
        if self.beta is None:
            raise RuntimeError("ContextLogistic is not fitted")
        ell = np.asarray(ell, dtype=np.float64)
        field = field or {}
        missing = [n for n in self.used if n not in field]
        if missing:
            raise KeyError(f"field features {missing} are needed by this calibrator")
        X = (np.column_stack([np.broadcast_to(np.asarray(field[n], dtype=np.float64), ell.shape)
                              for n in self.used]) if self.used else np.empty((ell.size, 0)))
        return _sigmoid(self.intercept + self._design(ell, X) @ self.beta)

    def to_dict(self) -> dict:
        d = {"kind": "context_logistic", "features": list(self.used),
             "interactions": self.interactions,
             "knots": self.spline.knots.tolist(), "intercept": self.intercept,
             "beta": self.beta.tolist(), "converged": self.converged}
        if self.feature_ranges is not None:
            d["feature_ranges"] = self.feature_ranges
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ContextLogistic":
        if d.get("kind") != "context_logistic":
            raise ValueError(f"not a context logistic: kind={d.get('kind')!r}")
        knots = np.asarray(d["knots"], dtype=np.float64)
        return cls(features=tuple(d["features"]), n_knots=knots.size,
                   interactions=bool(d["interactions"]), spline=Spline(knots),
                   used=list(d["features"]), intercept=float(d["intercept"]),
                   beta=np.asarray(d["beta"], dtype=np.float64), converged=bool(d["converged"]),
                   feature_ranges=d.get("feature_ranges"))

    @classmethod
    def load(cls, path) -> "ContextLogistic":
        """A calibrator saved by ``scripts/fit_c3a_calibrator.py`` (its ``calibrator`` entry)
        or a bare ``to_dict()`` JSON."""
        import json
        from pathlib import Path

        d = json.loads(Path(path).read_text())
        return cls.from_dict(d.get("calibrator", d))


DECODE_FEATURES = ("median_ell", "mask_rate", "log_n_masked")
"""The field features a decoder can compute at a step, defined as in the traces.  ``step``
is left out: a trace's step counts teacher-forced commits of k tokens, a free-running
decoder's does not."""


def state_field_features(ell_masked: np.ndarray, n_masked: int, region_size: int) -> dict:
    """The decode-time field features of one state, as the traces define them
    (``c3.traces.masks.MaskedState.rate``, ``PositionFrame``): the median ell over every
    masked position, the masked share of the maskable region, and log |M|."""
    return {"median_ell": float(np.median(np.asarray(ell_masked, dtype=np.float64))),
            "mask_rate": float(n_masked) / float(region_size),
            "log_n_masked": float(np.log(max(int(n_masked), 1)))}


BLOCK_FEATURES = ("block_median_ell", "block_mask_rate", "log_n_eligible", "block_progress")
"""The keys ``block_field_features`` returns, so a policy can tell which of a
calibrator's features need the active block rather than the whole region."""


def block_field_features(ell_eligible: np.ndarray, n_eligible: int, block_size: int,
                         block: int, n_blocks: int) -> dict:
    """The same field features read over the ACTIVE BLOCK rather than the whole region.

    C3a's calibrator was fitted on traces with no blocks, so its ``mask_rate`` is the share
    of the whole generated region still masked.  Under block decoding that number is
    dominated by the blocks not yet started: on a 256-token canvas in blocks of 32, block 0
    begins at 0.875 and block 4 at 0.5, even though every token of the active block is
    masked in both cases.  Anything keyed on the region-wide rate therefore reads the
    position in the canvas, not how unanchored the block being decoded is.

    These are the block-local counterparts, so a policy can tell the two apart:
    ``block_mask_rate`` is 1.0 at the first step of any block and falls to 0 as the block
    fills, independently of where the block sits.  ``block_progress`` keeps the canvas
    position that ``mask_rate`` used to carry, so neither signal is lost.
    """
    ell = np.asarray(ell_eligible, dtype=np.float64)
    return {"block_median_ell": float(np.median(ell)) if ell.size else float("nan"),
            "block_mask_rate": float(n_eligible) / float(max(int(block_size), 1)),
            "log_n_eligible": float(np.log(max(int(n_eligible), 1))),
            "block_progress": float(block) / float(max(int(n_blocks), 1))}


STRUCTURAL_FEATURES = ("log_dist_unmasked", "block_rel_pos")
"""Where an eligible position sits, rather than what its distribution looks like.

``margin`` and ``entropy`` are both read off the same marginal as ``ell``, and ell is
exactly logit(p_top1), so they add little the ranking did not already have.  These two
say something the marginal cannot: how far the slot is from any already-decided token,
and where it falls in the block being filled.  Both cost zero forward passes.
"""


CHANGE_FEATURES = ("delta_ell", "top1_changed", "no_prev")
"""How a position's prediction moved since the previous step, at no extra forward pass.  A position
with no previous step (step 0) has ``no_prev`` 1 and the other two 0."""


def change_features(ell, top1, prev_ell, prev_top1) -> dict:
    """``CHANGE_FEATURES`` from this step's and the previous step's values; ``prev_ell`` is NaN
    where the position was not scored before."""
    prev = np.asarray(prev_ell, dtype=np.float64)
    none = np.isnan(prev)
    return {"delta_ell": np.where(none, 0.0, np.asarray(ell, dtype=np.float64) - prev),
            "top1_changed": (~none & (np.asarray(top1) != np.asarray(prev_top1))).astype(np.float64),
            "no_prev": none.astype(np.float64)}


def distance_to_visible(masked) -> np.ndarray:
    """Per slot: distance to the nearest unmasked slot; the sequence length if there is none.

    The decode-time twin of ``c3.controls.distance_to_unmasked``, which a trace analysis
    derives from the rows of a state (a state's rows are exactly its masked positions).
    A decoder has the mask itself -- ``x == mask_id`` -- so it reads it off directly, and
    the two must agree slot for slot or a fitted coefficient means something different at
    decode time than it did in the fit.  ``tests/test_c3b_structural.py`` pins that down.

    Visible slots get 0; only the masked entries are ever read.
    """
    masked = np.asarray(masked, dtype=bool)
    n = masked.size
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if masked.all():
        # No anchor anywhere: the trace side returns the document length here.
        return np.full(n, n, dtype=np.int64)
    idx = np.arange(n)
    big = np.iinfo(np.int64).max
    left = np.where(~masked, idx, -1)
    np.maximum.accumulate(left, out=left)
    right = np.where(~masked, idx, n)
    right = np.minimum.accumulate(right[::-1])[::-1]
    d = np.minimum(np.where(left >= 0, idx - left, big),
                   np.where(right < n, right - idx, big))
    return np.where(d == big, n, d).astype(np.int64)


def structural_features(masked, positions, block_lo: int, block_hi: int) -> dict:
    """``log_dist_unmasked`` and ``block_rel_pos`` for the eligible positions of a step.

    ``masked`` is the whole canvas (``x == mask_id``), not just the active block: a slot
    at the start of block 3 is anchored by the committed end of block 2, and a view
    restricted to the block would call it unanchored.  ``block_lo``/``block_hi`` bound
    the active block, so ``block_rel_pos`` is 0 at its first slot and approaches 1 at its
    last, whichever block it is.
    """
    positions = np.asarray(positions, dtype=np.int64)
    d = distance_to_visible(masked)[positions]
    width = max(int(block_hi) - int(block_lo), 1)
    return {"log_dist_unmasked": np.log1p(d.astype(np.float64)),
            "block_rel_pos": (positions - int(block_lo)).astype(np.float64) / width}


POSITION_FEATURES = ("margin", "entropy")
"""Per-position statistics beyond ell that one forward pass already yields
(``c3.decode.scoring.position_stats``), so a policy reading them costs no extra compute.

``ell`` is deliberately not among them: it is exactly logit(conf) -- Eq. 2's
z_top1 - logsumexp(z_others) is the log-odds of p_top1 -- and it enters through the
spline instead.  ``p_true`` is not among them either, and must never be: it needs the
reference answer, and a free-running decoder has none (``c3.decode.loop.decode`` passes
``true_ids=None`` when no reference is given, leaving the column NaN).  A policy that
read it would be scoring itself on the label.
"""

LABEL_FEATURES = ("agree", "p_true", "logp_true", "true")
"""Never features: each is the label, or needs it."""


@dataclass
class PositionLogistic:
    """pi_hat(l, x_i, s): per-position, so the ranking *inside* a step can change.

    ``ContextLogistic`` gives every position of a step the same field features g(s).
    Within one step its pi_hat is therefore a function of ell alone, and ranking by it
    is ranking by ell -- which is exactly why C3a takes the count from the calibrator
    and the order from the model.  This fit adds per-position terms x_i that *differ
    between the positions of a single step*: ``margin`` (p1 - p2) and ``entropy``.
    Two positions with the same conf but different tail mass stop being
    interchangeable -- one top-1 beats a single close rival, the other beats a long
    tail -- and that difference is the whole of what C3b can learn and C3a cannot.

    Features are standardised on the fit rows, ``center`` and ``scale`` travelling with
    the model, so a single ridge means the same thing for a margin in [0, 1] and an
    entropy in [0, log V].  ``feature_ranges`` records each feature's fit-row range, for
    the same out-of-range accounting C3a does on its field features.

    ``fit`` takes raw arrays rather than a ``PositionFrame``: the frame carries ten
    columns and neither ``margin`` nor ``entropy`` is among them, though the traces
    store both (``c3.assemble.SCALAR_COLUMNS``).
    """

    position_features: tuple = POSITION_FEATURES
    field_features: tuple = DECODE_FEATURES
    n_knots: int = DEFAULT_KNOTS
    ridge: float = 1e-4
    interactions: bool = True
    spline: Spline | None = None
    used: list = field(default_factory=list)
    center: dict = field(default_factory=dict)
    scale: dict = field(default_factory=dict)
    constant: list = field(default_factory=list)
    intercept: float = 0.0
    beta: np.ndarray | None = None
    converged: bool = False
    feature_ranges: dict | None = None

    def _names(self) -> list:
        names = list(self.position_features) + list(self.field_features)
        bad = [n for n in names if n in LABEL_FEATURES]
        if bad:
            raise ValueError(f"{bad} is the label, or needs it; a decoder has no reference "
                             f"answer, so it can never be a feature")
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate feature names: {names}")
        return names

    def _stack(self, feats: dict, n: int) -> np.ndarray:
        """(n, |used|) standardised columns, broadcasting per-state scalars over positions."""
        missing = [name for name in self.used if name not in feats]
        if missing:
            raise KeyError(f"features {missing} are needed by this calibrator")
        if not self.used:
            return np.empty((n, 0))
        cols = []
        for name in self.used:
            v = np.broadcast_to(np.asarray(feats[name], dtype=np.float64), (n,))
            cols.append((v - self.center[name]) / self.scale[name])
        return np.column_stack(cols)

    def _design(self, ell: np.ndarray, Z: np.ndarray) -> np.ndarray:
        cols = [self.spline.transform(ell)]
        if Z.size:
            cols.append(Z)
            if self.interactions:
                cols.append(ell[:, None] * Z)
        return np.column_stack(cols)

    def fit(self, ell, agree, feats: dict, weights=None) -> "PositionLogistic":
        """``feats`` maps every feature name to a per-row array (or a scalar to broadcast)."""
        ell = np.asarray(ell, dtype=np.float64)
        agree = np.asarray(agree, dtype=np.float64)
        n = ell.size
        if agree.size != n:
            raise ValueError(f"agree has {agree.size} rows, ell has {n}")
        self.used = self._names()
        missing = [name for name in self.used if name not in feats]
        if missing:
            raise KeyError(f"features {missing} are missing from the fit rows")
        # Standardise on the fit rows; a feature that never varies keeps scale 1 so its
        # column is a constant the intercept absorbs, rather than a divide by zero.
        self.center, self.scale, self.constant, self.feature_ranges = {}, {}, [], {}
        for name in self.used:
            v = np.broadcast_to(np.asarray(feats[name], dtype=np.float64), (n,))
            sd = float(v.std())
            self.center[name] = float(v.mean())
            self.scale[name] = sd if sd > 0 else 1.0
            if sd <= 0:
                self.constant.append(name)
            self.feature_ranges[name] = {"min": float(v.min()), "max": float(v.max())}
        self.spline = Spline.fit(ell, n_knots=self.n_knots)
        X = self._design(ell, self._stack(feats, n))
        if weights is not None:
            weights = np.asarray(weights, dtype=np.float64)
            weights = weights * (weights.size / weights.sum())
        names = self.spline.names() + list(self.used)
        if self.interactions and self.used:
            names += [f"ell*{u}" for u in self.used]
        res = fit_fe_logit(agree, X, np.zeros(n, dtype=np.int64), n_groups=1, names=names,
                           ridge_fe=0.0, ridge_beta=self.ridge, weights=weights)
        self.intercept = float(res.alpha[0])
        self.beta = res.beta
        self.converged = bool(res.converged)
        return self

    def predict_arrays(self, ell, feats: dict) -> np.ndarray:
        """pi_hat per position: ``ell`` per position, ``feats`` per position or per state."""
        if self.beta is None:
            raise RuntimeError("PositionLogistic is not fitted")
        ell = np.asarray(ell, dtype=np.float64)
        return _sigmoid(self.intercept
                        + self._design(ell, self._stack(feats, ell.size)) @ self.beta)

    def to_dict(self) -> dict:
        return {"kind": "position_logistic",
                "position_features": list(self.position_features),
                "field_features": list(self.field_features),
                "features": list(self.used), "interactions": self.interactions,
                "knots": self.spline.knots.tolist(), "center": self.center,
                "scale": self.scale, "constant": list(self.constant),
                "intercept": self.intercept, "beta": self.beta.tolist(),
                "converged": self.converged, "feature_ranges": self.feature_ranges}

    @classmethod
    def from_dict(cls, d: dict) -> "PositionLogistic":
        if d.get("kind") != "position_logistic":
            raise ValueError(f"not a position logistic: kind={d.get('kind')!r}")
        knots = np.asarray(d["knots"], dtype=np.float64)
        return cls(position_features=tuple(d["position_features"]),
                   field_features=tuple(d["field_features"]), n_knots=knots.size,
                   interactions=bool(d["interactions"]), spline=Spline(knots),
                   used=list(d["features"]), center=dict(d["center"]),
                   scale=dict(d["scale"]), constant=list(d.get("constant", [])),
                   intercept=float(d["intercept"]),
                   beta=np.asarray(d["beta"], dtype=np.float64),
                   converged=bool(d["converged"]), feature_ranges=d.get("feature_ranges"))

    @classmethod
    def load(cls, path) -> "PositionLogistic":
        """A calibrator saved by ``scripts/fit_c3b_calibrator.py`` (its ``calibrator``
        entry) or a bare ``to_dict()`` JSON."""
        import json
        from pathlib import Path

        d = json.loads(Path(path).read_text())
        return cls.from_dict(d.get("calibrator", d))


def _features_exact(pos: PositionFrame, names) -> np.ndarray:
    """Field features by name with no constant-column dropping."""
    cols = []
    for name in names:
        if name == "median_ell":
            cols.append(pos.state_median_ell())
        elif name == "mask_rate":
            cols.append(pos.mask_rate.astype(np.float64))
        elif name == "log_n_masked":
            cols.append(np.log(np.maximum(pos.n_masked, 1).astype(np.float64)))
        elif name == "step":
            cols.append(pos.step.astype(np.float64))
        else:
            raise KeyError(name)
    return np.column_stack(cols) if cols else np.empty((len(pos), 0))


def crossfit_predictions(pos: PositionFrame, fold_of_doc: dict, n_knots: int = DEFAULT_KNOTS,
                         features=FIELD_FEATURES, interactions: bool = True,
                         weighting: str = "pool") -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Out-of-fold pi_hat(l) and pi_hat(l, s) for every position.

    ``fold_of_doc`` maps each document to a fold label.  For every fold, both
    calibrators are fitted on the other folds' positions and applied to this
    fold's positions, so no position is predicted by a model that saw it.  With
    one fold per document this is leave-one-document-out (the pilot); with
    folds {"fit", "report"} and only the report half predicted it is the plan's
    half-1 -> half-2 rule (see :func:`fit_on_half`).
    """
    folds = np.array([fold_of_doc[int(d)] for d in pos.doc_id], dtype=object)
    pi_own = np.full(len(pos), np.nan)
    pi_ctx = np.full(len(pos), np.nan)
    fits = []
    for fold in sorted(set(folds.tolist()), key=str):
        test = folds == fold
        train = ~test
        if not train.any():
            raise ValueError("cross-fitting needs at least two folds")
        tr, te = pos.select(train), pos.select(test)
        w = _weights(tr, weighting)
        own = IsotonicOwn().fit(tr.ell, tr.agree, w)
        ctx = ContextLogistic(features=features, n_knots=n_knots,
                              interactions=interactions).fit(tr, w)
        pi_own[test] = own.predict(te.ell)
        pi_ctx[test] = ctx.predict(te)
        fits.append({"fold": str(fold), "n_train": int(train.sum()), "n_test": int(test.sum()),
                     "context_features": list(ctx.used), "context_converged": ctx.converged})
    return pi_own, pi_ctx, fits


def _weights(pos: PositionFrame, weighting: str) -> np.ndarray | None:
    if weighting == "pool":
        return pool_weights(pos)
    if weighting == "position":
        return None
    raise ValueError(f"weighting must be 'pool' or 'position', got {weighting!r}")


TAIL_KNOTS = (0.98, 0.99, 0.998)
"""Extra knots of ``own_form="spline_tail"``: the default ones stop at the 95th percentile, and
most winners of large pools lie above it."""


def fit_own(tr: PositionFrame, w: np.ndarray | None, own_form: str, n_knots: int = DEFAULT_KNOTS):
    """pi_hat(l) in one of its forms: ``isotonic``, ``spline`` or ``spline_tail``."""
    if own_form == "isotonic":
        return IsotonicOwn().fit(tr.ell, tr.agree, w)
    if own_form not in ("spline", "spline_tail"):
        raise ValueError(f"own_form must be 'isotonic', 'spline' or 'spline_tail', got {own_form!r}")
    return ContextLogistic(features=(), n_knots=n_knots,
                           tail_knots=TAIL_KNOTS if own_form == "spline_tail" else ()).fit(tr, w)


def fit_on_half(pos: PositionFrame, fit_docs, n_knots: int = DEFAULT_KNOTS,
                features=FIELD_FEATURES, interactions: bool = True,
                weighting: str = "pool", min_state_size: int = 1,
                return_models: bool = False, own_form: str = "isotonic") -> tuple:
    """Fit both calibrators on ``fit_docs`` and predict every position.

    ``min_state_size`` keeps only fit states that large (:func:`eligible_states`); the
    default fits on every state, as pre-registered.  ``return_models`` appends the
    fitted own-confidence and context calibrators to the returned tuple.

    ``own_form="spline"`` fits pi_hat(l) as the context model without its features
    instead of isotonically.  The two calibrators then share a functional form, so their
    difference, the field term, holds context only (see ``endpoints.e2_boot``).
    ``"spline_tail"`` adds the knots of ``TAIL_KNOTS`` to that model.  It is for the own term
    and the whole winner's curse only: the forms no longer match, so do not read its field term.

    Predictions on fit-half positions are in-sample and must not be reported;
    callers restrict reporting to the other half.
    """
    in_fit = np.isin(pos.doc_id, np.asarray(list(fit_docs))) & eligible_states(pos, min_state_size)
    tr = pos.select(in_fit)
    w = _weights(tr, weighting)
    own = fit_own(tr, w, own_form, n_knots)
    ctx = ContextLogistic(features=features, n_knots=n_knots,
                          interactions=interactions).fit(tr, w)
    out = (own.predict(pos.ell), ctx.predict(pos), {"own": own.to_dict(), "context": ctx.to_dict()})
    return out + ((own, ctx),) if return_models else out
