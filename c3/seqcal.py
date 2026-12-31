"""Sequence-level calibration: does a decoder's committed confidence say whether its answer is right?

One completion is one unit.  Its confidence aggregates the probabilities its tokens had when they
were committed, up to and including the first stop token (what follows is not part of the answer):
the geometric mean (primary) or the arithmetic mean.  Two token probabilities are scored:

* ``raw``: the model's own top-1 probability, the same quantity for every decoder;
* ``own``: the probability the decoder acts on, which is pi_hat for C3a and C3b and ``raw`` for
  the others.

``raw`` compares the decoders on one scale; ``own`` minus ``raw`` of the same decoder is what the
calibrator does.  A C3b-to-threshold comparison on ``own`` alone would mix the two.

A per-token probability is not an estimate of the answer being right, so ECE and Brier also
measure that mismatch of scale.  AUROC does not depend on the scale.  Sign convention:
``gap`` = mean confidence - accuracy, positive when overconfident.
"""
from __future__ import annotations

import numpy as np

from .metrics import ece_equal_mass
from .stats import percentile_ci

SCORES = ("raw", "own")
AGGREGATES = ("geo", "mean")
METRICS = ("ece", "brier", "auroc", "gap", "accuracy")
N_BINS = 10


def n_tokens(rec: dict) -> int:
    """Tokens of the answer: up to and including the first stop token, all slots if there is none."""
    stop = rec["stop_index"]
    return len(rec["commit_ell"]) if stop is None else int(stop) + 1


def sequence_confidence(rec: dict, score: str = "raw", aggregate: str = "geo") -> float:
    """The confidence of one ``c3.decode.generate.generate`` record."""
    if rec.get("commit_ell") is None:
        raise ValueError(f"{rec.get('config')} doc {rec.get('doc_id')}: the record has no committed "
                         f"confidences (decoded before they were logged)")
    n = n_tokens(rec)
    if score == "own" and rec.get("commit_pi") is not None:
        p = np.asarray(rec["commit_pi"][:n], np.float64)
        logp = np.log(np.maximum(p, 1e-12))
    elif score in SCORES:
        logp = -np.logaddexp(0.0, -np.asarray(rec["commit_ell"][:n], np.float64))
    else:
        raise ValueError(f"unknown score {score!r}")
    if aggregate not in AGGREGATES:
        raise ValueError(f"unknown aggregate {aggregate!r}")
    return float(np.exp(logp.mean()) if aggregate == "geo" else np.exp(logp).mean())


def auroc(conf: np.ndarray, y: np.ndarray, counts: np.ndarray | None = None,
          chunk: int = 1000) -> np.ndarray:
    """P(confidence of a right answer > of a wrong one), ties counting half; one value per row
    of ``counts`` (resample weights), NaN where a resample has one class only."""
    conf, y = np.asarray(conf, np.float64), np.asarray(y, np.float64)
    C = np.ones((1, conf.size)) if counts is None else counts
    order = np.argsort(conf, kind="stable")
    s, y = conf[order], y[order]
    start = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    out = []
    for i in range(0, len(C), chunk):
        w = np.asarray(C[i:i + chunk], np.float64)[:, order]
        pos = np.add.reduceat(w * y, start, axis=1)
        neg = np.add.reduceat(w * (1 - y), start, axis=1)
        below = np.cumsum(neg, axis=1) - neg
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append((pos * (below + neg / 2)).sum(axis=1) / (pos.sum(axis=1) * neg.sum(axis=1)))
    return np.concatenate(out)


def sequence_metrics(conf, correct, counts: np.ndarray) -> dict:
    """``{metric: (value, draws)}``; row d of every array is one document, ``counts`` as from
    ``c3.stats.doc_boot_counts``.  The ECE's bins (equal mass) stay fixed over the resamples."""
    conf, y = np.asarray(conf, np.float64), np.asarray(correct, np.float64)
    C = counts.astype(np.float64)
    n = C.sum(axis=1)
    e = ece_equal_mass(conf, y, N_BINS, doc_idx=np.arange(conf.size), counts=counts)
    sq = (conf - y) ** 2
    return {"ece": (e.ece, e.draws), "brier": (float(sq.mean()), C @ sq / n),
            "auroc": (float(auroc(conf, y)[0]), auroc(conf, y, counts)),
            "gap": (float((conf - y).mean()), C @ (conf - y) / n),
            "accuracy": (float(y.mean()), C @ y / n)}


def estimate(value: float, draws: np.ndarray) -> dict:
    return {"value": float(value), "ci": list(percentile_ci(draws)),
            "n_draws": int(np.isfinite(draws).sum())}
