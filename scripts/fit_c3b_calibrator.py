#!/usr/bin/env python3
"""G1: fit and freeze the C3b per-position calibrator on the fit half of a task trace.

    python scripts/fit_c3b_calibrator.py \\
        --traces /share1/abhiraj.ratna/traces/c1-llada-instruct-gsm8k/c1-llada-instruct-gsm8k.dataset.json \\
        --manifest artifacts/split_manifest_gsm8k.json \\
        --out artifacts/c3/llada-8b-instruct_fp16_c3b-gsm8k.json

The sibling of ``fit_c3a_calibrator.py``, and deliberately the same pipeline: the same
arms, the same fit-half-only read, the same pool weights, the same development re-split
of the fit half.  One thing changes, and the report is built to show whether it earns
its place.

C3a's ``ContextLogistic`` gives every position of a step the same field features, so
within one step its c_hat is a function of ell alone: ranking by it *is* ranking by
ell.  ``PositionLogistic`` adds per-position features -- ``margin`` (p1 - p2) and
``entropy`` -- which differ between the positions of a single step, so pi_hat can
reorder them.  Both come free with the step's one forward pass
(``c3.decode.scoring.position_stats``), so C3b costs no extra compute at decode time.

``p_true`` is refused as a feature here and in ``PositionLogistic``: it needs the
reference answer, and a free-running decoder has none.

Because C3b's claim is about *order*, the headline diagnostic is a ranking one.
``within_state_auc`` asks, over the pairs of one decoder state in which one position
agrees and another does not, how often the ranker puts the agreeing one first.  That is
the quantity C3b's commit order turns into accuracy; log-loss and ECE say only whether
the probabilities are well calibrated, which C3a's already are.  The run prints pi_hat's
AUC beside ell's, and the gap is what G1 is asking about.

The fit-half read is the guard against leakage: ``filters`` are applied inside the
parquet reader, so no report-half row is ever materialised, and the document ids are
checked again afterwards.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from c3 import DEFAULT_KNOTS
from c3.assemble import read_trace_table, trace_meta
from c3.calibrators import (BLOCK_FEATURES, DECODE_FEATURES, POSITION_FEATURES,
                            STRUCTURAL_FEATURES,
                            ContextLogistic, PositionLogistic, pool_weights)
from c3.data.tasks import load_split
from c3.frame import PositionFrame, hash_halves
from c3.metrics import ece_equal_mass
from c3.provenance import collect as provenance, sha256_file
from c3.stats import doc_boot_counts, grouped_doc_mean, percentile_ci

ARMS = ("decoder:topk_conf:k2", "decoder:topk_conf:k4", "decoder:topk_conf:k8")
BASE_COLUMNS = ["doc_id", "state_id", "position", "ell", "conf", "agree", "mask_kind",
                "policy", "k", "mask_rate", "n_masked", "step"]
EPS = 1e-6
GEN_LENGTH = 256         # the slots of a decode (run_t12.py --gen-length)


def arm_filter(arm: str) -> list:
    kind, policy, k = arm.split(":")
    return [("mask_kind", "=", kind), ("policy", "=", policy), ("k", "=", int(k.lstrip("k")))]


class FitRows:
    """A ``PositionFrame`` and the per-position columns it has no room for.

    ``PositionFrame`` carries ten columns and neither ``margin`` nor ``entropy`` is
    among them, though the traces store both.  Masking has to move the frame and the
    extra columns together or the two silently desynchronise, so it happens here.
    """

    def __init__(self, pos: PositionFrame, extra: dict):
        self.pos = pos
        self.extra = extra

    def select(self, mask: np.ndarray) -> "FitRows":
        return FitRows(self.pos.select(mask), {k: v[mask] for k, v in self.extra.items()})

    def features(self, names) -> dict:
        """Every named feature as a per-position array, from whichever source holds it."""
        from c3.calibrators import _features_exact

        out = {}
        missing = []
        for name in names:
            if name in self.extra:
                out[name] = self.extra[name]
            else:
                try:
                    out[name] = _features_exact(self.pos, [name])[:, 0]
                except KeyError:
                    missing.append(name)
        if missing:
            raise SystemExit(f"no column for features {missing}")
        return out

    def __len__(self) -> int:
        return len(self.pos)


def structural_on_traces(df, block_length: int) -> dict:
    """``log_dist_unmasked`` and ``block_rel_pos`` for trace rows.

    The traces have no blocks -- a state's masked positions are scattered over the whole
    generated span -- so the block a position would belong to is reconstructed from its
    offset into the span, exactly as the decoder lays blocks out.  The distance comes
    from ``c3.controls.distance_to_unmasked``, whose decode-time twin is
    ``c3.calibrators.distance_to_visible``; ``tests/test_c3b_structural.py`` holds the
    two to the same answer.
    """
    from c3.controls import distance_to_unmasked

    position = df["position"].to_numpy(np.int64)
    span_start = df["span_start"].to_numpy(np.int64)
    span_len = df["span_len"].to_numpy(np.int64)
    d = distance_to_unmasked(df["state_id"].to_numpy(np.int64), position,
                             df["doc_len"].to_numpy(np.int64))
    b = (position - span_start) // max(int(block_length), 1)
    lo = span_start + b * int(block_length)
    hi = np.minimum(lo + int(block_length), span_start + span_len)
    return {"log_dist_unmasked": np.log1p(d.astype(np.float64)),
            "block_rel_pos": (position - lo) / np.maximum(hi - lo, 1).astype(np.float64)}


def change_on_traces(df) -> dict:
    """``c3.calibrators.CHANGE_FEATURES`` for the decoder rows of one arm.

    ``delta_ell`` is stored; the previous top token is that of the same document and position one
    step earlier.  Every masked position is recorded at every step, so a gap means states are
    missing and the change is not the decoder's; refused."""
    from c3.calibrators import change_features

    doc, pos, step = (df[c].to_numpy(np.int64) for c in ("doc_id", "position", "step"))
    delta, top1, ell = (df[c].to_numpy() for c in ("delta_ell", "top1", "ell"))
    o = np.lexsort((step, pos, doc))
    same = np.r_[False, (doc[o][1:] == doc[o][:-1]) & (pos[o][1:] == pos[o][:-1])]
    if (step[o][1:][same[1:]] != step[o][:-1][same[1:]] + 1).any() or (same == np.isnan(delta[o])).any():
        raise SystemExit("the traces skip decoder steps, so the change since the previous step "
                         "is not known; collect every decoder state")
    prev = np.full(len(df), -1, np.int64)
    prev[o[same]] = top1[o[np.flatnonzero(same) - 1]]
    return change_features(ell, top1, ell - delta, prev)


def steps_until_commit(df) -> np.ndarray:
    """Per decoder row of one arm: how many steps later its position is committed (0 = in this step).

    A position has a row at every step while it is masked, so it is committed at the last of them."""
    doc, pos, step = (df[c].to_numpy(np.int64) for c in ("doc_id", "position", "step"))
    o = np.lexsort((step, pos, doc))
    last = np.r_[(doc[o][1:] != doc[o][:-1]) | (pos[o][1:] != pos[o][:-1]), True]
    if (step[o][1:][~last[:-1]] != step[o][:-1][~last[:-1]] + 1).any():
        raise SystemExit("the traces skip decoder steps, so the step of a commit is not known")
    ends = np.flatnonzero(last)
    out = np.empty(len(df), np.int64)
    out[o] = step[o][ends[np.searchsorted(ends, np.arange(o.size))]] - step[o]
    return out


def block_on_traces(df, active: np.ndarray, block_length: int, gen_length: int) -> dict:
    """``c3.calibrators.BLOCK_FEATURES`` for trace rows, each state's value on all of its rows.

    ``block_progress`` counts blocks of the decoder's canvas (``gen_length``), not of the
    reference answer, which is shorter: block 2 must mean the same in both."""
    from c3.calibrators import block_field_features
    from c3.crc import state_units

    unit = state_units(df["doc_id"].to_numpy(np.int64), df["state_id"].to_numpy(np.int64))
    b = ((df["position"] - df["span_start"]) // block_length).to_numpy(np.int64)
    span, ell = df["span_len"].to_numpy(np.int64), df["ell"].to_numpy(np.float64)
    rows = np.flatnonzero(active)
    rows = rows[np.argsort(unit[rows], kind="stable")]
    cuts = np.flatnonzero(np.r_[True, np.diff(unit[rows]) != 0, True])
    val = {}
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        i = rows[lo]
        size = min(block_length, int(span[i]) - int(b[i]) * block_length)
        f = block_field_features(ell[rows[lo:hi]], hi - lo, size, int(b[i]),
                                 -(-gen_length // block_length))
        for k, v in f.items():
            val.setdefault(k, np.empty(int(unit.max()) + 1))[unit[i]] = v
    return {k: v[unit] for k, v in val.items()}


def active_block_mask(df, block_length: int) -> np.ndarray:
    """Rows in the block a sequential block decoder would be working on at that state.

    ``c3.decode.loop.decode`` takes ``b = first block with any masked position``, scores
    ONLY that block's masked positions, and drains it before block b+1 begins.  The
    traces were collected without blocks: every masked position of the span is scored and
    commits land anywhere in it.  So a fit over all trace rows estimates the structural
    coefficients mostly from rows no decoder ever ranks -- on these traces about 71%
    (MBPP) and 74% (GSM8K) of them -- and from a different distance distribution:
    see artifacts/c3/g1_decode_shift_fit.json for the distances.  This is a shift of density
    mostly inside the fitted support, which the ``feature_ranges`` check cannot see.

    Keeping only the lowest masked block of each state does not reproduce block decoding
    -- earlier blocks are not fully committed in a trace -- but it removes the rows that
    are certainly off-distribution, and refitting with and without it says how much of
    the fit-half gain rests on them.
    """
    from c3.crc import state_units

    position = df["position"].to_numpy(np.int64)
    span_start = df["span_start"].to_numpy(np.int64)
    b = (position - span_start) // max(int(block_length), 1)
    state = df["state_id"].to_numpy(np.int64)
    if not b.size:
        return np.zeros(0, bool)
    # The group is the (doc_id, state_id) pair.  A sharded collection numbers its states
    # from zero in every shard, so an id reused by two documents -- which concatenating
    # two trace files produces -- would otherwise merge two canvases and give both the
    # lower of their block indices.
    unit = state_units(df["doc_id"].to_numpy(np.int64), state)
    order = np.argsort(unit, kind="stable")
    lowest = np.empty(b.size, np.int64)
    u_s, s_s, b_s, ss_s = unit[order], state[order], b[order], span_start[order]
    cuts = np.flatnonzero(np.r_[True, u_s[1:] != u_s[:-1], True])
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        # One document with two span starts is a corrupt trace, not a sharding artefact:
        # the block indices above were measured from different origins and nothing here
        # can tell which.  Refuse rather than assume.
        if (ss_s[lo:hi] != ss_s[lo]).any():
            raise SystemExit(f"state {int(s_s[lo])} carries more than one span_start; "
                             f"a document's state must have one span")
        lowest[order[lo:hi]] = b_s[lo:hi].min()
    return b == lowest


def require_active_block(traces, active_block_only: bool, block_length: int):
    """The ``block_length`` the traces were collected with (None without blocks); refused
    unless the fit keeps those blocks' active rows only."""
    got = (trace_meta(traces).get("config") or {}).get("block_length")
    if got is not None and (not active_block_only or got != block_length):
        raise SystemExit(f"{traces} was collected with block_length {got}: fit it with "
                         f"--active-block-only --block-length {got}")
    return got


def trace_design(meta: dict) -> dict:
    """The collection settings that decide which states a document's loss averages over."""
    cfg = meta.get("config") or {}
    return {**{k: cfg.get(k) for k in ("decoder_k", "decoder_policies", "decoder_states",
                                       "min_masked", "block_length")},
            "task_format": meta.get("task_format"), "max_doc_tokens": meta.get("max_doc_tokens")}


def refuse_overwrite(out) -> None:
    """Called before the fit: a calibrator's digest is quoted by the grids and runs that use it."""
    if Path(out).exists():
        raise SystemExit(f"{out} exists: artefacts are append-only, choose a new name")


def load_fit_rows(path: str, arms, fit_docs, position_features,
                  structural=(), block_length: int = 32,
                  active_block_only: bool = False, block_features=(),
                  gen_length: int = GEN_LENGTH, commit_in: bool = False) -> FitRows:
    """``commit_in`` adds ``steps_until_commit`` as an extra column; it is a label, not a feature."""
    import pandas as pd

    from c3.calibrators import CHANGE_FEATURES

    change = [c for c in position_features if c in CHANGE_FEATURES]
    position_features = [c for c in position_features if c not in CHANGE_FEATURES]
    if block_features and not active_block_only:
        raise SystemExit("block features describe the active block; use --active-block-only")

    ids = [int(d) for d in fit_docs]
    needs_struct = bool(structural)
    needs_span = needs_struct or bool(active_block_only)
    columns = BASE_COLUMNS + list(position_features)
    if change:
        columns = columns + ["delta_ell", "top1"]
    if needs_span:
        columns = columns + ["doc_len", "span_start", "span_len"]
    parts = [read_trace_table(path, columns=columns,
                              filters=arm_filter(arm) + [("doc_id", "in", ids)]).to_pandas()
             for arm in arms]
    absent = [c for c in ("delta_ell", "top1") if change and any(c not in p.columns for p in parts)]
    if absent:
        raise SystemExit(f"{path} has no {absent} column, which {change} need")
    if change:                               # per arm: k = 2 and k = 4 are different decodes
        parts = [p.assign(**{f"_{k}": v for k, v in change_on_traces(p).items()}) for p in parts]
    if commit_in:
        parts = [p.assign(_commit_in=steps_until_commit(p)) for p in parts]
    df = pd.concat(parts, ignore_index=True)
    if not len(df):
        raise SystemExit(f"no fit-half rows for {list(arms)} in {path}")
    # read_trace_table skips column names a file lacks.  A trace collected before these
    # were recorded would therefore fit a C3b that is secretly C3a, and nothing downstream
    # would say so, so refuse here instead.
    absent = [c for c in position_features if c not in df.columns]
    if needs_span:
        absent += [c for c in ("doc_len", "span_start", "span_len") if c not in df.columns]
    if absent:
        raise SystemExit(f"{path} has no {absent} column; these traces predate "
                         f"c3.traces.collect recording them, so C3b cannot be fitted on "
                         f"them -- recollect, or drop the feature with --position-features "
                         f"/ --structural-features")
    leaked = set(df["doc_id"].unique().tolist()) - set(ids)
    if leaked:                                       # the read filter is the guard; check it
        raise SystemExit(f"{len(leaked)} non-fit documents read; refusing")
    extra = {c: df[c].to_numpy(np.float64) for c in position_features}
    extra.update({c: df[f"_{c}"].to_numpy(np.float64) for c in change})
    if commit_in:
        extra["commit_in"] = df["_commit_in"].to_numpy(np.float64)
    keep = active_block_mask(df, block_length) if active_block_only else None
    if block_features and keep.any():
        built = block_on_traces(df, keep, block_length, gen_length)
        extra.update({c: built[c] for c in block_features})
    if needs_struct:
        built = structural_on_traces(df, block_length)
        unknown = [c for c in structural if c not in built]
        if unknown:
            raise SystemExit(f"unknown structural features {unknown}; known: {sorted(built)}")
        extra.update({c: built[c] for c in structural})
    for c, v in extra.items():
        if not np.all(np.isfinite(v)):
            raise SystemExit(f"column {c} has non-finite values in the fit half")
    rows = FitRows(PositionFrame.from_frame(df), extra)
    if active_block_only:
        # After the structural features, never before: distance_to_unmasked reads the
        # canvas off the rows of a state, so dropping rows first would measure the
        # distance to a mask that has holes the decoder's canvas does not have.
        if not keep.any():
            raise SystemExit("--active-block-only kept no rows")
        # The decoder ranks the active block but takes median_ell over every masked position
        # (c3.decode.loop), as mask_rate and n_masked already are in the trace.
        rows = FitRows(rows.pos.keep_state_median(), rows.extra).select(keep)
    return rows


def within_state_auc(score: np.ndarray, rows: FitRows) -> dict:
    """How often the ranker puts an agreeing position ahead of a disagreeing one.

    Restricted to pairs *inside one decoder state*, because that is the only comparison a
    commit policy ever makes: at a step it orders the positions of that step and takes a
    prefix.  A pooled AUC would also reward telling easy states from hard ones, which
    changes no decode.  States with no such pair contribute nothing.
    """
    from scipy.stats import rankdata

    agree = rows.pos.agree
    order = np.argsort(rows.pos.state_id, kind="stable")
    s, y, v = rows.pos.state_id[order], agree[order], np.asarray(score)[order]
    bounds = np.flatnonzero(np.diff(s)) + 1
    per_state, pairs_won, pairs_total = [], 0.0, 0
    for sl in np.split(np.arange(s.size), bounds):
        yy, vv = y[sl], v[sl]
        n_pos = float(yy.sum())
        n_neg = float(yy.size - n_pos)
        if n_pos == 0 or n_neg == 0:
            continue
        r = rankdata(vv)                       # average ranks, so ties score 0.5
        won = float(r[yy == 1].sum()) - n_pos * (n_pos + 1) / 2.0
        per_state.append(won / (n_pos * n_neg))
        pairs_won += won
        pairs_total += int(n_pos * n_neg)
    if not per_state:
        return {"macro": float("nan"), "pooled": float("nan"), "n_states": 0, "n_pairs": 0}
    return {"macro": float(np.mean(per_state)), "pooled": float(pairs_won / pairs_total),
            "n_states": len(per_state), "n_pairs": int(pairs_total)}


def top_k_commit_accuracy(score: np.ndarray, rows: FitRows, ks=(1, 2, 4, 8)) -> dict:
    """Of the k positions a step would commit first, what share agree?

    The metric that tracks what the policy does, and the one the AUC hides.  On the MBPP
    fit half, adding structural features moves within-state AUC by 0.0022 and top-1
    commit accuracy by 3.54 points: the AUC averages over every (agree, disagree) pair of
    a state, and a decoder at a realistic budget commits one or two positions, so almost
    none of those pairs is a comparison it ever makes.  k = 1 is the forced single commit
    every policy falls back to, which makes it the floor case worth watching.
    """
    agree = rows.pos.agree
    order = np.argsort(rows.pos.state_id, kind="stable")
    s, y, v = rows.pos.state_id[order], agree[order], np.asarray(score)[order]
    groups = np.split(np.arange(s.size), np.flatnonzero(np.diff(s)) + 1)
    out = {}
    for k in ks:
        hit = tot = 0.0
        for sl in groups:
            vv = v[sl]
            take = min(int(k), vv.size)
            top = np.argsort(-vv, kind="stable")[:take]
            hit += float(y[sl][top].sum())
            tot += take
        out[f"top{k}"] = float(hit / tot) if tot else float("nan")
    out["n_states"] = len(groups)
    return out


def top1_gain(score: np.ndarray, base: np.ndarray, rows: FitRows, counts: np.ndarray,
              codes: np.ndarray) -> dict:
    """Top-1 commit accuracy of ``score`` minus that of ``base``, over the states, with a
    paired document bootstrap.  Both rankers are held fixed, so refitting is not in the
    interval."""
    order = np.argsort(rows.pos.state_id, kind="stable")
    s, y, d = rows.pos.state_id[order], rows.pos.agree[order], rows.pos.doc_id[order]
    start = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    group = np.repeat(np.arange(start.size), np.diff(np.r_[start, s.size]))

    def hit(v):
        # The first row in (state, score descending, stored order) is the first commit.
        o = np.lexsort((np.arange(s.size), -np.asarray(v, np.float64)[order], group))
        return y[o][start]

    doc = np.searchsorted(codes, d[start])
    diff = np.bincount(doc, hit(score) - hit(base), codes.size)
    n = np.bincount(doc, minlength=codes.size).astype(np.float64)
    return {"value": float(diff.sum() / n.sum()),
            "ci": list(percentile_ci((counts @ diff) / (counts @ n))),
            "n_states": int(start.size), "n_docs": int((n > 0).sum())}


def budget_realisation(p: np.ndarray, rows: FitRows, betas) -> list:
    """Replay C3b's rule on every fit state: does the budget it spends match the errors?

    The AUC says whether the order is right and ECE whether pi_hat is calibrated over
    all eligible positions.  Neither is what beta promises.  ``sum (1 - pi_hat)`` over
    the *committed prefix* is a prediction of how many of those commits are wrong, and
    it is only a risk control if the realised count matches it.

    That is also where this fit is most fragile.  ``Spline.fit`` puts its last knot at
    the 95th percentile of ell and is linear in log-odds above it, and the committed
    prefix is drawn from exactly that tail -- so a tail misfit lands squarely in the
    budget while barely moving a pooled ECE.  ``realised / predicted`` above 1 means
    the budget is spending risk it has not accounted for.

    ``forced_share`` is the share of steps whose cheapest position alone costs more than
    beta.  It is committed all the same, so the predicted errors per step can exceed beta.
    """
    from c3.decode.policies import budget_prefix

    agree = rows.pos.agree
    order = np.argsort(rows.pos.state_id, kind="stable")
    s, y, q = rows.pos.state_id[order], agree[order], np.asarray(p)[order]
    groups = np.split(np.arange(s.size), np.flatnonzero(np.diff(s)) + 1)
    out = []
    for beta in betas:
        predicted = realised = committed = forced = 0.0
        for sl in groups:
            o, n, spent = budget_prefix(q[sl], beta)
            predicted += spent
            realised += float((1.0 - y[sl][o[:n]]).sum())
            committed += n
            forced += float(spent > beta)
        n_states = len(groups)
        out.append({"beta": float(beta),
                    "predicted_errors_per_step": predicted / n_states,
                    "realised_errors_per_step": realised / n_states,
                    "ratio": float(realised / predicted) if predicted > 0 else float("nan"),
                    "forced_share": forced / n_states,
                    "mean_commit": committed / n_states, "n_states": n_states})
    return out


def scores(p: np.ndarray, rows: FitRows, counts: np.ndarray, codes: np.ndarray) -> dict:
    """Document-first log-loss and Brier (pool weights), equal-mass ECE, and the AUC."""
    pos = rows.pos
    doc_idx = np.searchsorted(codes, pos.doc_id)
    w = pool_weights(pos)
    q = np.clip(p, EPS, 1 - EPS)
    zero = np.zeros(len(pos), np.int64)
    out = {}
    for name, loss in (("log_loss", -(pos.agree * np.log(q) + (1 - pos.agree) * np.log1p(-q))),
                       ("brier", (p - pos.agree) ** 2)):
        g = grouped_doc_mean(loss, doc_idx, codes.size, zero, counts, weights=w)
        out[name] = {"value": float(g.point[0]), "draws": g.draws[:, 0]}
    e = ece_equal_mass(p, pos.agree, n_bins=15, doc_idx=doc_idx, counts=counts)
    out["ece"] = {"value": e.ece, "ci": list(e.ci)}
    out["auc"] = within_state_auc(p, rows)
    out["commit_acc"] = top_k_commit_accuracy(p, rows)
    return out


def feature_summary(rows: FitRows, names) -> dict:
    """The 5/50/95th percentiles of each feature over the fit rows, for reporting shift."""
    feats = rows.features(names)
    return {n: dict(zip(("p05", "p50", "p95"),
                        map(float, np.percentile(feats[n], [5, 50, 95])))) for n in names}


def dev_check(rows: FitRows, position_features, field_features, knots: int,
              n_boot: int, seed: int, betas, alphas, grid) -> dict:
    """Fit on dev-fit, score on dev-eval: C3b against C3a and against raw sigma(ell).

    The same ``hash_halves(., 1)`` re-split every other development analysis uses.  It is
    a sanity check, not a reported number; the final calibrator is fitted on the whole
    fit half afterwards.
    """
    docs = np.unique(rows.pos.doc_id)
    half = hash_halves(docs, 1)
    tr = rows.select(np.isin(rows.pos.doc_id, docs[half == 0]))
    te = rows.select(np.isin(rows.pos.doc_id, docs[half == 1]))
    names = list(position_features) + list(field_features)

    c3b = PositionLogistic(position_features=tuple(position_features),
                           field_features=tuple(field_features), n_knots=knots)
    c3b.fit(tr.pos.ell, tr.pos.agree, tr.features(names), pool_weights(tr.pos))
    # C3a has no block features: beside a fit that uses them it keeps its own.
    c3a_features = (DECODE_FEATURES if set(field_features) & set(BLOCK_FEATURES)
                    else tuple(field_features))
    c3a = ContextLogistic(features=c3a_features, n_knots=knots).fit(
        tr.pos, pool_weights(tr.pos)) if field_features else None

    codes = np.sort(docs[half == 1])
    counts = doc_boot_counts(codes.size, n_boot, seed, label="g1-c3b-dev")
    arms = {"raw": scores(1.0 / (1.0 + np.exp(-te.pos.ell)), te, counts, codes),
            "c3b": scores(c3b.predict_arrays(te.pos.ell, te.features(names)), te, counts, codes)}
    if c3a is not None:
        arms["c3a"] = scores(c3a.predict(te.pos), te, counts, codes)

    out = {"n_dev_fit_docs": int((half == 0).sum()), "n_dev_eval_docs": int(codes.size),
           "features_used": list(c3b.used), "converged": c3b.converged,
           "constant_features": list(c3b.constant)}
    for m in ("log_loss", "brier"):
        out[m] = {k: arms[k][m]["value"] for k in arms}
        gain = arms["raw"][m]["draws"] - arms["c3b"][m]["draws"]
        out[m]["gain_over_raw"] = arms["raw"][m]["value"] - arms["c3b"][m]["value"]
        out[m]["gain_over_raw_ci"] = list(percentile_ci(gain))
        if "c3a" in arms:
            g = arms["c3a"][m]["draws"] - arms["c3b"][m]["draws"]
            out[m]["gain_over_c3a"] = arms["c3a"][m]["value"] - arms["c3b"][m]["value"]
            out[m]["gain_over_c3a_ci"] = list(percentile_ci(g))
    out["ece"] = {k: arms[k]["ece"] for k in arms}
    # The ranking claim.  ell is C3a's order exactly, so this is the comparison that
    # decides whether a per-position fit changes any commit.
    out["within_state_auc"] = {"ell": within_state_auc(te.pos.ell, te),
                               **{k: arms[k]["auc"] for k in arms}}
    # The comparison the AUC hides; see top_k_commit_accuracy.
    out["commit_accuracy"] = {"ell": top_k_commit_accuracy(te.pos.ell, te),
                              **{k: arms[k]["commit_acc"] for k in arms}}
    p_te = c3b.predict_arrays(te.pos.ell, te.features(names))
    out["commit_accuracy"]["c3b_top1_gain_over_ell"] = top1_gain(p_te, te.pos.ell, te,
                                                                 counts, codes)
    # What beta actually buys, which is neither of the above.
    out["budget_realisation"] = budget_realisation(p_te, te, betas)
    # Conformal risk control, honestly split: calibrate beta on dev-fit, measure what it
    # delivers on dev-eval.  Calibrating and scoring on the same documents would let the
    # budget chase the very errors it is meant to bound.
    out["crc"] = crc_dev(c3b, tr, names, te, alphas, grid, seed=3)
    return out


def crc_grid(lo: float = 0.005, hi: float = 4.0, n: int = 60) -> np.ndarray:
    """A geometric budget grid: tight budgets need fine spacing, loose ones do not."""
    return np.geomspace(lo, hi, n)


def crc_dev(cal, tr: FitRows, names, ev: FitRows, alphas, grid, seed: int) -> list:
    """Calibrate beta without letting the calibrator see the documents it is calibrated on.

    ``cal`` was fitted on ``tr``, so scoring it on all of ``tr`` would be in-sample: the
    calibration losses would be optimistic and beta_hat would come out too large, which
    is the one hypothesis of the theorem that is easy to break without noticing.  ``tr``
    is therefore sub-split, a calibrator refitted on one part and beta calibrated on the
    other -- the same shape the frozen artifact uses.

    ``realised_on_dev_eval`` is the honest number here; it scores the same sub-split fit the
    budget was calibrated for.  ``risk_on_calibration`` and
    ``bound`` describe the calibration documents.  ``achieved`` False means no grid
    budget cleared the bound, and the floor returned then carries a guarantee only if
    ``floor_risk_max <= alpha``; both travel with the result.
    """
    from c3.crc import budget_loss_matrix, crc_threshold

    docs = np.unique(tr.pos.doc_id)
    half = hash_halves(docs, seed)
    sub_fit = tr.select(np.isin(tr.pos.doc_id, docs[half == 0]))
    sub_cal = tr.select(np.isin(tr.pos.doc_id, docs[half == 1]))
    inner = PositionLogistic(position_features=tuple(cal.position_features),
                             field_features=tuple(cal.field_features), n_knots=cal.n_knots)
    inner.fit(sub_fit.pos.ell, sub_fit.pos.agree, sub_fit.features(names),
              pool_weights(sub_fit.pos))
    p_cal = inner.predict_arrays(sub_cal.pos.ell, sub_cal.features(names))

    L_cal, _ = budget_loss_matrix(p_cal, sub_cal.pos.agree, sub_cal.pos.state_id,
                                  sub_cal.pos.doc_id, grid)
    p_ev = inner.predict_arrays(ev.pos.ell, ev.features(names))
    L_ev, _ = budget_loss_matrix(p_ev, ev.pos.agree, ev.pos.state_id,
                                 ev.pos.doc_id, grid)
    out = []
    for alpha in alphas:
        res = crc_threshold(L_cal, grid, alpha=float(alpha))
        j = int(np.searchsorted(grid, res.lam))
        d = res.to_dict()
        out.append({"alpha": float(alpha), "beta_hat": res.lam, "achieved": res.achieved,
                    "usable": d["usable"], "floor_risk_max": d["floor_risk_max"],
                    "floor_frac_above_alpha": d["floor_frac_above_alpha"],
                    "risk_on_calibration": res.risk, "bound": res.bound,
                    "n_calibration_docs": res.n,
                    "n_inner_fit_docs": int((half == 0).sum()),
                    "realised_on_dev_eval": float(L_ev[:, j].mean()),
                    "finite_sample_term": 1.0 / (res.n + 1.0)})
    return out


def chosen_features(step1, traces, arms, conformal_seed: int) -> dict:
    """{option: features} of the set that ``c3b_feature_choice.py`` chose, for the traces it chose on."""
    d = json.loads(Path(step1).read_text())
    if d["inputs"]["traces"]["sha256"] != sha256_file(traces):
        raise SystemExit(f"{step1} chose features on other traces than {traces}")
    if sorted(d["arms"]) != sorted(arms) or d["conformal_seed"] != conformal_seed:
        raise SystemExit(f"{step1} used other arms or another conformal seed than this fit")
    s = d["sets"][d["chosen"]]
    return {"position_features": [f for f in s["position_features"] if f not in STRUCTURAL_FEATURES],
            "structural_features": [f for f in s["position_features"] if f in STRUCTURAL_FEATURES],
            "field_features": list(s["field_features"])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", required=True, help="*.dataset.json or parquet of one task run")
    ap.add_argument("--manifest", required=True, help="the committed task split (0 = fit half)")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--position-features", nargs="*", default=list(POSITION_FEATURES),
                    help="per-position, from the step's own forward pass; also delta_ell, "
                         "top1_changed and no_prev, the change since the previous step")
    ap.add_argument("--field-features", nargs="*", default=list(DECODE_FEATURES),
                    help="per-state, over every masked position or (block_*, log_n_eligible) over "
                         "the active block; pass none for a purely per-position fit")
    ap.add_argument("--structural-features", nargs="*", default=list(STRUCTURAL_FEATURES),
                    help="per-position, read off the canvas rather than the logits; these "
                         "are what the ranking is actually made of (see the docstring)")
    ap.add_argument("--features", default=None, metavar="STEP1.json",
                    help="the output of c3b_feature_choice.py on these traces: fit the set it "
                         "chose (deviation 32); not with the three lists above")
    ap.add_argument("--block-length", type=int, default=32,
                    help="the block layout the decoder will use, for block_rel_pos")
    ap.add_argument("--active-block-only", action="store_true",
                    help="keep only each state's lowest masked block, the one a "
                         "sequential block decoder would be scoring; see "
                         "active_block_mask for why the other ~72%% of trace rows are "
                         "off-distribution at decode time")
    ap.add_argument("--knots", type=int, default=DEFAULT_KNOTS)
    ap.add_argument("--n-boot", type=int, default=2000, help="for the development check")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--betas", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5, 1.0],
                    help="step-risk budgets the development check replays")
    ap.add_argument("--crc-alphas", type=float, nargs="+", default=[0.01, 0.025, 0.05, 0.1],
                    help="risk levels to calibrate a conformal budget for")
    ap.add_argument("--conformal-seed", type=int, default=2,
                    help="hash_halves seed splitting the fit half into the model half "
                         "(fits the frozen calibrator) and the calibration half (sets "
                         "beta); distinct from the dev check's 1 and crc_dev's 3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    refuse_overwrite(a.out)
    if a.features:
        for k, v in chosen_features(a.features, a.traces, a.arms, a.conformal_seed).items():
            if getattr(a, k) != ap.get_default(k):
                raise SystemExit(f"--features sets --{k.replace('_', '-')}; do not give both")
            setattr(a, k, v)

    split = load_split(a.manifest, trace_meta(a.traces).get("dataset"))
    # A block-decoded trace still holds every masked position of the span, so fitting on all
    # of them would repeat the G1 mistake (deviation 30) on the very traces meant to end it.
    trace_block = require_active_block(a.traces, a.active_block_only, a.block_length)
    fit_docs = sorted(d for d, h in split.items() if h == 0)
    rows = load_fit_rows(a.traces, a.arms, fit_docs, a.position_features,
                         a.structural_features, a.block_length,
                         active_block_only=a.active_block_only,
                         block_features=[f for f in a.field_features if f in BLOCK_FEATURES])
    # Structural features are per-position too, so the calibrator sees one list.
    per_position = tuple(a.position_features) + tuple(a.structural_features)
    n_docs = int(np.unique(rows.pos.doc_id).size)
    print(f"[c3b] {len(rows):,} decoder-state positions from {n_docs} fit-half documents "
          f"({', '.join(a.arms)})", flush=True)

    grid = crc_grid()
    check = dev_check(rows, per_position, a.field_features, a.knots, a.n_boot,
                      a.seed, a.betas, a.crc_alphas, grid)
    auc = check["within_state_auc"]
    print(f"[c3b] dev check: within-state AUC ell {auc['ell']['macro']:.4f} -> c3b "
          f"{auc['c3b']['macro']:.4f}"
          + (f" (c3a {auc['c3a']['macro']:.4f})" if "c3a" in auc else ""), flush=True)
    acc = check["commit_accuracy"]
    print(f"[c3b] dev check: top-1 commit acc ell {acc['ell']['top1']:.4f} -> c3b "
          f"{acc['c3b']['top1']:.4f}"
          + (f" (c3a {acc['c3a']['top1']:.4f})" if "c3a" in acc else "")
          + f"; top-4 {acc['ell']['top4']:.4f} -> {acc['c3b']['top4']:.4f}", flush=True)
    print(f"[c3b] dev check: log-loss {check['log_loss']['raw']:.4f} (raw) -> "
          f"{check['log_loss']['c3b']:.4f} (c3b)", flush=True)
    for b in check["budget_realisation"]:
        print(f"[c3b] beta={b['beta']:<5g} commits {b['mean_commit']:.2f}/step, "
              f"predicted {b['predicted_errors_per_step']:.4f} vs realised "
              f"{b['realised_errors_per_step']:.4f} errors/step (ratio {b['ratio']:.2f})",
              flush=True)

    names = list(per_position) + list(a.field_features)

    # SPLIT CONFORMAL.  The theorem needs the calibration losses to be exchangeable with
    # an unseen document's, and each loss is a functional of pi_hat.  Fitting pi_hat on
    # every fit-half document and then calibrating beta on those same documents breaks
    # exactly that: the calibration losses are in-sample and a report-half document's are
    # not, so R_n is optimistic and beta_hat comes out too large.  Measured on MBPP, that
    # inflation was real: beta_hat at alpha = 0.025 fell from 0.3705 to 0.2954 once the
    # halves were separated.  The frozen calibrator is therefore the MODEL-half fit, and
    # beta is calibrated on the disjoint CALIBRATION half.  Refitting on everything
    # afterwards because more data is better would calibrate beta for a pi_hat the
    # decoder does not use, and reopen the hole.
    docs = np.unique(rows.pos.doc_id)
    half = hash_halves(docs, a.conformal_seed)
    model_docs, calib_docs = docs[half == 0], docs[half == 1]
    model_rows = rows.select(np.isin(rows.pos.doc_id, model_docs))
    calib_rows = rows.select(np.isin(rows.pos.doc_id, calib_docs))

    cal = PositionLogistic(position_features=tuple(per_position),
                           field_features=tuple(a.field_features), n_knots=a.knots)
    cal.fit(model_rows.pos.ell, model_rows.pos.agree, model_rows.features(names),
            pool_weights(model_rows.pos))
    if not cal.converged:
        if a.features:
            raise SystemExit("the final fit did not converge; nothing is written")
        print("[c3b] WARNING: the final fit did not converge", flush=True)
    if cal.constant:
        print(f"[c3b] WARNING: {cal.constant} never varied in the model half", flush=True)
    print(f"[c3b] split conformal: calibrator on {model_docs.size} documents, budget on "
          f"the disjoint {calib_docs.size}", flush=True)

    from c3.crc import budget_loss_matrix, crc_threshold

    p_cal = cal.predict_arrays(calib_rows.pos.ell, calib_rows.features(names))
    L_cal, _ = budget_loss_matrix(p_cal, calib_rows.pos.agree, calib_rows.pos.state_id,
                                  calib_rows.pos.doc_id, grid)
    crc = []
    for alpha in a.crc_alphas:
        res = crc_threshold(L_cal, grid, alpha=float(alpha))
        crc.append(res.to_dict())
        if res.achieved:
            flag = ""
        elif res.side_condition_holds:
            flag = "  [floor budget; guaranteed only because every document clears alpha there]"
        else:
            flag = ("  [NOT USABLE: no grid budget clears the bound and "
                    f"{res.floor_frac_above_alpha:.0%} of documents exceed alpha at the "
                    f"floor -- do not put this in a table]")
        print(f"[c3b] CRC alpha={alpha:<6g} beta_hat={res.lam:.4f} "
              f"(risk {res.risk:.4f}, bound {res.bound:.4f}, n={res.n}){flag}", flush=True)
    if not any(r["usable"] for r in crc):
        print("[c3b] WARNING: no requested alpha yielded a usable budget", flush=True)

    # What the split costs the ranking, on the calibration half, which the frozen
    # calibrator did not see.  The all-documents fit did see it, so its number here is an
    # upper bound rather than a comparison -- it bounds the cost, it is not to be quoted.
    full = PositionLogistic(position_features=tuple(per_position),
                            field_features=tuple(a.field_features), n_knots=a.knots)
    full.fit(rows.pos.ell, rows.pos.agree, rows.features(names), pool_weights(rows.pos))
    split_cost = {
        "n_model_docs": int(model_docs.size), "n_calibration_docs": int(calib_docs.size),
        "frozen_top1_on_calibration_half": top_k_commit_accuracy(p_cal, calib_rows)["top1"],
        "all_documents_top1_on_calibration_half_OPTIMISTIC": top_k_commit_accuracy(
            full.predict_arrays(calib_rows.pos.ell, calib_rows.features(names)),
            calib_rows)["top1"],
        "note": "the second fit saw these documents, so it is an upper bound on what the "
                "split costs, not a comparison, and is not to be quoted",
    }
    print(f"[c3b] split cost: top-1 on the calibration half "
          f"{split_cost['frozen_top1_on_calibration_half']:.4f} frozen vs "
          f"{split_cost['all_documents_top1_on_calibration_half_OPTIMISTIC']:.4f} "
          f"all-documents (optimistic)", flush=True)

    meta = trace_meta(a.traces)
    rec = {
        "what": "C3b calibrator (G1), frozen: pi_hat(ell, x_i, s) on the per-position "
                "statistics of the step plus the decode-time field features, fitted on "
                "the fit half only",
        "calibrator": cal.to_dict(),
        "calibrator_fitted_on": "the model half of the fit half; the conformal budget is "
                                "calibrated on the disjoint calibration half, and this is "
                                "the calibrator that budget belongs to (see crc.split)",
        "features_chosen_by": {"path": a.features, "sha256": sha256_file(a.features)} if a.features else None,
        "position_features": list(a.position_features),
        "structural_features": list(a.structural_features),
        "block_length": int(a.block_length),
        "active_block_only": bool(a.active_block_only),
        "state_features_over": {f: "active block" if f in BLOCK_FEATURES else "every masked position"
                                for f in a.field_features},
        # block_progress counts blocks of this many slots; run_t12.py refuses another length.
        "gen_length": GEN_LENGTH,
        "field_features": list(a.field_features),
        "arms": list(a.arms), "weights": "pool (calibrators.pool_weights)",
        "n_fit_docs": n_docs, "n_fit_positions": int(len(rows)),
        "n_calibrator_docs": int(model_docs.size),
        "n_calibrator_positions": int(len(model_rows)),
        "n_fit_states": int(np.unique(rows.pos.state_id).size),
        # Over the model half, so these and the calibrator's feature_ranges describe the
        # same rows: the ones the frozen fit actually saw.
        "feature_quantiles": feature_summary(model_rows, cal.used),
        "crc": {"what": "conformal step-risk budget, calibrated on the fit half; the "
                        "loss is the share of a step's eligible positions committed "
                        "wrongly, replayed on teacher-forced trace states (see c3.crc "
                        "on what free-running decode does not inherit)",
                "grid": grid.tolist(), "levels": crc,
                "split": "split conformal: the frozen calibrator is fitted on the model "
                         "half and beta is calibrated on the disjoint calibration half, "
                         "so a calibration document is scored by a calibrator that never "
                         "saw it, as a report-half document will be",
                "conformal_seed": int(a.conformal_seed), "split_cost": split_cost},
        "traces": {"path": a.traces, "sha256": sha256_file(a.traces),
                   "block_length": trace_block,
                   # What c3b_budget_transfer.py must find again in the test traces.
                   "design": trace_design(meta),
                   **{k: meta.get(k) for k in ("model", "variant", "precision", "dataset",
                                               "git_commit", "revision") if k in meta}},
        "split": {"path": a.manifest, "sha256": sha256_file(a.manifest), "fit_half": 0},
        "dev_check": check,
        "provenance": provenance(),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # newline="" so the bytes do not depend on the platform: Python's text mode turns
    # "\n" into "\r\n" on Windows, and an artifact carries a sha256 that other artifacts
    # record, so the same fit on two machines would otherwise disagree about its own hash.
    out.write_text(json.dumps(rec, indent=1, default=float), newline="")
    print(f"[c3b] calibrator ({', '.join(cal.used)}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
