#!/usr/bin/env python3
"""Is C3b better trained on "this commit keeps the path right" than on "this token is right"?  Deviation 34.

    python scripts/c3b_safe_label.py --traces <block-decoded gsm8k-train traces>.dataset.json \\
        --manifest artifacts/split_manifest_gsm8k-train.json \\
        --features artifacts/c3/g3_feature_choice_llada-8b-instruct_gsm8k-train.json --out OUT.json

C3b's label is 1 if the token equals the reference.  The *safe* label is 1 only if, besides, every
token that the trace commits before it or in the same step is right at this state too: then the whole jump stays on the
path.  This is the trajectory contraction of Sakurai et al. (arXiv:2610.31576) with the reference answer as the path.

Rules compared, on the active block of a train split's block-decoded traces, model half only, cross-fitted by document:

    threshold     commit every position with raw confidence above a cutoff (Fast-dLLM)
    topk          commit a fixed number
    c3b           C3b as it is: plain label, budget on the sum of 1 - pi_hat
    plain_each    plain label, every position with pi_hat above a cutoff
    safe_each     safe label, every position with pi_hat above a cutoff
    safe_budget   safe label, C3b's budget

Measure: the share of steps that commit at least one wrong token, when the rules commit the same number of tokens per
step on average: 4 on the states of the k = 4 decoder and 8 on those of k = 8.  No decoding, no answer scored.
``decide`` has the rule, fixed before the first run.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from c3b_budget_transfer import check_coverage
from c3b_feature_choice import cross_fit
from fit_c3b_calibrator import (ARMS, FitRows, chosen_features, load_fit_rows, refuse_overwrite,
                                require_active_block)
from c3.assemble import trace_meta
from c3.calibrators import BLOCK_FEATURES
from c3.crc import state_units
from c3.data.tasks import load_split
from c3.frame import hash_halves
from c3.provenance import collect as provenance, sha256_file
from c3.rng import derive_seed
from c3.stats import doc_boot_counts, percentile_ci

TARGETS = {4: "decoder:topk_conf:k4", 8: "decoder:topk_conf:k8"}
RULES = ("threshold", "topk", "c3b", "plain_each", "safe_each", "safe_budget")
SAFE = ("safe_each", "safe_budget")
LEVEL = 0.05 / len(SAFE)          # two candidates, so each gets a 97.5% interval
N_KNOBS = 400


def safe_label(agree, commit_in, unit) -> np.ndarray:
    """1 where no position of the state committed up to and including this one's step is wrong."""
    wrong = np.asarray(agree) == 0
    first = np.full(int(unit.max()) + 1, np.inf)
    np.minimum.at(first, unit[wrong], np.asarray(commit_in, np.float64)[wrong])
    return (commit_in < first[unit]).astype(np.float64)


def both_labels(traces, arms, docs, f: dict, block: int) -> tuple[FitRows, np.ndarray, np.ndarray]:
    """(active-block rows of ``docs`` with the plain label, the safe label, each row's index in ``arms``)."""
    in_block = [x for x in f["field_features"] if x in BLOCK_FEATURES]
    per_arm = [load_fit_rows(traces, [arm], docs, f["position_features"], f["structural_features"], block,
                             active_block_only=True, block_features=in_block, commit_in=True) for arm in arms]
    safe = [safe_label(r.pos.agree, r.extra["commit_in"], state_units(r.pos.doc_id, r.pos.state_id)) for r in per_arm]
    arm = np.repeat(np.arange(len(per_arm)), [len(r) for r in per_arm])
    pos = {c: np.concatenate([getattr(r.pos, c) for r in per_arm]) for c in per_arm[0].pos.__dataclass_fields__
           if getattr(per_arm[0].pos, c) is not None}
    rows = FitRows(type(per_arm[0].pos)(**pos), {c: np.concatenate([r.extra[c] for r in per_arm]) for c in per_arm[0].extra
                                                 if c != "commit_in"})
    return rows, np.concatenate(safe), arm


def padded(unit, *cols) -> tuple[np.ndarray, list]:
    """(mask, each column as states x slots), a state's rows in their stored order."""
    o = np.argsort(unit, kind="stable")
    size = np.bincount(unit)
    slot = np.arange(unit.size) - np.repeat(np.r_[0, np.cumsum(size)[:-1]], size)
    mask = np.zeros((size.size, size.max()), bool)
    mask[unit[o], slot] = True
    out = []
    for c in cols:
        m = np.zeros(mask.shape)
        m[unit[o], slot] = np.asarray(c, np.float64)[o]
        out.append(m)
    return mask, out


def replay(score, wrong, mask, rule: str) -> tuple[np.ndarray, np.ndarray]:
    """(tokens committed, a wrong one among them), states x knobs, from cautious to bold.

    ``score``: states x slots, larger is committed first.  At least one token per step, as in the decoder."""
    o = np.argsort(np.where(mask, -score, np.inf), axis=1, kind="stable")
    s, w = np.take_along_axis(score, o, 1), np.take_along_axis(wrong, o, 1)
    size = mask.sum(1)
    if rule == "topk":
        n = np.minimum(np.arange(1, mask.shape[1] + 1)[None, :], size[:, None])
    else:
        cost = np.cumsum(1.0 - s, axis=1) if rule in ("c3b", "safe_budget") else -s
        cost = np.where(np.arange(mask.shape[1])[None, :] < size[:, None], cost, np.inf)
        knobs = np.unique(np.quantile(cost[np.isfinite(cost)], np.linspace(0, 1, N_KNOBS)))
        n = np.maximum(1, np.stack([(cost <= b).sum(1) for b in knobs], axis=1))
    return n, np.take_along_axis(np.cumsum(w, axis=1), n - 1, 1) > 0


def at_speed(n, bad, doc, counts, target: float) -> np.ndarray:
    """Share of steps with a wrong commit at ``target`` tokens per step: the sample, then each resample."""
    k = counts.shape[1]
    by = lambda m: np.stack([np.bincount(doc, m[:, j], k) for j in range(m.shape[1])], axis=1)
    w = np.vstack([np.ones(k), counts]).astype(np.float64)
    steps = w @ np.bincount(doc, minlength=k)
    speed, share = (w @ by(n)) / steps[:, None], (w @ by(bad)) / steps[:, None]
    if speed[0, 0] > target or speed[0, -1] < target:
        raise SystemExit(f"{target:g} tokens per step is outside what a rule reaches ({speed[0, 0]:.2f} to {speed[0, -1]:.2f})")
    return np.array([np.interp(target, a, b) for a, b in zip(speed, share)])


def decide(known: list, gain: dict) -> str:
    """``known``: interval of bad steps, top-k minus threshold, at 4 tokens per step.  ``gain``: per safe
    rule (value, interval) of bad steps, C3b minus that rule, averaged over both speeds.

    October's decoding at 4 tokens per step had the threshold clearly ahead of top-k.  If the measure does not show that, it
    says nothing about decoding and nothing is added.  Else the safe rule with the larger gain is
    added to the development run if its interval lies above 0."""
    if known[0] <= 0:
        return "none: the measure does not reproduce the known order of top-k and the threshold"
    best = max(SAFE, key=lambda r: gain[r][0])
    return best if gain[best][1][0] > 0 else "none: no safe rule is clearly better than C3b"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--features", required=True, help="the output of c3b_feature_choice.py on these traces")
    ap.add_argument("--doc-ids", default=None, help="the collection's problem list, if it had one")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--conformal-seed", type=int, default=2, help="as in fit_c3b_calibrator.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    refuse_overwrite(a.out)

    meta = trace_meta(a.traces)
    task = str(meta.get("dataset"))
    if not task.endswith("-train"):
        raise SystemExit(f"C3b is developed on a train split, these traces are of {task}")
    block = (meta.get("config") or {}).get("block_length")
    if not block:
        raise SystemExit(f"{a.traces} is not block-decoded")
    require_active_block(a.traces, True, block)
    absent = set(TARGETS.values()) - set(a.arms)
    if absent:
        raise SystemExit(f"the comparison needs the states of {sorted(absent)}")
    docs = np.array(sorted(load_split(a.manifest, task)), np.int64)
    if a.doc_ids:
        d = json.loads(Path(a.doc_ids).read_text())
        if d.get("task") != task or set(d["doc_ids"]) - set(docs.tolist()):
            raise SystemExit(f"{a.doc_ids} is not a list of {task} problems in the manifest")
        docs = np.array(sorted(d["doc_ids"]), np.int64)
    model_half = docs[hash_halves(docs, a.conformal_seed) == 0]
    missing = check_coverage(a.traces, a.arms, model_half.tolist(), meta)

    f = chosen_features(a.features, a.traces, a.arms, a.conformal_seed)
    rows, safe, arm = both_labels(a.traces, a.arms, model_half, f, block)
    codes = np.unique(rows.pos.doc_id)
    folds = np.array([derive_seed(0, "feature-choice", str(int(d))) % a.folds for d in codes])[
        np.searchsorted(codes, rows.pos.doc_id)]
    print(f"[safe] {task}: {len(rows):,} active-block rows of {codes.size} documents; label 1 in "
          f"{rows.pos.agree.mean():.3f} (plain), {safe.mean():.3f} (safe)", flush=True)

    per_position = f["position_features"] + f["structural_features"]
    plain, ok1 = cross_fit(rows, folds, per_position, f["field_features"])
    strict, ok2 = cross_fit(FitRows(replace(rows.pos, agree=safe), rows.extra), folds, per_position, f["field_features"])
    if not (ok1 and ok2):
        raise SystemExit("a fit did not converge, so the comparison does not decide")
    score = {"threshold": rows.pos.ell, "topk": rows.pos.ell, "c3b": plain, "plain_each": plain,
             "safe_each": strict, "safe_budget": strict}

    counts = doc_boot_counts(codes.size, a.n_boot, label="c3b-safe-label")
    bad = {}
    for target, name in TARGETS.items():
        keep = arm == a.arms.index(name)
        unit = state_units(rows.pos.doc_id[keep], rows.pos.state_id[keep])
        doc = np.empty(int(unit.max()) + 1, np.int64)
        doc[unit] = np.searchsorted(codes, rows.pos.doc_id[keep])
        mask, cols = padded(unit, 1 - rows.pos.agree[keep], *[score[r][keep] for r in RULES])
        for r, s in zip(RULES, cols[1:]):
            bad[r, target] = at_speed(*replay(s, cols[0], mask, r), doc, counts, target)
    both = {r: (bad[r, 4] + bad[r, 8]) / 2 for r in RULES}

    def diff(x, y, level=0.05):
        d = x - y
        return [float(d[0]), [float(v) for v in percentile_ci(d[1:], level)]]

    gain = {r: diff(both["c3b"], both[r], LEVEL) for r in SAFE}
    known = diff(bad["topk", 4], bad["threshold", 4])
    rec = {"what": "deviation 34: C3b with the plain and with the safe label, on train traces", "task": task,
           "model": meta.get("model"), "decision": decide(known[1], gain),
           "decides": "the decision counts for LLaDA on GSM8K only; the other cells are reported",
           "bad_steps": {r: {str(t): diff(bad[r, t], 0 * bad[r, t]) for t in TARGETS} for r in RULES},
           "fewer_bad_steps_than_c3b": gain, "gain_level": 1 - LEVEL,
           "topk_minus_threshold_at_4": known,
           "threshold_minus": {r: {**{str(t): diff(bad["threshold", t], bad[r, t]) for t in TARGETS},
                                   "both": diff(both["threshold"], both[r])} for r in RULES if r != "threshold"},
           "label_share": {"plain": float(rows.pos.agree.mean()), "safe": float(safe.mean())},
           "n_docs": int(codes.size), "missing_docs": missing, "folds": a.folds, "n_boot": a.n_boot, "arms": a.arms,
           "conformal_seed": a.conformal_seed, "holdout": "model half of the train split; the calibration half is not read",
           "inputs": {k: {"path": str(v), "sha256": sha256_file(v)} for k, v in
                      (("traces", a.traces), ("manifest", a.manifest), ("features", a.features))},
           "provenance": provenance()}
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    for r in RULES:
        print(f"[safe] {r:12s} steps with a wrong commit: " + "  ".join(f"{t}/step {bad[r, t][0]:.4f}" for t in TARGETS))
    for r in SAFE:
        print(f"[safe] c3b minus {r}: {gain[r][0]:+.4f} [{gain[r][1][0]:+.4f}, {gain[r][1][1]:+.4f}] ({1 - LEVEL:.1%})")
    print(f"[safe] decision: {rec['decision']}\n[safe] wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
