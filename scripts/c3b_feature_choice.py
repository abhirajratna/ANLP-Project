#!/usr/bin/env python3
"""Which features does C3b's final version use?  Step 1 of deviation 32.

    python scripts/c3b_feature_choice.py --traces <block-decoded gsm8k-train traces>.dataset.json \\
        --manifest artifacts/split_manifest_gsm8k-train.json \\
        --doc-ids artifacts/c3/g3_fit_docs_gsm8k-train.json --out artifacts/c3/g3_feature_choice_gsm8k.json

Compares, on the active block of a train split's block-decoded traces:

    F0  the G1 features (state features over every masked position)
    F1  the same with the state features of the active block instead
    F2  F1 plus the change of a position's prediction since the previous step

Cross-fitted by document inside the model half; the half that later calibrates beta is not read.
The rule: F1, unless F0's log loss is lower by a 95% interval that excludes 0; F2 instead of F1 only
if its gain excludes 0.  F0 has to win clearly because a comparison on traces cannot see that its
features take other values in a 256-token decode.  The fits are held fixed in the bootstrap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from fit_c3b_calibrator import (ARMS, load_fit_rows, refuse_overwrite, require_active_block, scores,
                                top1_gain)
from c3b_budget_transfer import check_coverage
from c3.assemble import trace_meta
from c3.calibrators import (BLOCK_FEATURES, CHANGE_FEATURES, DECODE_FEATURES, POSITION_FEATURES,
                            STRUCTURAL_FEATURES, PositionLogistic, pool_weights)
from c3.data.tasks import load_split
from c3.frame import hash_halves
from c3.provenance import collect as provenance, sha256_file
from c3.rng import derive_seed
from c3.stats import doc_boot_counts, percentile_ci

BASE = tuple(POSITION_FEATURES) + tuple(STRUCTURAL_FEATURES)
# Not block_progress: a decode fills blocks 0 to 7, most reference answers end by block 2, so the
# decoder would extrapolate it, which is what counts against F0.
IN_BLOCK = tuple(f for f in BLOCK_FEATURES if f != "block_progress")
SETS = {"F0": (BASE, tuple(DECODE_FEATURES)), "F1": (BASE, IN_BLOCK),
        "F2": (BASE + CHANGE_FEATURES, IN_BLOCK)}


def choose(gain: dict) -> str:
    """The rule of deviation 32; ``gain[a, b]`` is the interval of log loss(b) - log loss(a)."""
    if gain["F0", "F1"][0] > 0:
        return "F0"
    return "F2" if gain["F2", "F1"][0] > 0 else "F1"


def cross_fit(rows, folds: np.ndarray, position, state) -> tuple[np.ndarray, bool]:
    """(pi_hat of every row from a fit on the other folds' documents, all fits converged)."""
    names, p, ok = list(position) + list(state), np.full(len(rows), np.nan), True
    for f in np.unique(folds):
        tr = rows.select(folds != f)
        te = rows.select(folds == f)
        cal = PositionLogistic(position_features=tuple(position), field_features=tuple(state))
        cal.fit(tr.pos.ell, tr.pos.agree, tr.features(names), pool_weights(tr.pos))
        p[folds == f] = cal.predict_arrays(te.pos.ell, te.features(names))
        ok &= bool(cal.converged)
    return p, ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--doc-ids", default=None, help="the collection's problem list, if it had one; "
                    "every problem of the list (else of the manifest) must be in the traces")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--conformal-seed", type=int, default=2, help="as in fit_c3b_calibrator.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    refuse_overwrite(a.out)

    meta = trace_meta(a.traces)
    task = str(meta.get("dataset"))
    if not task.endswith("-train"):
        raise SystemExit(f"the features are chosen on a train split, these traces are of {task}")
    block = (meta.get("config") or {}).get("block_length")
    if not block:
        raise SystemExit(f"{a.traces} is not block-decoded")
    require_active_block(a.traces, True, block)
    docs = np.array(sorted(load_split(a.manifest, task)), np.int64)
    if a.doc_ids:
        d = json.loads(Path(a.doc_ids).read_text())
        if d.get("task") != task or set(d["doc_ids"]) - set(docs.tolist()):
            raise SystemExit(f"{a.doc_ids} is not a list of {task} problems in the manifest")
        docs = np.array(sorted(d["doc_ids"]), np.int64)
    model_half = docs[hash_halves(docs, a.conformal_seed) == 0]

    missing = check_coverage(a.traces, a.arms, model_half.tolist(), meta)
    position = [f for f in SETS["F2"][0] if f not in STRUCTURAL_FEATURES]
    rows = load_fit_rows(a.traces, a.arms, model_half, position, STRUCTURAL_FEATURES, block,
                         active_block_only=True, block_features=IN_BLOCK)
    codes = np.unique(rows.pos.doc_id)
    fold_of = np.array([derive_seed(0, "feature-choice", str(int(d))) % a.folds for d in codes])
    folds = fold_of[np.searchsorted(codes, rows.pos.doc_id)]
    counts = doc_boot_counts(codes.size, a.n_boot, label="c3b-feature-choice")
    print(f"[features] {task}: {len(rows):,} active-block rows of {codes.size} documents", flush=True)

    p, s = {}, {}
    for name, (pos, state) in SETS.items():
        p[name], converged = cross_fit(rows, folds, pos, state)
        if not converged:
            raise SystemExit(f"a fit of {name} did not converge, so the comparison does not decide")
        s[name] = scores(p[name], rows, counts, codes)
    gain, compare = {}, {}
    for x, y in (("F0", "F1"), ("F2", "F1"), ("F2", "F0")):
        lx, ly = s[x]["log_loss"], s[y]["log_loss"]
        gain[x, y] = percentile_ci(ly["draws"] - lx["draws"])
        compare[f"{x} over {y}"] = {"log_loss_gain": ly["value"] - lx["value"],
                                    "ci": list(gain[x, y]),
                                    "top1_gain": top1_gain(p[x], p[y], rows, counts, codes)}
    pick = choose(gain)
    rec = {"what": "C3b's features, step 1 of deviation 32", "task": task, "model": meta.get("model"),
           "chosen": pick,
           "sets": {k: {"position_features": list(v[0]), "field_features": list(v[1])}
                    for k, v in SETS.items()},
           "log_loss": {k: v["log_loss"]["value"] for k, v in s.items()},
           "commit_accuracy": {k: v["commit_acc"] for k, v in s.items()},
           "comparisons": compare,
           "n_docs": int(codes.size), "n_model_half": int(model_half.size),
           "missing_docs": missing, "doc_ids_file": a.doc_ids, "folds": a.folds,
           "conformal_seed": a.conformal_seed, "n_boot": a.n_boot, "arms": list(a.arms),
           "holdout": "model half of the train split only; the half that calibrates beta is not read",
           "inputs": {k: {"path": v, "sha256": sha256_file(v)} for k, v in
                      (("traces", a.traces), ("manifest", a.manifest))}, "provenance": provenance()}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    for k, v in compare.items():
        print(f"[features] {k}: log-loss gain {v['log_loss_gain']:.5f} "
              f"[{v['ci'][0]:.5f}, {v['ci'][1]:.5f}], top-1 {v['top1_gain']['value']:+.4f}")
    print(f"[features] chosen: {pick} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
