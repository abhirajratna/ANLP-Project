#!/usr/bin/env python3
"""G1 audit: do C3b's gain and its conformal budget hold on the rows a decoder ranks?

    python scripts/c3b_active_block_audit.py \\
        --fit artifacts/c3/llada-8b-instruct_fp16_c3b-mbpp.json \\
        --fit-active artifacts/c3/llada-8b-instruct_fp16_c3b-mbpp-activeblock.json \\
        --traces <c1-llada-instruct-mbpp-v2>.dataset.json \\
        --manifest artifacts/split_manifest_mbpp.json --out artifacts/c3/g1_active_block_mbpp.json

The frozen G1 fits score a state over its whole masked span.  T12 decodes blocks of 32 and
ranks only the first unfinished one, so this reads the same fit-half documents twice, with
all rows and with each state's active block only, and reports

* ``budget``: the frozen budget of ``--fit``, its risk over all rows of its calibration
  documents (as calibrated) and over their active-block rows, beside the budget calibrated
  on active-block rows (``--fit-active``);
* ``dev``: the development check on both row sets, with the paired document bootstrap of
  the top-1 gain, the log-loss gains and the share of forced commits;
* ``first_step``: whether a 256-slot decode starts inside the fitted feature ranges.

Neither budget is a decode-time budget: in these traces the earlier blocks are not fully
committed.  Fit half only (``split == 0``).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from fit_c3b_calibrator import crc_grid, dev_check, load_fit_rows
from c3.assemble import trace_meta
from c3.calibrators import PositionLogistic
from c3.crc import budget_loss_matrix
from c3.data.tasks import load_split
from c3.frame import hash_halves
from c3.provenance import collect as provenance, sha256_file

GEN_LENGTH = 256


def budget_risk(cal, rows, docs, betas) -> list:
    """Mean over ``docs`` of the conformal loss of ``cal`` at each budget."""
    sub = rows.select(np.isin(rows.pos.doc_id, docs))
    names = list(cal.position_features) + list(cal.field_features)
    p = cal.predict_arrays(sub.pos.ell, sub.features(names))
    order = np.argsort(betas)
    L, _ = budget_loss_matrix(p, sub.pos.agree, sub.pos.state_id, sub.pos.doc_id,
                              np.asarray(betas, np.float64)[order])
    out = np.empty(len(betas))
    out[order] = L.mean(axis=0)
    return out.tolist()


def dev_summary(chk: dict) -> dict:
    ll = chk["log_loss"]
    return {"n_dev_eval_docs": chk["n_dev_eval_docs"],
            "top1": {k: v["top1"] for k, v in chk["commit_accuracy"].items() if "top1" in v},
            "top1_gain_over_ell": chk["commit_accuracy"]["c3b_top1_gain_over_ell"],
            "log_loss_gain_over_c3a": {"value": ll.get("gain_over_c3a"),
                                       "ci": ll.get("gain_over_c3a_ci")},
            "budget_realisation": chk["budget_realisation"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", required=True)
    ap.add_argument("--fit-active", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    fit, act = (json.loads(Path(p).read_text()) for p in (a.fit, a.fit_active))
    if fit.get("active_block_only") or not act.get("active_block_only"):
        raise SystemExit("--fit wants the all-rows fit, --fit-active the --active-block-only one")
    if fit["traces"]["sha256"] != sha256_file(a.traces):
        raise SystemExit(f"{a.fit} was not fitted on {a.traces}")
    split = load_split(a.manifest, trace_meta(a.traces).get("dataset"))
    fit_docs = sorted(d for d, h in split.items() if h == 0)
    cal = PositionLogistic.from_dict(fit["calibrator"])
    structural = tuple(fit["structural_features"])
    per_position = tuple(cal.position_features)
    base = tuple(f for f in per_position if f not in structural)

    dev, risk, halves = {}, {}, None
    levels = fit["crc"]["levels"]
    betas = [c["lambda"] for c in levels]
    for key, only in (("all_rows", False), ("active_block", True)):
        rows = load_fit_rows(a.traces, fit["arms"], fit_docs, base, structural,
                             int(fit["block_length"]), active_block_only=only)
        docs = np.unique(rows.pos.doc_id)
        if halves is None:
            half = hash_halves(docs, int(fit["crc"]["conformal_seed"]))
            halves = docs[half == 1]
        risk[key] = budget_risk(cal, rows, halves, betas)
        dev[key] = dev_summary(dev_check(rows, per_position, tuple(cal.field_features),
                                         cal.n_knots, a.n_boot, 0, (0.05, 0.1, 0.25, 0.5, 1.0),
                                         (0.05,), crc_grid()))
        print(f"[audit] {key}: {len(rows):,} rows, top-1 gain "
              f"{dev[key]['top1_gain_over_ell']}", flush=True)

    refit = {c["alpha"]: c for c in act["crc"]["levels"]}
    budget = []
    for c, r_all, r_act in zip(levels, risk["all_rows"], risk["active_block"]):
        if abs(r_all - c["risk"]) > 1e-6:
            raise SystemExit(f"alpha {c['alpha']}: risk {r_all} on the calibration documents, the "
                             f"fit recorded {c['risk']}; these are not the rows it used")
        r = refit.get(c["alpha"], {})
        budget.append({"alpha": c["alpha"], "beta_hat": c["lambda"], "usable_as_calibrated":
                       c["usable"], "risk_all_rows": r_all, "risk_active_block": r_act,
                       "alpha_exceeded_on_active_block": r_act > c["alpha"],
                       "active_block_refit": {"beta_hat": r.get("lambda"), "usable": r.get("usable"),
                                              "risk": r.get("risk")}})
    ranges = cal.feature_ranges or {}
    first = {}
    if "log_n_masked" in ranges:
        v = math.log(GEN_LENGTH)
        first["log_n_masked"] = {"value": v, **ranges["log_n_masked"],
                                 "outside": not ranges["log_n_masked"]["min"] <= v
                                 <= ranges["log_n_masked"]["max"]}
    rec = {"what": __doc__.split("\n")[0], "holdout": "fit half only (split == 0)",
           "task": fit["traces"]["dataset"], "n_fit_docs": len(fit_docs),
           "n_calibration_docs": int(halves.size), "budget": budget, "dev": dev,
           "first_step": first,
           "inputs": {k: {"path": p, "sha256": sha256_file(p)} for k, p in
                      (("fit", a.fit), ("fit_active", a.fit_active), ("traces", a.traces),
                       ("manifest", a.manifest))},
           "provenance": provenance()}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, default=float), newline="\n")
    for b in budget:
        print(f"[audit] alpha {b['alpha']:g}: beta {b['beta_hat']:.4f}, risk {b['risk_all_rows']:.3f} "
              f"all rows, {b['risk_active_block']:.3f} active block; refit "
              f"{b['active_block_refit']}")
    print(f"[audit] first step: {first}\n[audit] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
