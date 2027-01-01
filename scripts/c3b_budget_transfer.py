#!/usr/bin/env python3
"""Do conformal budgets calibrated on train problems hold on test problems?  (deviation 28)

    python scripts/c3b_budget_transfer.py \\
        --fit artifacts/c3/<C3b fit on gsm8k-train>.json \\
        --traces <block-decoded gsm8k test traces>.dataset.json \\
        --manifest artifacts/split_manifest_gsm8k.json --out artifacts/c3/g3_budget_transfer_gsm8k.json

Reads the test task's ``split == 0`` only.  For every alpha the fit was calibrated for, the
realised risk of its budget there, with a 95% document-bootstrap interval.  If the lower end
is above alpha the budget is recalibrated on those documents, with the calibrator as fitted
on train, and its guarantee covers ``split == 1`` only; otherwise the train budget stays and
its guarantee is conditional on exchangeability.  Both budgets and both risks are written in
either case.  The rule was fixed before any G3 trace existed; there is nothing to tune here.

``--budgets``: the output of ``c3b_adj_budget.py`` on this fit, when C3b has a neighbour cost.  Its budgets
are checked in place of the fit's, replayed with that cost.  The output of ``c3b_cut_budget.py`` likewise, if C3b
commits by a cutoff: then ``beta`` below is its grid value, the cutoff is ``c3.crc.cutoff(beta)``, and ``policy`` names
the version.  With the strict label ``--fit`` is the file of ``fit_c3b_strict.py``, which has no budgets of its own.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from c3b_adj_budget import scored_rows
from fit_c3b_calibrator import refuse_overwrite, trace_design
from c3.assemble import arm_filter, read_trace_table, trace_meta
from c3.crc import budget_loss_matrix, crc_threshold
from c3.data.tasks import base_task, load_split
from c3.provenance import collect as provenance, sha256_file
from c3.stats import doc_boot_counts, percentile_ci

MAX_EXCUSED = 0.01      # share of the split-0 documents an arm may lack, even with a recorded reason


def check_inputs(fit: dict, meta: dict) -> None:
    """The fit is on the train split of the traces' task, and the traces repeat its conditions."""
    tr, task = fit["traces"], str(meta.get("dataset"))
    if task.endswith("-train") or tr.get("dataset") != f"{task}-train":
        raise SystemExit(f"the fit is on {tr.get('dataset')}, the traces are of {task}; this wants a "
                         f"fit on a train split and traces of the same task's test set")
    block = (meta.get("config") or {}).get("block_length")
    if not fit.get("active_block_only") or not block or tr.get("block_length") != block:
        raise SystemExit(f"both must be block-decoded alike: fit {tr.get('block_length')}, traces {block}")
    diff = {k: (tr.get(k), meta.get(k)) for k in ("model", "revision", "precision")
            if tr.get(k) != meta.get(k)}
    # A document's loss is a mean over its states, so other states make another loss.
    was, now = tr.get("design"), trace_design(meta)
    if was is None:
        raise SystemExit("the fit does not record its traces' design; refit it")
    diff.update({k: (was.get(k), now[k]) for k in now if was.get(k) != now[k]})
    if diff:
        raise SystemExit(f"the fit and the traces differ in (fit, traces): {diff}")


def check_coverage(path, arms, want: list, meta: dict) -> dict:
    """Every wanted document in every arm, except those the collection itself recorded as too
    long or non-finite.  A part of the documents could turn the decision either way."""
    excused = {int(x["doc_id"]) for x in meta.get("excluded_too_long") or []}
    excused |= {int(d) for d in meta.get("doc_ids_failed") or []}
    missing = {}
    for arm in arms:
        t = read_trace_table(path, columns=["doc_id"],
                             filters=arm_filter(arm) + [("doc_id", "in", want)])
        lost = set(want) - set(t.column("doc_id").unique().to_pylist())
        if lost - excused:
            raise SystemExit(f"{path}: {arm} lacks {len(lost - excused)} of {len(want)} split-0 "
                             f"documents (first: {sorted(lost - excused)[:5]}) that the "
                             f"collection does not record as excluded or failed")
        if len(lost) > MAX_EXCUSED * len(want):
            raise SystemExit(f"{path}: {arm} lacks {len(lost)} of {len(want)} split-0 documents, all "
                             f"recorded as excluded or failed, but more than {MAX_EXCUSED:.0%}")
        missing[arm] = sorted(lost)
    return missing


def transfer(L: np.ndarray, grid: np.ndarray, levels: list, counts: np.ndarray) -> list:
    """One record per calibrated level, from the ``split == 0`` losses ``L`` (docs x grid)."""
    out = []
    for c in levels:
        j = int(np.argmin(np.abs(grid - c["lambda"])))
        if not np.isclose(grid[j], c["lambda"], rtol=1e-9):
            raise SystemExit(f"budget {c['lambda']} is not on the fit's grid")
        draws = (counts @ L[:, j]) / counts.sum(axis=1)
        lo, hi = percentile_ci(draws)
        re = crc_threshold(L, grid, alpha=float(c["alpha"])).to_dict()
        fails = bool(c["usable"] and lo > c["alpha"])
        none = fails and not re["usable"]
        out.append({
            "alpha": c["alpha"],
            "train": {"beta_hat": c["lambda"], "usable": c["usable"], "risk_on_calibration": c["risk"],
                      "risk_on_split0": float(L[:, j].mean()), "ci": [lo, hi]},
            "recalibrated_on_split0": {"beta_hat": re["lambda"], "usable": re["usable"],
                                       "risk": re["risk"], "bound": re["bound"]},
            "decision": ("no guarantee on train" if not c["usable"] else
                         "no budget, no guarantee" if none else "recalibrated" if fails else "train budget kept"),
            "beta": (None if not c["usable"] else
                     None if none else re["lambda"] if fails else c["lambda"]),
            "guarantee": (None if not c["usable"] or none else
                          "split == 1 only" if fails else
                          "conditional on train and test problems being exchangeable")})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", required=True)
    ap.add_argument("--budgets", default=None, help="c3b_adj_budget.py's output on this fit")
    ap.add_argument("--traces", required=True)
    ap.add_argument("--manifest", required=True, help="the TEST task's split manifest")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    refuse_overwrite(a.out)

    fit, meta = json.loads(Path(a.fit).read_text()), trace_meta(a.traces)
    check_inputs(fit, meta)
    adj, crc, policy = 0.0, fit.get("crc"), "c3b"
    if a.budgets:
        b = json.loads(Path(a.budgets).read_text())
        if b["inputs"]["fit"]["sha256"] != sha256_file(a.fit):
            raise SystemExit(f"{a.budgets} holds budgets of another fit than {a.fit}")
        adj, crc, policy = float(b["adj"]), b["crc"], b.get("policy", "c3b")
    if crc is None:
        raise SystemExit(f"{a.fit} has no budgets: give them with --budgets")
    split = load_split(a.manifest, meta["dataset"])
    want = sorted(d for d, h in split.items() if h == 0)
    missing = check_coverage(a.traces, fit["arms"], want, meta)
    rows, p = scored_rows(fit, a.traces, want)
    grid = np.asarray(crc["grid"], np.float64)
    L, docs = budget_loss_matrix(p, rows.pos.agree, rows.pos.state_id, rows.pos.doc_id, grid,
                                 adj=adj, position=rows.pos.position, cut=policy != "c3b")
    counts = doc_boot_counts(docs.size, a.n_boot, label="c3b-budget-transfer").astype(np.float64)
    levels = transfer(L, grid, crc["levels"], counts)

    rec = {"what": "conformal budgets calibrated on train, checked on split == 0 of the test set",
           "task": base_task(meta["dataset"]), "holdout": "split == 0 only; split == 1 is not read",
           "rule": "recalibrate on split == 0 when the 95% interval of the risk lies above alpha "
                   "(deviation 28)",
           "n_docs": int(docs.size), "n_split0": len(want),
           "missing_docs": missing, "policy": policy, "adj": adj,
           "n_boot": a.n_boot, "levels": levels,
           "note": "A risk above alpha whose interval includes alpha keeps the train budget; both "
                   "are printed so that a reader can see it. A recalibrated budget uses the "
                   "documents that triggered it, so its guarantee is not exact given the trigger; "
                   "the trigger needs high losses there, which make the budget smaller.",
           "inputs": {k: {"path": p, "sha256": sha256_file(p)} for k, p in
                      (("fit", a.fit), ("traces", a.traces), ("manifest", a.manifest),
                       *((("budgets", a.budgets),) if a.budgets else ()))},
           "provenance": provenance()}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, default=float), newline="\n")
    for r in levels:
        t = r["train"]
        print(f"[transfer] alpha {r['alpha']:g}: beta {t['beta_hat']:.4f}, risk on split 0 "
              f"{t['risk_on_split0']:.4f} [{t['ci'][0]:.4f}, {t['ci'][1]:.4f}] -> {r['decision']}")
    print(f"[transfer] {docs.size} of {len(want)} documents -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
