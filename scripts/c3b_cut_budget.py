#!/usr/bin/env python3
"""Conformal cutoffs for C3b when it commits by a cutoff in place of a budget.  (deviation 35, *If a cutoff is chosen*)

    python scripts/c3b_cut_budget.py --c3b artifacts/c3/g3_<model>_fp16_c3b-gsm8k-train.json \\
        [--strict artifacts/c3/g3_<model>_fp16_c3bstrict-gsm8k-train.json] \\
        --traces <the fit's traces>.dataset.json --manifest artifacts/split_manifest_gsm8k-train.json --out OUT.json

The same loss, levels and calibration half as the budget (``fit_c3b_calibrator.py``): the share of a step's eligible
positions committed wrongly, a wrong token being one that differs from the reference, also with ``--strict``.  Only the rule
that is replayed differs: every position with pi_hat >= tau.  The sets grow as tau falls, so the loss does not fall on the
grid of 1 - tau, which is fixed here and depends on no data.  First the plain budgets are computed again and must equal the
fit's; otherwise these are not its data.  ``c3b_budget_transfer.py --budgets`` then checks the result on split 0.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from c3b_adj_budget import check_plain, scored_rows
from fit_c3b_calibrator import refuse_overwrite
from c3.assemble import trace_meta
from c3.crc import budget_loss_matrix, crc_threshold, cutoff
from c3.data.tasks import load_split
from c3.frame import hash_halves
from c3.provenance import collect as provenance, sha256_file

_X = np.linspace(np.log(.999 / .001), np.log(.005 / .995), 80)      # even in logit(tau), from cautious to bold
GRID = 1.0 - 1.0 / (1.0 + np.exp(-_X))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("c3b", "traces", "manifest", "out"):
        ap.add_argument(f"--{x}", required=True)
    ap.add_argument("--strict", help="the calibrator of fit_c3b_strict.py: cutoffs for c3b_cut_strict")
    a = ap.parse_args(argv)
    refuse_overwrite(a.out)

    fit = json.loads(Path(a.c3b).read_text())
    for what, path in (("traces", a.traces), ("split", a.manifest)):
        if fit[what]["sha256"] != sha256_file(path):
            raise SystemExit(f"{path} is not the {what} file of {a.c3b}")
    split = load_split(a.manifest, trace_meta(a.traces).get("dataset"))
    docs = np.array(sorted(d for d, h in split.items() if h == 0), np.int64)
    docs = docs[hash_halves(docs, int(fit["crc"]["conformal_seed"])) == 1].tolist()
    rows, p = scored_rows(fit, a.traces, docs)
    check_plain(fit, rows, p)
    if a.strict:
        strict = json.loads(Path(a.strict).read_text())
        if strict.get("label") != "strict" or strict["plain"]["sha256"] != sha256_file(a.c3b):
            raise SystemExit(f"{a.strict} is not the strict-label version of {a.c3b}")
        rows, p = scored_rows(strict, a.traces, docs)
    L, _ = budget_loss_matrix(p, rows.pos.agree, rows.pos.state_id, rows.pos.doc_id, GRID, cut=True)
    levels = [crc_threshold(L, GRID, alpha=float(c["alpha"])).to_dict() for c in fit["crc"]["levels"]]
    for r in levels:
        r["tau"] = float(cutoff(r["lambda"]))
    used = a.strict or a.c3b
    rec = {"what": "conformal cutoffs of C3b (deviation 35)", "policy": "c3b_cut_strict" if a.strict else "c3b_cut", "adj": 0.0,
           "crc": {"grid": GRID.tolist(), "grid_is": "1 - tau", "levels": levels, "conformal_seed": fit["crc"]["conformal_seed"]},
           "inputs": {k: {"path": v, "sha256": sha256_file(v)} for k, v in
                      (("fit", used), ("c3b", a.c3b), ("traces", a.traces), ("manifest", a.manifest))},
           "provenance": provenance()}
    Path(a.out).write_text(json.dumps(rec, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    for r in levels:
        print(f"[cut] alpha {r['alpha']:g}: tau {r['tau']:.4f}, risk {r['risk']:.4f}" + ("" if r["usable"] else "  [NOT USABLE]"))
    print(f"[cut] {rec['policy']}, {levels[0]['n_units']} documents -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
