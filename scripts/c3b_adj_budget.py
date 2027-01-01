#!/usr/bin/env python3
"""Conformal budgets for C3b with a neighbour cost, from a frozen fit.  (deviation 32, *Guarantee*)

    python scripts/c3b_adj_budget.py --fit artifacts/c3/g3_<model>_fp16_c3b-gsm8k-train.json \\
        --traces <the fit's traces>.dataset.json --manifest artifacts/split_manifest_gsm8k-train.json \\
        --adj 2 --out artifacts/c3/g3_<model>_fp16_c3b-gsm8k-train_crc_adj2.json

``fit_c3b_calibrator.py`` calibrates beta for the plain rule.  With ``adj`` > 0 a step is filled by
``budget_greedy``, which commits other positions at the same beta, so it needs budgets of its own.  The
calibrator stays as fitted: beta is calibrated on the same calibration half, which that fit never saw,
with the same levels, on the same grid continued upwards: a position costs up to ``1 + adj`` times more, so
the top is raised by that factor.  The grid depends on no data, as the guarantee needs.  First the plain budgets are computed again and must equal the fit's;
otherwise these are not its data.

The loss is still agreement with the reference token by token.  It does not see the damage that
neighbours do to each other, which is what ``adj`` is for: the guarantee holds for this rule replayed on
teacher-forced states, not for a free-running decode, and is no evidence for the neighbour cost.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from fit_c3b_calibrator import load_fit_rows, refuse_overwrite
from c3.assemble import trace_meta
from c3.calibrators import BLOCK_FEATURES, PositionLogistic
from c3.crc import budget_loss_matrix, crc_threshold
from c3.data.tasks import load_split
from c3.frame import hash_halves
from c3.provenance import collect as provenance, sha256_file


def scored_rows(fit: dict, traces, docs) -> tuple:
    """(rows, pi_hat) of ``docs`` on the active block, by the fit's frozen calibrator."""
    cal = PositionLogistic.from_dict(fit["calibrator"])
    structural = tuple(fit["structural_features"])
    rows = load_fit_rows(traces, fit["arms"], docs,
                         tuple(f for f in cal.position_features if f not in structural),
                         structural, int(fit["block_length"]), active_block_only=True,
                         block_features=[f for f in cal.field_features if f in BLOCK_FEATURES])
    names = list(cal.position_features) + list(cal.field_features)
    return rows, cal.predict_arrays(rows.pos.ell, rows.features(names))


def wider(grid: np.ndarray, adj: float) -> np.ndarray:
    """The fit's geometric grid, continued with its own ratio until (1 + adj) times its top."""
    ratio = grid[-1] / grid[-2]
    k = int(np.ceil(np.log(1.0 + adj) / np.log(ratio) - 1e-9))
    return np.concatenate([grid, grid[-1] * ratio ** np.arange(1, k + 1)])


def levels_of(fit: dict, rows, p, grid: np.ndarray, adj: float = 0.0) -> list:
    """The fit's levels, calibrated on ``rows`` for C3b's budget with the neighbour cost ``adj``."""
    L, _ = budget_loss_matrix(p, rows.pos.agree, rows.pos.state_id, rows.pos.doc_id, grid,
                              adj=adj, position=rows.pos.position)
    return [crc_threshold(L, grid, alpha=float(c["alpha"])).to_dict() for c in fit["crc"]["levels"]]


def check_plain(fit: dict, rows, p) -> None:
    """Refuse rows on which the fit's own budgets do not come out again."""
    for was, now in zip(fit["crc"]["levels"], levels_of(fit, rows, p, np.asarray(fit["crc"]["grid"], np.float64))):
        if was["n_units"] != now["n_units"] or not np.isclose(was["lambda"], now["lambda"], rtol=1e-9) \
                or not np.isclose(was["risk"], now["risk"], rtol=1e-6, atol=1e-9):
            raise SystemExit(f"alpha {was['alpha']}: the plain budget comes out as {now['lambda']} (risk {now['risk']}, "
                             f"{now['n_units']} documents), the fit has {was['lambda']} ({was['risk']}, {was['n_units']})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", required=True)
    ap.add_argument("--traces", required=True, help="the traces of the fit")
    ap.add_argument("--manifest", required=True, help="the manifest of the fit")
    ap.add_argument("--adj", type=float, required=True, help="the choice of c3b_dev.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    refuse_overwrite(a.out)
    if not a.adj > 0:
        raise SystemExit("without a neighbour cost the fit's own budgets apply")

    fit = json.loads(Path(a.fit).read_text())
    if not fit.get("active_block_only"):
        raise SystemExit(f"{a.fit} was not fitted on the active block")
    for what, path in (("traces", a.traces), ("split", a.manifest)):
        if fit[what]["sha256"] != sha256_file(path):
            raise SystemExit(f"{path} is not the {what} file of {a.fit}")
    split = load_split(a.manifest, trace_meta(a.traces).get("dataset"))
    docs = np.array(sorted(d for d, h in split.items() if h == 0), np.int64)
    docs = docs[hash_halves(docs, int(fit["crc"]["conformal_seed"])) == 1]
    rows, p = scored_rows(fit, a.traces, docs.tolist())
    check_plain(fit, rows, p)
    grid = wider(np.asarray(fit["crc"]["grid"], np.float64), a.adj)
    out_levels = levels_of(fit, rows, p, grid, a.adj)
    rec = {"what": "conformal step-risk budgets of C3b with a neighbour cost (deviation 32)", "adj": a.adj,
           "crc": {"grid": grid.tolist(), "levels": out_levels, "conformal_seed": fit["crc"]["conformal_seed"]},
           "note": "The loss is agreement with the reference token by token on teacher-forced states; it does not "
                   "see the damage that neighbours committed together do to each other.",
           "inputs": {k: {"path": v, "sha256": sha256_file(v)} for k, v in
                      (("fit", a.fit), ("traces", a.traces), ("manifest", a.manifest))}, "provenance": provenance()}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    for was, r in zip(fit["crc"]["levels"], out_levels):
        print(f"[adj] alpha {r['alpha']:g}: beta {r['lambda']:.4f} (plain {was['lambda']:.4f}), risk {r['risk']:.4f}"
              + ("" if r["usable"] else "  [NOT USABLE]"))
    print(f"[adj] adj {a.adj:g}, {out_levels[0]['n_units']} documents -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
