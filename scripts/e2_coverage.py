#!/usr/bin/env python3
"""Bias and interval coverage of the E2 and winner's-curse contrasts on simulated traces with known truth.

    python scripts/e2_coverage.py --n-jobs 16 --out artifacts/t0/e2_coverage_v1.json

Each run simulates ``--n-docs`` documents (``c3.sim.positions``), fits the calibrators on half of
them and estimates field(32) - field(1), and the same contrast of the whole winner's curse
(field term + residual selection, deviation 23), on the other half, in two ways:

  frozen      isotonic pi(l), calibrators held fixed in the bootstrap (prereg-v1)
  corrected   spline-logistic pi(l), calibrators refitted in every resample (deviation 20)

and, to separate the two changes, ``isotonic`` with the two-stage interval.  With
``--forms spline spline_tail`` it compares the corrected estimator with the one that has more knots
in the upper tail (deviation 24) and also reports residual selection alone.  The truth is 0 in the
``calibrated`` and ``uniform`` worlds.  In ``context`` it is the mean over the runs of the contrast
computed from the exact pi(l) and pi(l, s).  Residual selection is zero in all three worlds
(Proposition 2), so both contrasts have the same truth.  Every simulated state has 128 masked positions, so
this says nothing about the third change of deviation 20, the states the calibrators are fitted on.
Writes the JSON and, beside it, one LaTeX macro per number the paper quotes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one process per run already
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from c3 import POOL_SIZES  # noqa: E402
from c3.calibrators import fit_on_half  # noqa: E402
from c3.endpoints.e2 import decompose  # noqa: E402
from c3.endpoints.e2_boot import two_stage  # noqa: E402
from c3.frame import PositionFrame  # noqa: E402
from c3.provenance import collect as provenance  # noqa: E402
from c3.sim.positions import simulate_positions  # noqa: E402
from c3.sim.truth import TRUTH_SCENARIOS, true_calibrators  # noqa: E402
from c3.stats import doc_boot_counts, percentile_ci  # noqa: E402

KW = dict(method="exact", pool_sizes=POOL_SIZES, min_state_size=max(POOL_SIZES))
HI, LO = max(POOL_SIZES), min(POOL_SIZES)
FORMS = ("isotonic", "spline")
CELLS = FORMS + tuple(f"{f}_curse" for f in FORMS)


def one_run(job: tuple[str, int], n_docs: int, n_boot: int, forms: tuple = FORMS) -> dict:
    scenario, seed = job
    df = simulate_positions(scenario, n_docs=n_docs, seed=1000 + seed)
    pos = PositionFrame.from_frame(df)
    codes = np.unique(pos.doc_id)
    half = np.arange(codes.size) % 2
    fit_docs, report = codes[half == 0], np.isin(pos.doc_id, codes[half == 1])
    counts = doc_boot_counts(codes.size, n_boot, seed=seed)
    row = {"scenario": scenario, "seed": seed}
    for form in forms:
        own, ctx, _, models = fit_on_half(pos, fit_docs, return_models=True, own_form=form)
        dec = decompose(None, pos, own, ctx, codes, counts, pos_mask=report, **KW)
        value, fixed = dec.field.contrast(HI, LO)
        ts = two_stage(dec, None, pos, *models, codes, counts, fit_docs, report, **KW)
        (_, f), (_, r) = ts.field.contrast(HI, LO), ts.residual.contrast(HI, LO)
        rest, rest_fixed = dec.residual.contrast(HI, LO)
        row[form] = {"value": float(value), "fixed": list(percentile_ci(fixed)),
                     "two_stage": list(percentile_ci(f))}
        row[f"{form}_curse"] = {"value": float(value + rest), "fixed": list(percentile_ci(fixed + rest_fixed)),
                                "two_stage": list(percentile_ci(f + r))}
        row[f"{form}_third"] = {"value": float(rest), "fixed": list(percentile_ci(rest_fixed)),
                                "two_stage": list(percentile_ci(r))}
    exact = decompose(None, pos, *true_calibrators(df, scenario), codes, counts[:2], **KW)
    row["exact"] = float(exact.field.contrast(HI, LO)[0])
    return row


def summarise(rows: list[dict], scenario: str) -> dict:
    rows = [r for r in rows if r["scenario"] == scenario]
    truth = float(np.mean([r["exact"] for r in rows])) if scenario == "context" else 0.0
    out = {"truth": truth, "runs": len(rows)}
    e2_truth = truth
    for form in [c for c in rows[0] if c not in ("scenario", "seed", "exact")]:
        truth = 0.0 if form.endswith("_third") else e2_truth      # no residual selection in any world
        v = np.array([r[form]["value"] for r in rows])
        cell = {"truth": truth, "mean": float(v.mean()), "bias": float(v.mean() - truth),
                "bias_se": float(v.std(ddof=1) / np.sqrt(v.size)), "sd": float(v.std(ddof=1)),
                "max_abs_error": float(np.abs(v - truth).max())}
        for kind in ("fixed", "two_stage"):
            ci = np.array([r[form][kind] for r in rows])
            cell[f"coverage_{kind}"] = float(np.mean((ci[:, 0] <= truth) & (truth <= ci[:, 1])))
        out[form] = cell
    return out


def macros(res: dict) -> str:
    lines = ["% Generated by scripts/e2_coverage.py -- do not edit by hand.",
             f"% commit: {res['provenance']['git_commit']}",
             "% Frozen: isotonic pi(l), fixed calibrators.  Corrected: spline pi(l), two-stage intervals."]
    add = lambda n, v: lines.append(f"\\newcommand{{\\ETwoSim{n}}}{{{v}}}")  # noqa: E731
    add("Runs", res["config"]["n_runs"])
    add("Docs", res["config"]["n_docs"])
    if "spline_tail" in res["config"]["forms"]:      # beside the macros of the main run, so new names only
        lines = lines[:2] + ["% Residual selection alone, and the whole curse with tail knots (deviation 24)."]
        for sc, r in res["scenarios"].items():
            add(f"BiasThird{sc.title()}", f"{r['spline_third']['bias']:.4f}")
            add(f"BiasCurseTail{sc.title()}", f"{r['spline_tail_curse']['bias']:.4f}")
            add(f"CoverageCurseTail{sc.title()}", f"{100 * r['spline_tail_curse']['coverage_two_stage']:.0f}")
        return "\n".join(lines) + "\n"
    for sc, r in res["scenarios"].items():
        add(f"Truth{sc.title()}", f"{r['truth']:.3f}")
        for name, form, kind in (("Frozen", "isotonic", "fixed"), ("Corrected", "spline", "two_stage")):
            add(f"Bias{name}{sc.title()}", f"{r[form]['bias']:.4f}")
            add(f"Coverage{name}{sc.title()}", f"{100 * r[form][f'coverage_{kind}']:.0f}")
        add(f"BiasCurse{sc.title()}", f"{r['spline_curse']['bias']:.4f}")
        add(f"CoverageCurse{sc.title()}", f"{100 * r['spline_curse']['coverage_two_stage']:.0f}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", default=list(TRUTH_SCENARIOS), choices=TRUTH_SCENARIOS)
    ap.add_argument("--forms", nargs="+", default=list(FORMS), choices=["isotonic", "spline", "spline_tail"])
    ap.add_argument("--n-docs", type=int, default=600)
    ap.add_argument("--n-runs", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    need = {"spline", "spline_tail"} if "spline_tail" in a.forms else set(FORMS)
    if not need <= set(a.forms):
        ap.error(f"these forms need all of {sorted(need)}")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; artifacts are append-only")
    jobs = [(sc, s) for s in range(a.n_runs) for sc in a.scenarios]
    run = partial(one_run, n_docs=a.n_docs, n_boot=a.n_boot, forms=tuple(a.forms))
    if a.n_jobs > 1:
        with Pool(a.n_jobs) as pool:
            rows = pool.map(run, jobs, chunksize=2)
    else:
        rows = [run(j) for j in jobs]
    res = {"quantity": f"E2: field({HI}) - field({LO})",
           "config": {"n_docs": a.n_docs, "n_runs": a.n_runs, "n_boot": a.n_boot, "level": 0.95,
                      "forms": a.forms},
           "scenarios": {sc: summarise(rows, sc) for sc in a.scenarios},
           "runs": rows, "provenance": provenance()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    out.with_suffix(".tex").write_text(macros(res), encoding="utf-8")
    for sc, r in res["scenarios"].items():
        for form, c in r.items():
            if not isinstance(c, dict):
                continue
            print(f"[e2-cov] {sc:10s} {form:14s} truth {c['truth']:+.4f} bias {c['bias']:+.4f} +- {c['bias_se']:.4f} "
                  f"sd {c['sd']:.4f} cover fixed {c['coverage_fixed']:.2f} two-stage {c['coverage_two_stage']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
