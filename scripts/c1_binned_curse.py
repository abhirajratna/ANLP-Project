#!/usr/bin/env python3
"""Spline-free check of the whole winner's curse in the 2x2 (deviation 25), k = 4 decoder states.

    python scripts/c1_binned_curse.py --traces <dir with <run>/<run>.dataset.json> --out <new .json>

pi_hat(l) is a table of accuracy by confidence bin, fitted on the fit half, in place of the spline:
the edges are quantiles of all positions' and of the m = 32 winners' scores together, so the upper tail,
where winners sit, has many bins.  Curse = E_m[pi_bin(l) - a], m = 32 minus m = 1, on the report half.
Also, with no calibrator at all, accuracy at equal confidence: winners of 32 against all masked
positions, by confidence band.  Intervals hold the table fixed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import c1_factorial as F  # noqa: E402
from c3 import N_POOLS, POOL_SIZES, RETAIN  # noqa: E402
from c3.assemble import SCALAR_COLUMNS, arm_filter, load_traces, position_and_pool_frames  # noqa: E402
from c3.endpoints.e1 import winner_gap, winner_rows  # noqa: E402
from c3.provenance import collect as provenance, sha256_file  # noqa: E402
from c3.stats import doc_boot_counts, percentile_ci  # noqa: E402

DEC = F.MASKS[1]
BANDS = (0, .3, .5, .7, .8, .9, .95, .99, .999, 1.0000001)


def doc_weights(doc, w):
    """Every document the same total weight, as in the endpoints."""
    _, d = np.unique(doc, return_inverse=True)
    return w / np.bincount(d, w)[d]


def binned_accuracy(ell, a, w, edges):
    b = np.searchsorted(edges, ell, side="right")
    tot = np.bincount(b, w, edges.size + 1)
    hit = np.bincount(b, w * a, edges.size + 1)
    if (tot == 0).any():
        raise ValueError("an empty bin; use fewer")
    return hit / tot


def cell(df, half: dict, n_bins: int, n_boot: int, seed: int = 0) -> dict:
    pos, pools = position_and_pool_frames(df, pool_sizes=POOL_SIZES, n_pools_per_size=N_POOLS, seed=seed,
                                          retain=RETAIN, min_state_size=F.HI)
    report = np.array([half[int(d)] for d in pos.doc_id]) == 1
    a = pos.agree.astype(float)
    fr, fm, fw = winner_rows(pools, pos, ~report)
    one, top = fm == F.LO, fm == F.HI
    q = np.linspace(0, 1, n_bins + 1)[1:-1]
    edges = np.unique(np.concatenate([np.quantile(pos.ell[fr[k]], q) for k in (one, top)]))
    pi = binned_accuracy(pos.ell[fr[one]], a[fr[one]], doc_weights(pos.doc_id[fr[one]], fw[one]), edges)
    pi_pos = pi[np.searchsorted(edges, pos.ell, side="right")]
    codes = np.unique(pos.doc_id)
    counts = doc_boot_counts(codes.size, n_boot, seed=seed, label="c1-binned-curse")
    v, draws = winner_gap(pools, pos, pi_pos, a, codes, counts, pos_mask=report).contrast(F.HI, F.LO)
    rr, rm, rw = winner_rows(pools, pos, report)
    bands = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        row = {"conf": [lo, min(hi, 1.0)]}
        for m, name in ((F.LO, "all"), (F.HI, "winners32")):
            k = rm == m
            r, w = rr[k], doc_weights(pos.doc_id[rr[k]], rw[k])
            s = (pos.conf[r] >= lo) & (pos.conf[r] < hi)
            row[name] = {"share": float(w[s].sum() / w.sum()), "n_docs": int(np.unique(pos.doc_id[r[s]]).size),
                         "conf": float(np.average(pos.conf[r[s]], weights=w[s])) if s.any() else None,
                         "acc": float(np.average(a[r[s]], weights=w[s])) if s.any() else None}
        bands.append(row)
    return {"n_bins": int(pi.size), "curse": {"value": float(v), "ci": list(percentile_ci(draws))}, "bands": bands}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--cells", nargs="+", default=list(F.CELLS), choices=list(F.CELLS))
    ap.add_argument("--n-bins", type=int, default=60)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: artefacts are append-only, choose a new name")
    res, inputs = {}, {}
    for c in a.cells:
        run, text = F.CELLS[c]
        p = Path(a.traces) / run / f"{run}.dataset.json"
        half = {int(k): int(v) for k, v in json.loads((ROOT / F.MANIFESTS[text]).read_text()).items()}
        df = load_traces(p, columns=SCALAR_COLUMNS, filters=[[*arm_filter(DEC), ("doc_id", "<", F.N_DOCS)]])
        res[c] = cell(df, half, a.n_bins, a.n_boot)
        inputs[c] = {"dataset": p.name, "sha256": sha256_file(p)}
        print(f"[binned] {c}: curse {res[c]['curse']}", flush=True)
    Path(a.out).write_text(json.dumps({"mask": DEC, "cells": res, "inputs": inputs, "config": vars(a),
                                       "provenance": provenance()}, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
