#!/usr/bin/env python3
"""How far the one-step two-stage draws are from full refits, on real fp16 traces (review of PR #86).

    python scripts/two_stage_error.py --traces <dir with <run>/<run>.dataset.json> --out <new .json>

tests/test_e2_boot.py bounds that error on simulated traces, and the field term only on the scale of its
two components.  Here ``two_stage`` and ``exact_refit_draws`` get the same document resamples of the
2x2's cells (500 documents; the seven arms have more, so a smaller error), corrected settings.  Per term:
  rms_over_width  rms(one-step - exact) over the width of the 95% interval of --cal-boot one-step draws
  sd_ratio        sd of the one-step draws over sd of the exact ones: how much too wide or narrow
  sd_exact, sd_fixed_calibrators: what refitting adds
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
from c3 import DEFAULT_KNOTS, N_POOLS, POOL_SIZES, RETAIN  # noqa: E402
from c3.assemble import SCALAR_COLUMNS, arm_filter, load_traces, position_and_pool_frames  # noqa: E402
from c3.calibrators import fit_on_half  # noqa: E402
from c3.endpoints.e2 import decompose  # noqa: E402
from c3.endpoints.e2_boot import exact_refit_draws, two_stage  # noqa: E402
from c3.provenance import collect as provenance, sha256_file  # noqa: E402
from c3.stats import doc_boot_counts, percentile_ci  # noqa: E402

TERMS = ("delta_own", "field", "residual")


def cell(df, half: dict, n_exact: int, cal_boot: int, seed: int = 0) -> dict:
    pos, pools = position_and_pool_frames(df, pool_sizes=POOL_SIZES, n_pools_per_size=N_POOLS, seed=seed,
                                          retain=RETAIN, min_state_size=F.HI)
    codes = np.unique(pos.doc_id)
    h = np.array([half[int(d)] for d in codes])
    fit_docs, report = codes[h == 0], np.isin(pos.doc_id, codes[h == 1])
    counts = doc_boot_counts(codes.size, cal_boot, seed=seed, label="two-stage-error")
    ex = dict(method="mc", pool_sizes=POOL_SIZES, min_state_size=F.HI)
    own, ctx, _, models = fit_on_half(pos, fit_docs, n_knots=DEFAULT_KNOTS, min_state_size=F.HI,
                                      return_models=True, own_form="spline")
    dec = decompose(pools, pos, own, ctx, codes, counts, pos_mask=report, **ex)
    ts = two_stage(dec, pools, pos, *models, codes, counts, fit_docs, report, fit_min_state_size=F.HI, **ex)
    ref = exact_refit_draws(pools, pos, codes, counts[:n_exact], fit_docs, report, fit_min_state_size=F.HI,
                            n_knots=DEFAULT_KNOTS, own_form="spline", **ex)
    j, i = dec.delta.index(F.HI), dec.delta.index(F.LO)
    out = {"n_docs": int(codes.size), "n_exact": n_exact, "terms": {}}
    contrast = lambda d: d[:, j] - d[:, i]  # noqa: E731
    exact = {t: contrast(np.asarray(ref[t])) for t in TERMS}
    fast = {t: contrast(getattr(ts, t).draws) for t in TERMS}
    fixed = {t: contrast(getattr(dec, t).draws) for t in TERMS}
    for d in (exact, fast, fixed):
        d["curse"] = d["field"] + d["residual"]
    for t in (*TERMS, "curse"):
        lo, hi = percentile_ci(fast[t])
        a, b = fast[t][:n_exact], exact[t]
        out["terms"][t] = {"rms": float(np.sqrt(np.mean((a - b) ** 2))), "width": float(hi - lo),
                           "rms_over_width": float(np.sqrt(np.mean((a - b) ** 2)) / (hi - lo)),
                           "bias": float(np.mean(a - b)), "sd_exact": float(b.std()),
                           "sd_ratio": float(a.std() / b.std()),
                           "sd_fixed_calibrators": float(fixed[t][:n_exact].std())}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--cells", nargs="+", default=["instruct_gsm8k_chat", "instruct_gsm8k", "base_fineweb", "instruct_fineweb"],
                    choices=list(F.CELLS))
    ap.add_argument("--n-exact", type=int, default=40)
    ap.add_argument("--cal-boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: artefacts are append-only, choose a new name")
    res, inputs = {}, {}
    for c in a.cells:
        run, text = F.CELLS[c]
        p = Path(a.traces) / run / f"{run}.dataset.json"
        half = {int(k): int(v) for k, v in json.loads((ROOT / F.MANIFESTS[text]).read_text()).items()}
        inputs[c] = {"dataset": p.name, "sha256": sha256_file(p)}
        for mask in F.MASKS:
            df = load_traces(p, columns=SCALAR_COLUMNS, filters=[[*arm_filter(mask), ("doc_id", "<", F.N_DOCS)]])
            res.setdefault(c, {})[mask] = r = cell(df, half, a.n_exact, a.cal_boot)
            print(f"[two-stage-error] {c} {mask}:", {t: (round(v["rms_over_width"], 4), round(v["sd_ratio"], 3))
                                                     for t, v in r["terms"].items()}, flush=True)
    Path(a.out).write_text(json.dumps({"cells": res, "inputs": inputs, "config": vars(a),
                                       "provenance": provenance()}, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
