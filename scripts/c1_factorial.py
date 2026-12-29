#!/usr/bin/env python3
"""The model x text 2x2 of C1: does instruction tuning or the text move E1? (deviation 21)

    python scripts/c1_factorial.py --traces <dir with <run>/<run>.dataset.json> \
        --out artifacts/c1/c1_factorial_llada_fp16_v1.json

Four LLaDA-8B cells on documents 0-499 of each corpus: {Base, Instruct} x {FineWeb-Edu, GSM8K
with one few-shot prompt}, so within a text both checkpoints read identical tokens.  A fifth
arm, Instruct on GSM8K with its chat prompt, measures the prompt format.  Every number is from
the report half; calibrators come from the fit half (corrected settings of deviation 20).

Within a text the effects are paired: the same documents and the same bootstrap resamples.
The two texts have different documents, so their resamples are independent.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from c3 import DEFAULT_KNOTS, N_POOLS, POOL_SIZES, RETAIN  # noqa: E402
from c3.assemble import SCALAR_COLUMNS, arm_filter, load_traces, position_and_pool_frames  # noqa: E402
from c3.calibrators import fit_on_half  # noqa: E402
from c3.endpoints.e1 import delta_m  # noqa: E402
from c3.endpoints.e2 import decompose  # noqa: E402
from c3.endpoints.e2_boot import two_stage  # noqa: E402
from c3.provenance import collect as provenance, sha256_file  # noqa: E402
from c3.stats import boot_pvalue, doc_boot_counts, percentile_ci  # noqa: E402

HI, LO = max(POOL_SIZES), min(POOL_SIZES)
MASKS = ("uniform", "decoder:topk_conf:k4")
N_DOCS = 500
# cell -> (run, text); documents of one text are shared by its cells
CELLS = {
    "base_fineweb": ("c1-llada-base", "fineweb"),
    "instruct_fineweb": ("c1x-llada-instruct-fineweb", "fineweb"),
    "base_gsm8k": ("c1x-llada-base-gsm8k-fewshot", "gsm8k"),
    "instruct_gsm8k": ("c1x-llada-instruct-gsm8k-fewshot", "gsm8k"),
    "instruct_gsm8k_chat": ("c1-llada-instruct-gsm8k", "gsm8k"),
}
MANIFESTS = {"fineweb": "artifacts/split_manifest.json", "gsm8k": "artifacts/split_manifest_gsm8k.json"}
# effect -> signed cells; every effect is a linear combination of the cells' values
EFFECTS = {
    "tuning_on_fineweb": {"instruct_fineweb": 1, "base_fineweb": -1},
    "tuning_on_gsm8k": {"instruct_gsm8k": 1, "base_gsm8k": -1},
    "text_in_base": {"base_gsm8k": 1, "base_fineweb": -1},
    "text_in_instruct": {"instruct_gsm8k": 1, "instruct_fineweb": -1},
    "tuning_main": {"instruct_fineweb": .5, "instruct_gsm8k": .5, "base_fineweb": -.5, "base_gsm8k": -.5},
    "text_main": {"base_gsm8k": .5, "instruct_gsm8k": .5, "base_fineweb": -.5, "instruct_fineweb": -.5},
    "interaction": {"instruct_gsm8k": 1, "base_gsm8k": -1, "instruct_fineweb": -1, "base_fineweb": 1},
    "chat_format": {"instruct_gsm8k_chat": 1, "instruct_gsm8k": -1},
    "confounded": {"instruct_gsm8k_chat": 1, "base_fineweb": -1},   # what the seven arms could show
}


def cell(df, codes, counts, fit_docs, report_docs, cal_boot: int, seed: int = 0) -> dict:
    """``{quantity: (value, draws)}`` of one cell and one mask arm."""
    pos, pools = position_and_pool_frames(df, pool_sizes=POOL_SIZES, n_pools_per_size=N_POOLS,
                                          seed=seed, retain=RETAIN, min_state_size=HI)
    report = np.isin(pos.doc_id, report_docs)
    ex = dict(method="mc", pool_sizes=POOL_SIZES, min_state_size=HI)
    delta = delta_m(pools, pos, codes, counts, pos_mask=report, **ex)
    out = {"E1": delta.contrast(HI, LO)}
    for m in POOL_SIZES:
        j = delta.index(m)
        out[f"delta_{m}"] = (float(delta.point[j]), delta.draws[:, j])
    pi_own, pi_ctx, _, models = fit_on_half(pos, fit_docs, n_knots=DEFAULT_KNOTS, min_state_size=HI,
                                            return_models=True, own_form="spline")
    dec = decompose(pools, pos, pi_own, pi_ctx, codes, counts[:cal_boot], pos_mask=report, **ex)
    ts = two_stage(dec, pools, pos, *models, codes, counts[:cal_boot], fit_docs, report,
                   fit_min_state_size=HI, **ex)
    for name in ("delta_own", "field", "residual"):
        out[name] = getattr(ts, name).contrast(HI, LO)
    return out


def summary(value: float, draws: np.ndarray) -> dict:
    return {"value": float(value), "ci": list(percentile_ci(draws)), "p_boot": boot_pvalue(draws),
            "n_draws": int(draws.size)}


def effects(cells: dict) -> dict:
    """Every effect whose cells are present, for every quantity."""
    out = {}
    for name, combo in EFFECTS.items():
        if set(combo) <= set(cells):
            out[name] = {q: summary(sum(s * cells[c][q][0] for c, s in combo.items()),
                                    sum(s * cells[c][q][1] for c, s in combo.items()))
                         for q in next(iter(cells.values()))}
    return out


def analyse(frames: dict, texts: dict, halves: dict, n_boot: int, cal_boot: int, seed: int = 0) -> dict:
    """``frames[cell]`` is a trace table; ``texts[cell]`` its text; ``halves[text][doc]`` 0 fit, 1 report."""
    res, common = {}, {}
    for text in sorted(set(texts.values())):          # documents every cell of the text has
        ids = [set(np.unique(f["doc_id"]).tolist()) for c, f in frames.items() if texts[c] == text]
        codes = np.array(sorted(set.intersection(*ids)), dtype=np.int64)
        half = np.array([halves[text][int(d)] for d in codes])
        counts = doc_boot_counts(codes.size, n_boot, seed=seed, label=f"c1-factorial-{text}")
        common[text] = (codes, counts, codes[half == 0], codes[half == 1])
        res[text] = {"n_fit": int((half == 0).sum()), "n_report": int((half == 1).sum()),
                     "dropped": sorted(int(d) for d in set.union(*ids) - set(codes.tolist()))}
    out = {"documents": res, "by_mask_kind": {}}
    for mask in MASKS:
        cells = {}
        for name, df in frames.items():
            codes, counts, fit, rep = common[texts[name]]
            d = df[(df["arm"] == mask) & df["doc_id"].isin(codes)].reset_index(drop=True)
            cells[name] = cell(d, codes, counts, fit, rep, cal_boot, seed)
            print(f"[factorial] {mask} {name}: E1 = {cells[name]['E1'][0]:+.4f}", flush=True)
        out["by_mask_kind"][mask] = {"cells": {c: {q: summary(*v) for q, v in r.items()}
                                               for c, r in cells.items()},
                                     "effects": effects(cells)}
    return out


def load(path: Path):
    parts = []
    for mask in MASKS:
        df = load_traces(path, columns=SCALAR_COLUMNS,
                         filters=[[*arm_filter(mask), ("doc_id", "<", N_DOCS)]])
        df["arm"] = mask
        parts.append(df)
    import pandas as pd
    return pd.concat(parts, ignore_index=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--cal-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: artefacts are append-only, choose a new name")
    paths = {c: Path(a.traces) / run / f"{run}.dataset.json" for c, (run, _) in CELLS.items()}
    halves = {t: {int(k): int(v) for k, v in json.loads((ROOT / m).read_text()).items()}
              for t, m in MANIFESTS.items()}
    res = analyse({c: load(p) for c, p in paths.items()}, {c: t for c, (_, t) in CELLS.items()},
                  halves, a.n_boot, a.cal_boot, a.seed)
    res.update(config={"n_docs": N_DOCS, "n_boot": a.n_boot, "cal_boot": a.cal_boot, "seed": a.seed,
                       "contrast": f"({HI}) - ({LO})", "own_form": "spline", "calibrator_population": "eval",
                       "sign": "conf - agree (positive = overconfident)", "effects": EFFECTS,
                       "cells": {c: {"run": r, "text": t} for c, (r, t) in CELLS.items()}},
               inputs={c: {"dataset": p.name, "sha256": sha256_file(p)} for c, p in paths.items()},
               provenance=provenance())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"[factorial] wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
