#!/usr/bin/env python3
"""The model x text 2x2 of C1: does instruction tuning or the text move E1? (deviation 21)

    python scripts/c1_factorial.py --traces <dir with <run>/<run>.dataset.json> \
        --out artifacts/c1/c1_factorial_llada_fp16_v1.json

Four LLaDA-8B cells on documents 0-499 of each corpus: {Base, Instruct} x {FineWeb-Edu, GSM8K
with one few-shot prompt}, so within a text both checkpoints read identical tokens.  A fifth
arm is Instruct on GSM8K with its zero-shot chat prompt.  Every number is from the report half;
calibrators come from the fit half (corrected settings of deviation 20).

Within a text the effects are paired: the same documents and the same bootstrap resamples (the
chat arm shares only the documents).  The two texts have different documents, so their resamples
are independent.  "Text" means corpus, prompt and span length together: FineWeb spans are 256
tokens, GSM8K answers about 90, so |M| >= 32 keeps higher mask rates on GSM8K.  ``E1_matched``
removes that part: E1 within fixed mask-rate bands, averaged with equal weights in every cell.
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
from c3.assemble import (SCALAR_COLUMNS, arm_filter, load_traces, position_and_pool_frames,  # noqa: E402
                         trace_meta)
from c3.calibrators import fit_on_half  # noqa: E402
from c3.endpoints.e1 import delta_m  # noqa: E402
from c3.endpoints.e2 import decompose  # noqa: E402
from c3.endpoints.e2_boot import two_stage  # noqa: E402
from c3.metrics import ece_equal_mass  # noqa: E402
from c3.provenance import collect as provenance, sha256_file  # noqa: E402
from c3.stats import doc_boot_counts, percentile_ci  # noqa: E402

HI, LO = max(POOL_SIZES), min(POOL_SIZES)
MASKS = ("uniform", "decoder:topk_conf:k4")
N_DOCS = 500
# Mask-rate bands of E1_matched, each holding two rates of the uniform grid; a 90-token answer
# has 32 masked positions from a rate of about 0.36 up.
BANDS = ((.35, .55), (.55, .75), (.75, 1.0))
# With the edge at 0.9 (deviation 27): the band above it holds most of the instruct arms' decoder-state E1
# (deviation 22).  --fine-bands gives E1 in each band as a quantity of its own, so every effect is
# also taken inside one band; no calibrators, so no parts.
FINE_BANDS = ((.35, .55), (.55, .75), (.75, .9), (.9, 1.0))
MIN_DOCS = 20                 # contributing documents a band needs in every cell, as in c1_mask_rate.py
# cell -> (run, text); documents of one text are shared by its cells
CELLS = {
    "base_fineweb": ("c1-llada-base", "fineweb"),
    "instruct_fineweb": ("c1x-llada-instruct-fineweb", "fineweb"),
    "base_gsm8k": ("c1x-llada-base-gsm8k-fewshot", "gsm8k"),
    "instruct_gsm8k": ("c1x-llada-instruct-gsm8k-fewshot", "gsm8k"),
    "instruct_gsm8k_chat": ("c1-llada-instruct-gsm8k", "gsm8k"),
}
SAME_INPUT = (("base_fineweb", "instruct_fineweb"), ("base_gsm8k", "instruct_gsm8k"))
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
    "chat_vs_fewshot_prompt": {"instruct_gsm8k_chat": 1, "instruct_gsm8k": -1},
    "confounded": {"instruct_gsm8k_chat": 1, "base_fineweb": -1},   # what the seven arms could show
}


def cell(df, codes, counts, fit_docs, report_docs, cal_boot: int, seed: int = 0,
         own_form: str = "spline", fine: bool = False) -> tuple[dict, dict]:
    """``{quantity: (value, draws)}`` of one cell and one mask arm, and what contributed to it.

    With tail knots (deviation 25) the two calibrators do not share a form, so only their sum, the
    whole curse, is returned: never the field term or the residual alone.
    """
    pos, pools = position_and_pool_frames(df, pool_sizes=POOL_SIZES, n_pools_per_size=N_POOLS,
                                          seed=seed, retain=RETAIN, min_state_size=HI)
    report = np.isin(pos.doc_id, report_docs)
    ex = dict(method="mc", pool_sizes=POOL_SIZES, min_state_size=HI)
    delta = delta_m(pools, pos, codes, counts, pos_mask=report, **ex)
    out = {"E1": delta.contrast(HI, LO)}
    for m in POOL_SIZES:
        j = delta.index(m)
        out[f"delta_{m}"] = (float(delta.point[j]), delta.draws[:, j])
    used = report & (pos.n_masked >= HI)
    info = {"n_docs": int(np.unique(pos.doc_id[used]).size),
            "n_states": int(np.unique(pos.state_id[used]).size),
            # over every masked report position, as in C1; unsigned, so no effect is taken of it
            "ece": ece_equal_mass(pos.conf[report], pos.agree[report], 15).ece, "bands": []}
    bands = []
    for lo, hi in FINE_BANDS if fine else BANDS:
        in_band = (pos.mask_rate > lo) & (pos.mask_rate <= hi)
        states, first = np.unique(pos.state_id[used & in_band], return_index=True)
        n_docs = int(np.unique(pos.doc_id[used & in_band]).size)
        if n_docs < MIN_DOCS:
            raise SystemExit(f"mask rates ({lo}, {hi}]: only {n_docs} documents; the interval would rest on a few")
        d = delta_m(pools, pos, codes, counts, pos_mask=report & in_band, **ex)
        bands.append(d.contrast(HI, LO))
        if fine:
            out[f"E1_rate_{lo}_{hi}"] = bands[-1]
        info["bands"].append({"rates": [lo, hi], "n_docs": n_docs,
                              "mean_rate": float(pos.mask_rate[used & in_band][first].mean()) if states.size else None,
                              "n_states": int(np.unique(pos.state_id[used & in_band]).size),
                              "E1": bands[-1][0]})
    out["E1_matched"] = (float(np.mean([v for v, _ in bands])), np.mean([x for _, x in bands], axis=0))
    if fine:
        return out, info
    pi_own, pi_ctx, _, models = fit_on_half(pos, fit_docs, n_knots=DEFAULT_KNOTS, min_state_size=HI,
                                            return_models=True, own_form=own_form)
    dec = decompose(pools, pos, pi_own, pi_ctx, codes, counts[:cal_boot], pos_mask=report, **ex)
    ts = two_stage(dec, pools, pos, *models, codes, counts[:cal_boot], fit_docs, report,
                   fit_min_state_size=HI, **ex)
    parts = {name: getattr(ts, name).contrast(HI, LO) for name in ("delta_own", "field", "residual")}
    out["curse"] = tuple(x + y for x, y in zip(parts["field"], parts["residual"]))
    out.update({"delta_own": parts["delta_own"]} if own_form == "spline_tail" else parts)
    return out, info


def summary(value: float, draws: np.ndarray) -> dict:
    if not np.isfinite(draws).all():              # percentile_ci would drop them: an interval given that a band was sampled
        raise SystemExit("some resamples have no value: too few documents in a band")
    return {"value": float(value), "ci": list(percentile_ci(draws)), "n_draws": int(np.isfinite(draws).sum())}


def effects(cells: dict) -> dict:
    """Every effect whose cells are present, for every quantity."""
    out = {}
    for name, combo in EFFECTS.items():
        if set(combo) <= set(cells):
            out[name] = {q: summary(sum(s * cells[c][q][0] for c, s in combo.items()),
                                    sum(s * cells[c][q][1] for c, s in combo.items()))
                         for q in next(iter(cells.values()))}
    return out


def analyse(frames: dict, texts: dict, halves: dict, n_boot: int, cal_boot: int, seed: int = 0,
            own_form: str = "spline", fine: bool = False) -> dict:
    """``frames[cell]`` is a trace table; ``texts[cell]`` its text; ``halves[text][doc]`` 0 fit, 1 report."""
    for a, b in SAME_INPUT:
        if a in frames and b in frames:
            check_same_masks(frames[a], frames[b], f"{a} / {b}")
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
        cells, infos = {}, {}
        for name, df in frames.items():
            codes, counts, fit, rep = common[texts[name]]
            d = df[(df["arm"] == mask) & df["doc_id"].isin(codes)].reset_index(drop=True)
            cells[name], infos[name] = cell(d, codes, counts, fit, rep, cal_boot, seed, own_form, fine)
            print(f"[factorial] {mask} {name}: E1 = {cells[name]['E1'][0]:+.4f}", flush=True)
        out["by_mask_kind"][mask] = {"cells": {c: {q: summary(*v) for q, v in r.items()}
                                               for c, r in cells.items()},
                                     "contributing": infos, "effects": effects(cells)}
    return out


def check_same_masks(a, b, where: str) -> None:
    """The uniform states of two checkpoints on one text must mask the same positions."""
    keys = []
    for df in (a, b):
        u = df[df["arm"] == "uniform"]
        keys.append(u[["doc_id", "state_id", "position"]])
    shared = set(keys[0]["doc_id"]) & set(keys[1]["doc_id"])
    if not shared:
        raise SystemExit(f"{where}: no document in common")
    x, y = (k[k["doc_id"].isin(shared)].sort_values(["doc_id", "state_id", "position"]).to_numpy() for k in keys)
    if not np.array_equal(x, y):
        raise SystemExit(f"{where}: the uniform states differ, so the cells are not paired")


def check_meta(name: str, meta: dict) -> None:
    """A run must be the checkpoint, text and prompt its cell says."""
    want = {"variant": name.split("_")[0], "dataset": CELLS[name][1], "precision": "fp16",
            "task_format": "fewshot" if name in SAME_INPUT[1] else None}
    got = {k: meta.get(k) for k in want}
    if got["task_format"] == "chat" or (got["dataset"] == "fineweb"):
        got["task_format"] = None              # runs before the option existed do not record it
    if got != want or not str(meta.get("model", "")).startswith("llada-8b"):
        raise SystemExit(f"{name}: the trace says {meta.get('model')} {got}, not {want}")


def load(path: Path, name: str):
    check_meta(name, trace_meta(path))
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
    ap.add_argument("--fine-bands", action="store_true", help="mask-rate bands with an edge at 0.9, E1 only (deviation 27)")
    ap.add_argument("--own-form", choices=("spline", "spline_tail"), default="spline",
                    help="spline_tail: knots added in the upper tail of pi(l), for Own and the whole "
                         "winner's curse only (deviation 25)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: artefacts are append-only, choose a new name")
    paths = {c: Path(a.traces) / run / f"{run}.dataset.json" for c, (run, _) in CELLS.items()}
    halves = {t: {int(k): int(v) for k, v in json.loads((ROOT / m).read_text()).items()}
              for t, m in MANIFESTS.items()}
    res = analyse({c: load(p, c) for c, p in paths.items()}, {c: t for c, (_, t) in CELLS.items()},
                  halves, a.n_boot, a.cal_boot, a.seed, a.own_form, a.fine_bands)
    res.update(config={"n_docs": N_DOCS, "n_boot": a.n_boot, "cal_boot": a.cal_boot, "seed": a.seed,
                       "contrast": f"({HI}) - ({LO})", "own_form": a.own_form, "calibrator_population": "eval",
                       "mask_rate_bands": FINE_BANDS if a.fine_bands else BANDS, "sign": "conf - agree (positive = overconfident)", "effects": EFFECTS,
                       "cells": {c: {"run": r, "text": t} for c, (r, t) in CELLS.items()}},
               inputs={c: {"dataset": p.name, "sha256": sha256_file(p)} for c, p in paths.items()},
               provenance=provenance())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"[factorial] wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
