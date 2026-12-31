#!/usr/bin/env python3
"""C1 inside the decoder's block: E1 with pools drawn from the active block only (deviation 29).

    python scripts/c1_block.py --traces <run>.dataset.json --manifest artifacts/split_manifest_gsm8k.json \\
        --half fit --out artifacts/c1/block/c1_block_llada_instruct_gsm8k_fit_v1.json

The C1 pools are drawn from every masked position of a state.  A block decoder ranks only the masked
positions of the first unfinished block (``eligible``), at most 32.  On block-decoded, teacher-forced
traces (``collect_traces.py --block-length``) this takes the same states twice:

* ``block``: pools from the eligible positions, the field a block decoder's winner really beats;
* ``span``: pools from all masked positions of the same states, C1's definition;

and gives E1 = Delta(HI) - Delta(1), Delta(m) = E_m[conf - agree] (positive = overconfident), for each,
their difference (paired: same documents, states and resamples), and E1 in the first block and in the
later ones.  HI = 16 on states with at least 16 eligible positions (primary); HI = 32 on states with a
full block, which are block starts only (secondary).  Pool expectations are exact, not sampled.

``--half fit`` reads the fit half alone.  ``--half report`` also gives the whole winner's curse in the
block (E1 minus own miscalibration), pi_hat(l) fitted on the fit half's eligible rows, with the interval
carrying the refit.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from c3 import DEFAULT_KNOTS, POOL_SIZES  # noqa: E402
from c3.assemble import SCALAR_COLUMNS, arm_filter, load_traces, trace_meta  # noqa: E402
from c3.calibrators import fit_on_half  # noqa: E402
from c3.data.tasks import load_split  # noqa: E402
from c3.endpoints.e1 import delta_m  # noqa: E402
from c3.endpoints.e2 import decompose  # noqa: E402
from c3.endpoints.e2_boot import two_stage  # noqa: E402
from c3.frame import PositionFrame  # noqa: E402
from c3.provenance import collect as provenance, sha256_file  # noqa: E402
from c3.stats import doc_boot_counts, percentile_ci  # noqa: E402
from c3.traces.collect import BLOCK_COLUMNS  # noqa: E402

PRIMARY = 16
HIS = (PRIMARY, 32)
MIN_DOCS = 20                 # contributing documents a contrast needs, as in c1_mask_rate.py


def summary(value: float, draws: np.ndarray) -> dict:
    if not np.isfinite(draws).all():
        raise SystemExit("some resamples have no value: too few documents")
    return {"value": float(value), "ci": list(percentile_ci(draws)), "n_draws": int(draws.size)}


def analyse(df, hi: int, fit_docs, target_docs, n_boot: int, cal_boot: int = 0, seed: int = 0) -> dict:
    """One arm of a block-decoded trace.  ``cal_boot`` > 0 adds the curse, calibrated on ``fit_docs``."""
    df = df[df["n_eligible"] >= hi]
    el = df[df["eligible"]].copy()
    el["n_masked"] = el["n_eligible"]          # the field a pool is drawn from
    pos = {"block": PositionFrame.from_frame(el.reset_index(drop=True)),
           "span": PositionFrame.from_frame(df.reset_index(drop=True))}
    later = {"block": el["active_block"].to_numpy() > 0, "span": df["active_block"].to_numpy() > 0}
    codes = np.unique(df["doc_id"].to_numpy(np.int64))
    counts = doc_boot_counts(codes.size, n_boot, seed=seed, label="c1-block")
    ex = dict(method="exact", pool_sizes=tuple(m for m in POOL_SIZES if m <= hi), min_state_size=hi)
    target = {k: np.isin(p.doc_id, target_docs) for k, p in pos.items()}
    out, draws = {}, {}
    for where in ("all", "first_block", "later_blocks"):
        got = {}
        for field, p in pos.items():
            keep = target[field]
            if where != "all":
                keep = keep & (later[field] == (where == "later_blocks"))
            docs, states = np.unique(p.doc_id[keep]).size, np.unique(p.state_id[keep]).size
            if docs < MIN_DOCS:
                raise SystemExit(f"hi = {hi}, {where}: only {docs} documents")
            use = np.isin(codes, np.unique(p.doc_id[keep]))      # resample contributing documents only
            c = doc_boot_counts(int(use.sum()), n_boot, seed=seed, label="c1-block")
            d = delta_m(None, p, codes[use], c, pos_mask=keep, **ex)
            v = d.contrast(hi, 1)
            got[field] = {"E1": summary(*v), "n_docs": int(docs), "n_states": int(states),
                          "delta": {str(int(m)): summary(d.point[j], d.draws[:, j])
                                    for j, m in enumerate(d.levels)}}
            draws[field] = v
        got["block_minus_span"] = summary(draws["block"][0] - draws["span"][0],
                                          draws["block"][1] - draws["span"][1])
        out[where] = got
    if cal_boot:
        p, rep = pos["block"], target["block"]
        out["curse_block"] = {}
        for form in ("spline", "spline_tail"):
            own, ctx, _, models = fit_on_half(p, fit_docs, n_knots=DEFAULT_KNOTS, min_state_size=hi,
                                              return_models=True, own_form=form)
            dec = decompose(None, p, own, ctx, codes, counts[:cal_boot], pos_mask=rep, **ex)
            ts = two_stage(dec, None, p, *models, codes, counts[:cal_boot], fit_docs, rep,
                           fit_min_state_size=hi, **ex)
            f, r = ts.field.contrast(hi, 1), ts.residual.contrast(hi, 1)
            out["curse_block"][form] = summary(f[0] + r[0], f[1] + r[1])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--half", choices=("fit", "report"), required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[4, 2, 8], help="4 is primary")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--cal-boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: artefacts are append-only, choose a new name")
    meta = trace_meta(a.traces)
    split = load_split(a.manifest, meta.get("dataset"))
    block = (meta.get("config") or {}).get("block_length")
    if block != 32:
        raise SystemExit(f"{a.traces}: block_length {block}, not a trace decoded in blocks of 32")
    fit = [d for d, h in split.items() if h == 0]
    target = fit if a.half == "fit" else [d for d, h in split.items() if h == 1]
    read = fit if a.half == "fit" else sorted(split)
    res = {"what": "C1's E1 with pools from the active block, against pools from the span (deviation 29)",
           "half": a.half, "sign": "conf - agree (positive = overconfident)", "primary": f"k = 4, HI = {PRIMARY}",
           "arms": {}}
    for k in a.k:
        df = load_traces(a.traces, columns=list(SCALAR_COLUMNS) + list(BLOCK_COLUMNS),
                         filters=[[*arm_filter(f"decoder:topk_conf:k{k}"), ("doc_id", "in", read)]])
        res["arms"][f"k{k}"] = r = {
            f"hi{hi}": analyse(df, hi, fit, target, a.n_boot, a.cal_boot if a.half == "report" else 0) for hi in HIS}
        for hi, x in r.items():
            print(f"[c1-block] {a.half} k={k} {hi}:", {f: [round(x["all"][f]["E1"]["value"], 4),
                  [round(c, 4) for c in x["all"][f]["E1"]["ci"]]] for f in ("block", "span")}, flush=True)
    res.update(config={"n_boot": a.n_boot, "cal_boot": a.cal_boot, "k": a.k, "min_docs": MIN_DOCS},
               inputs={"traces": Path(a.traces).name, "traces_sha256": sha256_file(a.traces),
                       "model": meta.get("model"), "manifest_sha256": sha256_file(a.manifest)},
               provenance=provenance())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"[c1-block] wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
