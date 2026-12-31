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
their difference (paired: same documents, states and resamples), E1 in the first block and in the later
ones, and E1 by how full the block still is.  HI = 16 on states with at least 16 eligible positions
(primary); HI = 32 on full blocks, k = 4 only, since teacher-forced block starts are the same states for
every k.  Pool expectations are exact, not sampled.  ``decision`` applies the rule of deviation 29.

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

PRIMARY, BLOCK = 16, 32
FILL = ((16, 19), (20, 23), (24, 27), (28, 31), (32, 32))     # eligible positions left; whole blocks at k = 4: 16, 20, ...
MIN_DOCS = 20                 # contributing documents a contrast needs, as in c1_mask_rate.py
EXPECT = {"model": "llada-8b-instruct", "dataset": "gsm8k", "precision": "fp16", "task_format": "chat"}


def summary(value: float, draws: np.ndarray) -> dict:
    if not np.isfinite(draws).all():
        raise SystemExit("some resamples have no value: too few documents")
    return {"value": float(value), "ci": list(percentile_ci(draws)), "n_draws": int(draws.size)}


def check_coverage(wanted, got, meta: dict, arm: str) -> list:
    """The wanted documents an arm lacks; refused unless the collection recorded each as too long or
    non-finite.  A merged dataset does not keep ``--limit``, so a partial run shows only here."""
    lost = set(wanted) - {int(d) for d in got}
    excused = {int(x["doc_id"]) for x in meta.get("excluded_too_long") or []}
    excused |= {int(d) for d in meta.get("doc_ids_failed") or []}
    if lost - excused:
        raise SystemExit(f"{arm} lacks {len(lost - excused)} of {len(wanted)} documents (first: "
                         f"{sorted(lost - excused)[:5]}) that the collection does not record as excluded or failed")
    return sorted(lost)


def verdict(ci) -> str:
    return "above 0" if ci[0] > 0 else "below 0" if ci[1] < 0 else "holds 0"


def decide(r: dict) -> dict:
    """The rule of deviation 29 on one ``analyse`` result with HI = 16."""
    def of(cell):
        return verdict(cell["block"]["E1"]["ci"]) if "block" in cell else "not measured"
    v = {"pooled": of(r["all"]), "full_block": of(r["by_fill"]["32-32"]), "later_blocks": of(r["later_blocks"])}
    word = {"above 0": "grows", "below 0": "falls"}.get(v["pooled"])
    if word is None:
        v["E1"] = "no change with the field detected inside a block"
    elif v["full_block"] != v["pooled"]:
        v["E1"] = "depends on how full the block is"
    else:
        v["E1"] = f"overconfidence {word} with the field inside a block"
    if word and v["later_blocks"] != v["pooled"]:
        v["E1"] += ", in the first block only" if v["later_blocks"] != "not measured" else "; later blocks not measured"
    if "curse_block" in r:
        c = {f: verdict(x["ci"]) for f, x in r["curse_block"].items()}
        v["curse_by_knots"] = c
        v["curse"] = c["spline"] if len(set(c.values())) == 1 else "not determined: the knot sets disagree"
        v["growth_is_own_miscalibration"] = v["pooled"] == "above 0" and v["curse"] in ("holds 0", "below 0")
    return v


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
    left = {"block": el["n_eligible"].to_numpy(), "span": df["n_eligible"].to_numpy()}
    cells = {"all": None, "first_block": {k: ~x for k, x in later.items()}, "later_blocks": later}
    if hi == PRIMARY:
        cells |= {f"{a}-{b}": {k: (x >= a) & (x <= b) for k, x in left.items()} for a, b in FILL}
    out, by_fill = {}, {}
    for where, sel in cells.items():
        got, draws = {}, {}
        (by_fill if where[0].isdigit() else out)[where] = got
        for field, p in pos.items():
            keep = target[field] if sel is None else target[field] & sel[field]
            docs, states = np.unique(p.doc_id[keep]).size, np.unique(p.state_id[keep]).size
            if docs < MIN_DOCS:             # recorded, not fatal: the report half is run once
                got["missing"] = f"only {docs} documents"
                break
            use = np.isin(codes, np.unique(p.doc_id[keep]))      # resample contributing documents only
            c = doc_boot_counts(int(use.sum()), n_boot, seed=seed, label="c1-block")
            d = delta_m(None, p, codes[use], c, pos_mask=keep, **ex)
            v = d.contrast(hi, 1)
            got[field] = {"E1": summary(*v), "n_docs": int(docs), "n_states": int(states),
                          "delta": {str(int(m)): summary(d.point[j], d.draws[:, j])
                                    for j, m in enumerate(d.levels)}}
            draws[field] = v
        else:
            got["block_minus_span"] = summary(draws["block"][0] - draws["span"][0],
                                              draws["block"][1] - draws["span"][1])
    if by_fill:
        out["by_fill"] = by_fill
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
    if hi == PRIMARY:
        out["decision"] = decide(out)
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
    diff = {k: meta.get(k) for k, v in EXPECT.items() if meta.get(k) != v}
    if diff:
        raise SystemExit(f"{a.traces}: {diff}, the rule is for {EXPECT}")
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
        missing = check_coverage(read, df["doc_id"].unique(), meta, f"k = {k}")
        res["arms"][f"k{k}"] = r = {
            f"hi{hi}": analyse(df, hi, fit, target, a.n_boot, a.cal_boot if a.half == "report" else 0)
            for hi in ((PRIMARY, BLOCK) if k == 4 else (PRIMARY,))}
        r["missing_docs"] = missing
        for hi in (h for h in r if h.startswith("hi")):
            x = r[hi]["all"]
            print(f"[c1-block] {a.half} k={k} {hi}:", x.get("missing") or {f: [round(x[f]["E1"]["value"], 4),
                  [round(c, 4) for c in x[f]["E1"]["ci"]]] for f in ("block", "span")}, r[hi].get("decision", ""), flush=True)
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
