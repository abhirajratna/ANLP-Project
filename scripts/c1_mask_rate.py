#!/usr/bin/env python3
"""Where along decoding E1 lives: Delta(32) - Delta(1) within bands of the mask rate (deviation 22).

    python scripts/c1_mask_rate.py --traces <run>.dataset.json --manifest artifacts/split_manifest_gsm8k.json \
        --half report --label LladaInstructGsm --out artifacts/c1/mask_rate/LladaInstructGsm_report.json

E1 pools states from an almost full mask to 32 masked positions.  This splits them by the share
of the answer (or passage) still masked, with the document bootstrap of C1.  Exploratory.
``--half fit`` is for anything that informs a decoding rule, which must not see the report half.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from c3 import N_POOLS, POOL_SIZES, RETAIN  # noqa: E402
from c3.assemble import SCALAR_COLUMNS, arm_filter, load_traces, position_and_pool_frames, trace_meta  # noqa: E402
from c3.endpoints.e1 import delta_m  # noqa: E402
from c3.provenance import collect as provenance, sha256_file  # noqa: E402
from c3.stats import doc_boot_counts, percentile_ci  # noqa: E402

HI, LO = max(POOL_SIZES), min(POOL_SIZES)
MASKS = ("uniform", "decoder:topk_conf:k4")
EDGES = (0.0, .35, .55, .75, .9, 1.0)
MIN_DOCS = 20


def bands(df, n_boot: int, seed: int = 0) -> list[dict]:
    """One row per band, and first the row of all bands together (the plain E1)."""
    codes = np.unique(df["doc_id"].to_numpy(np.int64))
    pos, pools = position_and_pool_frames(df, pool_sizes=POOL_SIZES, n_pools_per_size=N_POOLS, seed=seed,
                                          retain=RETAIN, min_state_size=HI)
    counts = doc_boot_counts(codes.size, n_boot, seed=seed, label="c1-mask-rate")
    used = pos.n_masked >= HI
    total = np.unique(pos.state_id[used]).size
    out = []
    for lo, hi in ((EDGES[0], EDGES[-1]), *zip(EDGES, EDGES[1:])):
        b = (pos.mask_rate > lo) & (pos.mask_rate <= hi)
        n_docs, n_states = (int(np.unique(x[b & used]).size) for x in (pos.doc_id, pos.state_id))
        row = {"rates": [lo, hi], "n_docs": n_docs, "n_states": n_states, "share_of_states": n_states / total}
        if n_docs >= MIN_DOCS:
            d = delta_m(pools, pos, codes, counts, pos_mask=b, method="mc", pool_sizes=POOL_SIZES, min_state_size=HI)
            v, draws = d.contrast(HI, LO)
            row["E1"] = {"value": v, "ci": list(percentile_ci(draws))}
            for m in (LO, HI):
                j = d.index(m)
                row[f"delta_{m}"] = {"value": float(d.point[j]), "ci": list(percentile_ci(d.draws[:, j]))}
        out.append(row)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--half", required=True, choices=["fit", "report"])
    ap.add_argument("--label", default="")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: artefacts are append-only")
    keep = [int(d) for d, h in json.loads(Path(a.manifest).read_text()).items() if int(h) == (a.half == "report")]
    res = {"label": a.label, "half": a.half, "contrast": f"Delta({HI}) - Delta({LO})",
           "sign": "conf - agree (positive = overconfident)", "n_boot": a.n_boot, "by_mask_kind": {}}
    for mask in MASKS:
        df = load_traces(a.traces, columns=SCALAR_COLUMNS, filters=[arm_filter(mask)])
        df = df[df["doc_id"].isin(keep)].reset_index(drop=True)
        res["by_mask_kind"][mask] = rows = bands(df, a.n_boot)
        print(a.label, a.half, mask, " ".join(f"({r['rates'][0]:g},{r['rates'][1]:g}]:{r['E1']['value']:+.3f}"
                                              for r in rows if "E1" in r), flush=True)
    meta = trace_meta(a.traces)
    res.update(input={"file": Path(a.traces).name, "sha256": sha256_file(a.traces),
                      "model": meta.get("model"), "dataset": meta.get("dataset")}, provenance=provenance())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
