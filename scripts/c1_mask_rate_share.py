#!/usr/bin/env python3
"""How much of E1 comes from states above a mask rate of 0.9 (deviations 22 and 27).

    python scripts/c1_mask_rate_share.py --traces <run>.dataset.json --manifest artifacts/split_manifest_gsm8k.json \
        --label LladaInstructGsm --out artifacts/c1/mask_rate_share/LladaInstructGsm.json

E1 inside a band (scripts/c1_mask_rate.py) is an average over that band's states and does not say what
the band adds to the E1 of all states.  Setting c - a to 0 outside the band does: the contributions of
the bands sum to E1 exactly.  k = 4 decoder states, both halves separately, document bootstrap.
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

from c1_mask_rate import EDGES, HI, LO, MASKS  # noqa: E402
from c3 import N_POOLS, POOL_SIZES, RETAIN  # noqa: E402
from c3.assemble import SCALAR_COLUMNS, arm_filter, load_traces, position_and_pool_frames, trace_meta  # noqa: E402
from c3.endpoints.e1 import winner_gap  # noqa: E402
from c3.provenance import collect as provenance, sha256_file  # noqa: E402
from c3.stats import doc_boot_counts, percentile_ci  # noqa: E402


def contributions(df, n_boot: int, seed: int = 0) -> dict:
    codes = np.unique(df["doc_id"].to_numpy(np.int64))
    pos, pools = position_and_pool_frames(df, pool_sizes=POOL_SIZES, n_pools_per_size=N_POOLS, seed=seed,
                                          retain=RETAIN, min_state_size=HI)
    counts = doc_boot_counts(codes.size, n_boot, seed=seed, label="c1-mask-rate")

    def e1(b):
        g = winner_gap(pools, pos, pos.conf * b, pos.agree * b, codes, counts)
        return g.contrast(HI, LO)
    total, total_draws = e1(np.ones(pos.mask_rate.size))
    out = {"n_docs": int(codes.size), "E1": {"value": total, "ci": list(percentile_ci(total_draws))}, "bands": []}
    for lo, hi in zip(EDGES, EDGES[1:]):
        v, draws = e1(((pos.mask_rate > lo) & (pos.mask_rate <= hi)).astype(float))
        out["bands"].append({"rates": [lo, hi], "contribution": {"value": v, "ci": list(percentile_ci(draws))},
                             "share": {"value": v / total, "ci": list(percentile_ci(draws / total_draws))}})
    if abs(sum(r["contribution"]["value"] for r in out["bands"]) - total) > 1e-9:
        raise SystemExit("the bands do not sum to E1")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: artefacts are append-only")
    half = {int(d): int(h) for d, h in json.loads(Path(a.manifest).read_text()).items()}
    df = load_traces(a.traces, columns=SCALAR_COLUMNS, filters=[arm_filter(MASKS[1])])
    res = {"label": a.label, "mask_kind": MASKS[1], "contrast": f"Delta({HI}) - Delta({LO})",
           "sign": "conf - agree (positive = overconfident)", "n_boot": a.n_boot, "halves": {}}
    for name, h in (("fit", 0), ("report", 1)):
        keep = [d for d, x in half.items() if x == h]
        res["halves"][name] = r = contributions(df[df["doc_id"].isin(keep)].reset_index(drop=True), a.n_boot)
        print(a.label, name, f"E1 {r['E1']['value']:.4f}", "shares", [round(b["share"]["value"], 3) for b in r["bands"]],
              "top", [round(x, 3) for x in r["bands"][-1]["share"]["ci"]], flush=True)
    meta = trace_meta(a.traces)
    res.update(input={"file": Path(a.traces).name, "sha256": sha256_file(a.traces),
                      "model": meta.get("model"), "dataset": meta.get("dataset")}, provenance=provenance())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
