#!/usr/bin/env python3
"""Is D_par's per-rank KL larger when a commit sits next to an earlier one?

Reads a T10 run's .text.parquet (no model).  A rank >= 2 row is *adjacent* when its
position is one away from an earlier rank's position in the same state.  The contrast
is taken inside each (mask rate, rank) cell, since both drive how often commits touch
and how large the KL is, and weighted by the cell's number of adjacent rows.  The
all-[MASK] state (rate 1.0) is left out: it is one input shared by every document.
Intervals resample documents.

    python scripts/c2_adjacency.py artifacts/c2/t10_llada-8b-base_fp16_main-kl.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from c3 import N_BOOT
from c3.provenance import collect as provenance, sha256_file
from c3.stats import doc_boot_counts, percentile_ci


def mark_adjacent(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["doc_id", "rate_idx", "rank"]).copy()
    flags = []
    for _, g in df.groupby(["doc_id", "rate_idx"], sort=False):
        seen: set[int] = set()
        for p in g["position"]:
            flags.append(p - 1 in seen or p + 1 in seen)
            seen.add(p)
    df["adjacent"] = flags
    return df


def contrast(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    df = mark_adjacent(df)
    df = df[(df["rank"] >= 2) & (df["target_rate"] < 1.0)]
    docs, doc = np.unique(df["doc_id"], return_inverse=True)
    _, cell = np.unique(df[["rate_idx", "rank"]].to_numpy(), axis=0, return_inverse=True)
    cell = cell.ravel()
    # per document and cell: KL sum and row count, adjacent (0) and other (1)
    total = np.zeros((2, 2, docs.size, cell.max() + 1))
    group = (~df["adjacent"].to_numpy()).astype(int)
    np.add.at(total[0], (group, doc, cell), df["kl"].to_numpy())
    np.add.at(total[1], (group, doc, cell), 1.0)

    def estimate(weights):                                  # (draws, docs)
        s = np.einsum("bd,gdc->gbc", weights, total[0])
        n = np.einsum("bd,gdc->gbc", weights, total[1])
        both = (n[0] > 0) & (n[1] > 0)                      # a cell needs both groups
        mean = s / np.where(n > 0, n, 1.0)
        w = n[0] * both
        w = w / w.sum(axis=1, keepdims=True)
        return (mean[0] * w).sum(axis=1), (mean[1] * w).sum(axis=1)

    near, far = estimate(np.ones((1, docs.size)))
    boot_near, boot_far = estimate(
        doc_boot_counts(docs.size, n_boot=n_boot, seed=seed, label="c2-adjacency").astype(float))
    return {"n_docs": int(docs.size), "n_adjacent": int(total[1][0].sum()),
            "n_other": int(total[1][1].sum()), "adjacent_mean": float(near[0]),
            "other_mean_same_cells": float(far[0]),
            "diff": {"mean": float(near[0] - far[0]),
                     "ci95": list(percentile_ci(boot_near - boot_far))},
            "n_boot": int(n_boot), "seed": int(seed)}


def main(path: str) -> int:
    src = Path(path)
    dest = src.with_name(src.stem.replace("t10_", "adjacency_", 1) + ".json")
    if dest.exists():
        raise SystemExit(f"{dest} already exists; artefacts are append-only")
    rows = src.with_suffix(".text.parquet")
    out = {"task": "T10-adjacency", "source": str(src), "rows_sha256": sha256_file(rows),
           "unit": "nats of KL per committed rank >= 2, mask rates below 1",
           **contrast(pd.read_parquet(rows))}
    out["provenance"] = provenance()
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("adjacent_mean", "other_mean_same_cells", "diff",
                                          "n_adjacent", "n_other")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
