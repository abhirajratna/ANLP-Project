#!/usr/bin/env python3
"""Is D_par's per-rank KL larger when a commit sits next to an earlier one?

Reads a T10 run's .text.parquet (no model).  A rank >= 2 row is *adjacent* when its
position is one away from an earlier rank's position in the same state.  The contrast
is taken inside each (mask rate, rank) cell, since both drive how often commits touch
and how large the KL is, and weighted by the cell's number of adjacent rows.  The
all-[MASK] state (rate 1.0) is left out: it is one input shared by every document.
Intervals resample documents.  With --controls it also matches on confidence and bins
the distance to the nearest earlier commit (written beside, as ...-controls.json).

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


DISTANCES = (("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5-8", 5, 8), ("9-16", 9, 16))
"""Bins of the distance to the nearest earlier commit; more than 16 away is the reference."""


def mark_adjacent(df: pd.DataFrame) -> pd.DataFrame:
    """Adds ``distance`` (to the nearest earlier rank of the state; nan at rank 1) and
    ``adjacent`` (distance 1)."""
    df = df.sort_values(["doc_id", "rate_idx", "rank"]).copy()
    dist = []
    for _, g in df.groupby(["doc_id", "rate_idx"], sort=False):
        seen: list[int] = []
        for p in g["position"]:
            dist.append(min((abs(p - q) for q in seen), default=np.nan))
            seen.append(p)
    df["distance"] = dist
    df["adjacent"] = df["distance"] == 1
    return df


def _matched(kl, doc, n_docs, cell, near, far, counts) -> dict:
    """Mean KL of ``near`` rows minus ``far`` rows inside each cell, weighted by the cell's
    near rows.  A cell needs both.  ``counts`` (draws, docs) resamples documents."""
    keep = near | far
    group = np.where(near[keep], 0, 1)
    total = np.zeros((2, 2, n_docs, int(cell.max()) + 1))
    np.add.at(total[0], (group, doc[keep], cell[keep]), kl[keep])
    np.add.at(total[1], (group, doc[keep], cell[keep]), 1.0)

    def estimate(weights):
        s = np.einsum("bd,gdc->gbc", weights, total[0])
        n = np.einsum("bd,gdc->gbc", weights, total[1])
        both = (n[0] > 0) & (n[1] > 0)
        mean = s / np.where(n > 0, n, 1.0)
        w = n[0] * both
        den = w.sum(axis=1, keepdims=True)          # 0: no shared cell, so nan
        w = np.divide(w, den, out=np.full_like(w, np.nan), where=den > 0)
        return (mean[0] * w).sum(axis=1), (mean[1] * w).sum(axis=1)

    a, b = estimate(np.ones((1, n_docs)))
    boot_a, boot_b = estimate(counts)
    return {"n_near": int(near.sum()), "n_far": int(far.sum()), "near_mean": float(a[0]),
            "far_mean_same_cells": float(b[0]),
            "diff": {"mean": float(a[0] - b[0]), "ci95": list(percentile_ci(boot_a - boot_b))}}


def _rows(df: pd.DataFrame, n_boot: int, seed: int):
    """The ranks >= 2 below rate 1, their document index and the resample matrix."""
    df = mark_adjacent(df)
    df = df[(df["rank"] >= 2) & (df["target_rate"] < 1.0)]
    docs, doc = np.unique(df["doc_id"], return_inverse=True)
    counts = doc_boot_counts(docs.size, n_boot=n_boot, seed=seed, label="c2-adjacency")
    return df, doc, docs.size, counts.astype(float)


def _cells(*columns) -> np.ndarray:
    return np.unique(np.stack(columns, axis=1), axis=0, return_inverse=True)[1].ravel()


def contrast(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    df, doc, n_docs, counts = _rows(df, n_boot, seed)
    near = df["adjacent"].to_numpy()
    got = _matched(df["kl"].to_numpy(), doc, n_docs, _cells(df["rate_idx"], df["rank"]),
                   near, ~near, counts)
    return {"n_docs": int(n_docs), "n_adjacent": got["n_near"], "n_other": got["n_far"],
            "adjacent_mean": got["near_mean"],
            "other_mean_same_cells": got["far_mean_same_cells"], "diff": got["diff"],
            "n_boot": int(n_boot), "seed": int(seed)}


def controls(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0, conf_bins: int = 13) -> dict:
    """The same contrast with confidence matched, and KL by distance to the nearest commit.

    Adjacent commits are less confident, and KL has more room to move there.  Cells are
    confidence quantile x mask-rate group (rate_idx 0-2, 3-5, 6-8), and for the adjacent
    contrast also rank group (2, 3-4, 5-8).
    """
    df, doc, n_docs, counts = _rows(df, n_boot, seed)
    kl, dist = df["kl"].to_numpy(), df["distance"].to_numpy()
    edges = np.quantile(df["conf"], np.linspace(0, 1, conf_bins + 1)[1:-1])
    conf = np.searchsorted(np.unique(edges), df["conf"].to_numpy(), side="left")
    rate = df["rate_idx"].to_numpy() // 3
    rank = np.digitize(df["rank"], [3, 5])
    near = dist == 1
    ref = dist > 16
    return {"n_docs": int(n_docs), "conf_bins": int(conf_bins), "n_boot": int(n_boot),
            "seed": int(seed),
            "adjacent_vs_rest": _matched(kl, doc, n_docs, _cells(conf, rate, rank), near, ~near,
                                         counts),
            "by_distance": [
                {"distance": name, **_matched(kl, doc, n_docs, _cells(conf, rate),
                                              (dist >= lo) & (dist <= hi), ref, counts)}
                for name, lo, hi in DISTANCES]}


def main(path: str, mode: str = "") -> int:
    src = Path(path)
    suffix = "-controls" if mode == "--controls" else ""
    dest = src.with_name(src.stem.replace("t10_", "adjacency_", 1) + suffix + ".json")
    if dest.exists():
        raise SystemExit(f"{dest} already exists; artefacts are append-only")
    rows = src.with_suffix(".text.parquet")
    out = {"task": "T10-adjacency", "source": str(src), "rows_sha256": sha256_file(rows),
           "unit": "nats of KL per committed rank >= 2, mask rates below 1",
           **(controls if suffix else contrast)(pd.read_parquet(rows))}
    out["provenance"] = provenance()
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("provenance", "rows_sha256")}))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
