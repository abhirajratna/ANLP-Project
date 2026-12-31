#!/usr/bin/env python3
"""G1: how far off-distribution C3b's features are at decode time.

    python scripts/c3_decode_shift.py \\
        --trace mbpp=runs/traces/c1-llada-instruct-mbpp-v2/c1-llada-instruct-mbpp-v2.dataset.json \\
        --trace gsm8k=runs/traces/c1-llada-instruct-gsm8k/c1-llada-instruct-gsm8k.dataset.json \\
        --manifest mbpp=artifacts/split_manifest_mbpp.json \\
        --manifest gsm8k=artifacts/split_manifest_gsm8k.json \\
        --out artifacts/c3/g1_decode_shift_fit.json

Only fit-half documents (``split == 0``) are read.  The first version of this artifact,
g1_decode_shift.json, sampled both halves; deviation 30 records it.

``c3.decode.loop.decode`` takes ``b = the first block with any masked position``, scores
ONLY that block's still-masked positions, and drains block b before block b+1 begins.
The C1 traces C3b is fitted on were collected without blocks: a state's rows are every
masked position of the generated span -- ``rows == n_masked`` at every state -- and the
decoder that produced them committed wherever its confidence was highest, anywhere in
the span.

So the rows the calibrator learns from are not the rows it will be asked to rank, and
the two differ in how their distances are distributed, which a check of the fitted range
alone does not show.

Two numbers are reported per task.

``active_block_share`` is exact and needs no simulation: for each trace state, the share
of its rows that sit in the lowest block holding a masked position -- the block a
sequential decoder would be scoring at that moment.  One minus it is the share of fit
rows that decode never ranks.

``log_dist_unmasked`` is compared between the trace's own masks and a replayed
sequential block decode of the same span: blocks in order, ``--commits-per-step``
positions per step, highest first-step ell within the active block.  The replay fixes
the mask pattern only; it borrows the trace's ell rather than rescoring, so it says
where the feature lands, not what the model would have predicted there.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from c3.calibrators import distance_to_visible
from c3.data.tasks import load_split
from c3.provenance import collect as provenance, sha256_file
from fit_c3b_calibrator import arm_filter


def active_block_share(df, block_length: int) -> tuple:
    """Rows in each state's lowest masked block, over all rows."""
    b = ((df["position"].to_numpy(np.int64)
          - df["span_start"].to_numpy(np.int64)) // max(int(block_length), 1))
    state = df["state_id"].to_numpy(np.int64)
    order = np.argsort(state, kind="stable")
    s_s, b_s = state[order], b[order]
    cuts = np.flatnonzero(np.r_[True, s_s[1:] != s_s[:-1], True])
    kept = sum(int((b_s[lo:hi] == b_s[lo:hi].min()).sum())
               for lo, hi in zip(cuts[:-1], cuts[1:]))
    return kept, int(b.size)


def replay(df, block_length: int, per_step: int) -> tuple:
    """log1p(distance) as the trace has it, and as a sequential block decode would.

    Both masks cover the WHOLE document, not the generated span.  ``distance_to_unmasked``
    treats everything in [0, doc_len) that is not a row of the state as visible, the
    prompt included, and ``c3.decode.loop`` passes ``x == mask_id`` over the whole canvas
    for the same reason: the first slot of the span is anchored by the last prompt token,
    and a span-local view would call it unanchored and report the span length instead.
    """
    fit, dec = [], []
    for _, g in df.groupby("doc_id"):
        st0 = g[g["state_id"] == g["state_id"].min()]
        n = int(st0["doc_len"].iloc[0])
        s0 = int(st0["span_start"].iloc[0])
        span = int(st0["span_len"].iloc[0])
        if n <= 0 or span <= 0 or s0 + span > n:
            continue
        for _, gs in g.groupby("state_id"):
            m = np.zeros(n, bool)
            idx = gs["position"].to_numpy(np.int64)
            idx = idx[(idx >= 0) & (idx < n)]
            if not idx.size:
                continue
            m[idx] = True
            fit.append(distance_to_visible(m)[m])
        score = np.full(n, -np.inf)
        idx0 = st0["position"].to_numpy(np.int64)
        ok = (idx0 >= 0) & (idx0 < n)
        score[idx0[ok]] = st0["ell"].to_numpy()[ok]
        m = np.zeros(n, bool)
        m[s0:s0 + span] = True
        for lo in range(s0, s0 + span, block_length):
            blk = np.arange(lo, min(lo + block_length, s0 + span))
            while m[blk].any():
                act = blk[m[blk]]
                dec.append(distance_to_visible(m)[act])
                m[act[np.argsort(-score[act])[:per_step]]] = False
    return np.concatenate(fit), np.concatenate(dec)


def describe(v) -> dict:
    lv = np.log1p(np.asarray(v, dtype=np.float64))
    return {"n": int(lv.size), "mean": float(lv.mean()), "median": float(np.median(lv)),
            "p10": float(np.percentile(lv, 10)), "p90": float(np.percentile(lv, 90))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--manifest", action="append", required=True, metavar="NAME=PATH",
                    help="the task's split manifest, one per --trace; only its fit half is read")
    ap.add_argument("--arm", default="decoder:topk_conf:k2")
    ap.add_argument("--block-length", type=int, default=32)
    ap.add_argument("--commits-per-step", type=int, default=2,
                    help="must match the arm; k2 commits 2")
    ap.add_argument("--docs", type=int, default=150, help="documents sampled per task")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from c3.assemble import read_trace_table, trace_meta

    tasks, inputs = {}, []
    manifests = dict(m.split("=", 1) for m in a.manifest)
    for spec in a.trace:
        if "=" not in spec:
            raise SystemExit(f"--trace wants NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        if name not in manifests:
            raise SystemExit(f"no --manifest for {name}")
        split = load_split(manifests[name], trace_meta(path).get("dataset"))
        fit_docs = sorted(d for d, h in split.items() if h == 0)
        df = read_trace_table(path, columns=["doc_id", "state_id", "position", "ell",
                                             "span_start", "span_len", "doc_len"],
                              filters=arm_filter(a.arm) + [("doc_id", "in", fit_docs)]).to_pandas()
        missing = [c for c in ("span_start", "span_len", "doc_len") if c not in df.columns]
        if missing:
            raise SystemExit(f"{path} has no {missing}; read_trace_table skips names a "
                             f"file lacks, and a span-local fallback would quietly "
                             f"change what the distance is measured against")
        docs = np.sort(df["doc_id"].unique())
        rng = np.random.default_rng(a.seed)
        pick = rng.choice(docs, size=min(a.docs, docs.size), replace=False)
        sub = df[df["doc_id"].isin(pick)]

        kept, total = active_block_share(sub, a.block_length)
        fit, dec = replay(sub, a.block_length, a.commits_per_step)
        lens = sub.groupby("doc_id")["span_len"].first().to_numpy()
        blocks = np.ceil(lens / a.block_length)
        tasks[name] = {
            "n_docs_sampled": int(pick.size), "n_docs_available": int(docs.size),
            "active_block_share": kept / total,
            "rows_decode_never_ranks": 1.0 - kept / total,
            "span_len": {"median": float(np.median(lens)), "max": int(lens.max())},
            "blocks_per_doc": {"mean": float(blocks.mean()),
                               "share_single_block": float(np.mean(blocks == 1))},
            "log_dist_unmasked": {"fit": describe(fit), "decode_replay": describe(dec)},
        }
        inputs.append({"task": name, "path": path, "sha256": sha256_file(path),
                       "manifest": manifests[name], "manifest_sha256": sha256_file(manifests[name])})

    rec = {
        "what": "fit-time versus decode-time distribution of C3b's structural features",
        "holdout": "fit half only (split == 0)",
        "arm": a.arm, "block_length": a.block_length,
        "commits_per_step": a.commits_per_step,
        "caveat": "The replay fixes the mask pattern only. It reuses each position's "
                  "first-step ell instead of rescoring, so it says where the feature "
                  "lands under block decoding, not what the model would predict there. "
                  "Nor does it reproduce the conditioning: in a real block decode the "
                  "earlier blocks are committed text the model attends to.",
        "tasks": tasks, "inputs": inputs, "provenance": provenance(),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, default=float), newline="")
    for name, t in tasks.items():
        f = t["log_dist_unmasked"]["fit"]
        d = t["log_dist_unmasked"]["decode_replay"]
        print(f"[shift] {name}: {t['rows_decode_never_ranks']:.1%} of fit rows are never "
              f"ranked at decode time; log1p(distance) median "
              f"{f['median']:.3f} -> {d['median']:.3f}, mean {f['mean']:.3f} -> "
              f"{d['mean']:.3f}")
    print(f"[shift] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
