#!/usr/bin/env python3
"""Sequence-level ECE, Brier and AUROC of committed confidence.  (deviation 31, ``c3/seqcal.py``)

    python scripts/score_t12.py runs/t12/x --task-jsonl ... --out x.score.json --per-record x.jsonl
    python scripts/seq_calibration.py runs/t12/x --verdicts x.jsonl \\
        --manifest artifacts/split_manifest_gsm8k.json --half report \\
        --pair 'c3b[beta=0.2]' 'threshold[tau=0.9]' --out artifacts/c3/g3_seqcal_gsm8k.json

Every decoder is measured on the same problems: those that all of them finished.  ``--pair A B``
adds the paired difference A - B, on one document bootstrap; each decoder's ``own`` - ``raw``
is always given for the calibrated ones.  Each decoder also gets the AUROC of its answers' length
alone (shorter = more confident) and the number of answers that never stop.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from c3.data.tasks import load_split
from c3.provenance import collect as provenance, sha256_file
from c3.seqcal import (AGGREGATES, METRICS, N_BINS, SCORES, auroc, estimate, n_tokens, sequence_confidence,
                       sequence_metrics)
from c3.stats import doc_boot_counts
from score_t12 import read_records

HALF = {"fit": 0, "report": 1}


def join(records: list, verdicts: list) -> tuple[str, dict]:
    """(task, {config: {doc_id: (record, correct)}}) of the completions without a driver error."""
    right = {}
    for v in verdicts:
        k = (v["run_id"], v["task"], v["config"], int(v["doc_id"]))
        if right.setdefault(k, bool(v["correct"])) != bool(v["correct"]):
            raise SystemExit(f"two verdicts for {k}")
    out, tasks = defaultdict(dict), {r["task"] for r in records}
    if len(tasks) != 1:
        raise SystemExit(f"one task at a time, the records hold {sorted(tasks)}")
    for r in records:
        d, k = int(r["doc_id"]), (r.get("run_id"), r["task"], r["config"], int(r["doc_id"]))
        if d in out[r["config"]]:
            raise SystemExit(f"{r['config']} doc {d} is in two runs; give one run per call")
        if k not in right:
            raise SystemExit(f"no verdict for {k}: score this run first")
        if not r.get("error"):
            out[r["config"]][d] = (r, right[k])
        else:
            out[r["config"]][d] = None
    return tasks.pop(), dict(out)


def analyse(by: dict, docs: list, pairs, n_boot: int, seed: int = 0) -> dict:
    counts = doc_boot_counts(len(docs), n_boot, seed, label="seq-calibration")
    m, answer = {}, {}
    for cfg, rows in by.items():
        y = [rows[d][1] for d in docs]
        length = np.array([n_tokens(rows[d][0]) for d in docs], np.float64)
        answer[cfg] = {"n_unstopped": sum(rows[d][0]["stop_index"] is None for d in docs),
                       "mean_tokens": float(length.mean()),
                       "auroc_of_length": estimate(auroc(-length, y)[0], auroc(-length, y, counts))}
        for s in SCORES:
            for g in AGGREGATES:
                m[cfg, s, g] = sequence_metrics(
                    [sequence_confidence(rows[d][0], s, g) for d in docs], y, counts)

    def diff(a, b):
        return {k: estimate(m[a][k][0] - m[b][k][0], m[a][k][1] - m[b][k][1]) for k in METRICS}

    calibrated = [c for c, rows in by.items() if rows[docs[0]][0].get("commit_pi") is not None]
    grid = [(s, g) for s in SCORES for g in AGGREGATES]
    return {"answers": answer, "configs": {c: {f"{s}_{g}": {k: estimate(*m[c, s, g][k]) for k in METRICS}
                            for s, g in grid} for c in by},
            "own_minus_raw": {c: {g: diff((c, "own", g), (c, "raw", g)) for g in AGGREGATES}
                              for c in calibrated},
            "pairs": [{"a": a, "b": b, **{f"{s}_{g}": diff((a, s, g), (b, s, g)) for s, g in grid}}
                      for a, b in pairs]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path, help="run_t12.py output directories")
    ap.add_argument("--verdicts", nargs="+", required=True, help="score_t12.py --per-record")
    ap.add_argument("--half", choices=["all", "fit", "report"], required=True)
    ap.add_argument("--manifest", default=None, help="the task's split; needed unless --half all")
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"))
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: artefacts are append-only, choose a new name")
    if a.half != "all" and not a.manifest:
        raise SystemExit(f"--half {a.half} needs --manifest")

    records, inputs, warnings = read_records(a.dirs)
    verdicts = [json.loads(x) for p in a.verdicts
                for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
    task = {r["task"] for r in records}
    if a.half != "all":
        if len(task) != 1:
            raise SystemExit(f"one task at a time, the records hold {sorted(task)}")
        split = load_split(a.manifest, next(iter(task)))
        records = [r for r in records if split.get(int(r["doc_id"])) == HALF[a.half]]
        if not records:
            raise SystemExit(f"no record is in the {a.half} half")
    task, by = join(records, verdicts)
    unknown = {c for p in a.pair for c in p} - set(by)
    if unknown:
        raise SystemExit(f"not in the records: {sorted(unknown)}; there: {sorted(by)}")
    seen = set().union(*by.values())
    docs = sorted(d for d in seen if all(rows.get(d) is not None for rows in by.values()))
    if len(docs) < 2 * N_BINS:
        raise SystemExit(f"{len(docs)} problems were finished by every configuration; too few")
    res = {"what": "sequence-level calibration of committed confidence", "task": task,
           "half": a.half, "n_docs": len(docs), "n_not_finished_by_all": len(seen) - len(docs),
           "n_bins": N_BINS, "n_boot": a.n_boot, **analyse(by, docs, a.pair, a.n_boot),
           "inputs": {"records": inputs, "manifest": a.manifest,
                      "verdicts": [{"path": p, "sha256": sha256_file(p)} for p in a.verdicts]},
           "warnings": warnings, "provenance": provenance()}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    for c, r in res["configs"].items():
        x = r["raw_geo"]
        print(f"[seqcal] {c:36s} acc {x['accuracy']['value']:.3f}  raw: "
              + "  ".join(f"{k} {x[k]['value']:.3f}" for k in ("ece", "brier", "auroc")))
    print(f"[seqcal] {task} {a.half}: {len(docs)} problems, {len(seen) - len(docs)} left out -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
