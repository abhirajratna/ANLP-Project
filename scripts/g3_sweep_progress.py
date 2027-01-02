#!/usr/bin/env python3
"""How far the cells of the G3 sweep are and whether anything is wrong, from counts, speeds and settings; never from an answer.

    python3 scripts/g3_sweep_progress.py /home2/$USER/c3-runs/t12/g3-sweep-*

Nobody reads the answers before all six cells are complete (deviation 39).  So that one can look at a running cell all the same,
this prints only how many problems are done, how long the rest takes, errors, and the speed of each matched setting against its
target.  A speed far from its target is marked but not counted as wrong: the targets were met on train problems.  Exit 1 if
something needs a look.  Standard library only, for the login node; the grids are those of this checkout.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

GRIDS = Path(__file__).resolve().parents[1] / "prereg"
SIZE = {"gsm8k": 1319, "mbpp": 500, "humaneval": 164}
FIELDS = ("config", "doc_id", "run_id", "n_forward", "seconds", "error")       # all that is taken from a record
OWN = ("shard", "label", "model_load_seconds", "task_jsonl", "provenance", "starts", "run_id", "configs_path", "manifest", "doc_ids")
ENOUGH, OFF = 30, .25                                                           # problems before a speed is judged, and how far it may be off


def read(path: Path) -> list[dict]:
    """The records.  The last line of a running part can be half written."""
    out, lines = [], path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        try:
            r = json.loads(line)
        except ValueError:
            if i < len(lines) - 1:
                raise SystemExit(f"{path}: line {i + 1} is broken")
            continue
        out.append({k: r.get(k) for k in FIELDS})
    return out


def look(run: Path, grids: Path = GRIDS) -> tuple[list[str], list[str]]:
    """(lines to print, what is wrong) for one cell."""
    m = re.fullmatch(r"g3-sweep-(.+)-(gsm8k|mbpp|humaneval)", run.name)
    if not m:
        return [f"{run.name}: not a cell of the sweep"], [f"{run.name}: unknown name"]
    grid_file = grids / f"g3_grid_{m[1]}_{m[2]}.json"
    grid = json.loads(grid_file.read_text(encoding="utf-8"))
    metas = {p: json.loads(p.read_text(encoding="utf-8")) for p in sorted(run.glob("t12.shard*.meta.json"))}
    if not metas:
        return [f"{run.name}: no part has started"], []
    bad, first = [], next(iter(metas.values()))
    want = {"model": m[1], "task": m[2], "half": "all", "limit": 0, "doc_ids_file": None, "precision": "fp16", "pc_sampler_variant": "full",
            "configs_sha256": hashlib.sha256(grid_file.read_bytes()).hexdigest(),
            "calibrator_sha256_by_kind": grid["calibration"]["calibrator_sha256_by_kind"],
            "osdt_schedule_sha256": grid["calibration"]["osdt_schedule_sha256"]}
    for p, x in metas.items():
        bad += [f"{p.name}: {k} is {x.get(k)!r}, not {v!r}" for k, v in want.items() if x.get(k) != v]
        bad += [f"{p.name}: {k} differs from the first part's" for k in first if k not in OWN and k not in want and x.get(k) != first[k]]
        bad += [f"{p.name}: started from uncommitted code" for s in x["starts"] if s["git_dirty"]]
    commits = sorted({s["git_commit"][:8] for x in metas.values() for s in x["starts"]})
    versions = {json.dumps({k: x["provenance"]["packages"].get(k) for k in ("torch", "transformers")}) for x in metas.values()}
    if len(commits) > 1 or len(versions) > 1:
        bad.append(f"more than one commit or library version: {commits}, {sorted(versions)}")
    lines, rows, n_configs = [], [], len(grid["configs"])
    for p, x in metas.items():
        records = p.with_name(p.name.replace(".meta.json", ".jsonl"))
        r, todo = read(records) if records.exists() else [], len(x["doc_ids"]) * n_configs
        spent = sum(y["seconds"] or 0 for y in r)
        left = f"about {spent / len(r) * (todo - len(r)) / 3600:.0f} h left" if r else "no record yet"
        lines.append(f"  part {x['shard']} of {x['num_shards']}: {len(r)} of {todo} records, {spent / 3600:.1f} h, {left if len(r) < todo else 'done'}")
        rows += r
    if len({(y["config"], y["doc_id"]) for y in rows}) != len(rows):
        bad.append("a problem was decoded twice with the same setting")
    errors = collections.Counter(str(y["error"]).split(":")[0] for y in rows if y["error"])
    if errors:
        bad.append(f"errors: {dict(errors)}")
    steps = collections.defaultdict(list)
    for y in rows:
        if not y["error"]:
            steps[y["config"]].append(y["n_forward"])
    for q in grid["picks"]:
        n = steps.get(q["config_key"], [])
        if len(n) >= ENOUGH:
            speed, target = first["gen_length"] * len(n) / sum(n), q.get("achieved_tokens_per_step") or q["target_tokens_per_step"]
            off = abs(speed / target - 1) > OFF
            lines.append(f"    {q['config_key']:58s} {speed:6.2f} tokens per step, aimed at {target:g}{'  <- off' if off else ''}")
    total = SIZE[m[2]] * n_configs
    return [f"{run.name}: {len(rows)} of {total} records ({100 * len(rows) / total:.0f}%), {len(metas)} of {first['num_shards']} parts started, "
            f"commit {', '.join(commits)}", *lines], bad


def main(argv=None) -> int:
    runs = [Path(a) for a in (sys.argv[1:] if argv is None else argv)]
    if not runs:
        print(__doc__)
        return 2
    wrong = []
    for run in runs:
        lines, bad = look(run)
        print("\n".join(lines + [f"  LOOK AT THIS: {b}" for b in bad]))
        wrong += bad
    print("nothing is wrong" if not wrong else f"{len(wrong)} thing(s) to look at")
    return int(bool(wrong))


if __name__ == "__main__":
    raise SystemExit(main())
