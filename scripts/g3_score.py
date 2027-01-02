#!/usr/bin/env python3
"""Score the G3 sweep, once, in the order of deviation 33: no answer is scored before every speed is read.

    python scripts/g3_score.py --runs /home2/$USER/c3-runs/t12 --tasks /home2/$USER/c3-runs/corpus/tasks \
        --out artifacts/c3/g3_main_test.json

``--runs`` holds g3-sweep-<model>-<task> of every cell, and g3-extra-<model>-<task> where one more setting was decoded.
Runs of another account have to be copied there first.

1. Every cell must be complete, with the grid it was decoded from, and the task files must be those of
   artifacts/task_manifest.json, in ``--tasks`` and in the runs.  If C3b or the threshold misses 4 or 8 tokens per step on
   GSM8K or MBPP and the cell has no extra run, it stops here and names the commands.  An extra run in any other cell is
   refused: deviation 33 gives one more setting only for a missed speed, and HumanEval is in no test.
2. The main test runs on answers that are all wrong, and its output is dropped: whatever it refuses, it refuses now.
3. ``score_t12.py`` for each cell.  Verdicts are written beside the run and kept, so a stopped job goes on where it was.
4. ``g3_main_test.py`` on all cells.

It runs the code that the models wrote for MBPP and HumanEval: a compute node, ``submit_g3.sh score``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import g3_main_test as G
import score_t12
from c3.data.tasks import load_split, task_file
from c3.provenance import sha256_file


def read_speeds(runs: Path, grids: Path, lost) -> tuple[list[dict], list[dict], list[str]]:
    """(cells without verdicts, one {run, grid, extra} for each, the cells that need one more setting)."""
    cells, where, short = [], [], []
    for m, t in ((m, t) for m in G.MODELS for t in G.SIZE if (m, t) not in lost):
        run, grid, more = runs / f"g3-sweep-{m}-{t}", grids / f"g3_grid_{m}_{t}.json", runs / f"g3-extra-{m}-{t}"
        cell, extra = G.load_cell(run, grid), None
        if (cell["model"], cell["task"]) != (m, t):
            raise SystemExit(f"{run} is a run of {cell['model']} on {cell['task']}")
        missed = not G.show_speeds(cell) and t in G.TESTED
        if more.exists():
            if not missed:
                raise SystemExit(f"{more}: " + ("C3b and the threshold reach 4 and 8 without it" if t in G.TESTED else f"{t} is in no test")
                                 + ", so deviation 33 gives this cell no extra setting")
            metas = sorted(more.glob("t12.shard*.meta.json"))
            if not metas:
                raise SystemExit(f"{more}: no t12.shard*.meta.json")
            its = Path(json.loads(metas[0].read_text(encoding="utf-8"))["configs_path"])
            extra = (more, its if its.exists() else grids / its.name)      # decoded in another account: load_cell checks the hash
            cell = G.join(cell, G.load_cell(*extra))
            G.show_speeds(cell)
        elif missed:
            short.append(f"g3_main_test.py --speeds {run} {grid} --extra-grid prereg/g3_extra_{m}_{t}.json, commit it, then "
                         f"C3_TASKS={t} submit_g3.sh extra {m} prereg/g3_extra_{m}_{t}.json")
        cells.append(cell)
        where.append({"run": run, "grid": grid, "extra": extra, "task": t})
    return cells, where, short


def wrong_tasks(folder: Path, manifest: Path, cells: list[dict]) -> list[str]:
    """What differs from the manifest's task files.  Found only when its cell is scored, it would stop the job with others seen."""
    want, bad = {x["task"]: x["sha256"] for x in json.loads(manifest.read_text(encoding="utf-8"))["tasks"]}, []
    for t in dict.fromkeys(c["task"] for c in cells):
        p = folder / task_file(t)
        if not p.exists():
            bad.append(f"{p} is missing")
        elif sha256_file(p) != want[t]:
            bad.append(f"{p} is not the file of {manifest}")
    return bad + [f"{c['model']} on {c['task']} was decoded from another task file than {manifest} has"
                  for c in cells if c["inputs"]["task_jsonl_sha256"] != want[c["task"]]]


def verdicts(run: Path, task_jsonl: Path, workers: int) -> Path:
    """The verdicts of ``run``, scored now if they are not there yet."""
    out = run.with_name(run.name + ".verdicts.jsonl")
    if not out.exists():
        part = out.with_name(out.name + ".part")
        score_t12.main([str(run), "--task-jsonl", str(task_jsonl), "--workers", str(workers),
                        "--out", str(run.with_name(run.name + ".score.json")), "--per-record", str(part)])
        part.replace(out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True, help="the task files of prepare_tasks.py")
    ap.add_argument("--task-manifest", type=Path, default=G.ROOT / "artifacts" / "task_manifest.json")
    ap.add_argument("--grids", type=Path, default=Path("prereg"))
    ap.add_argument("--without", nargs=3, action="append", default=[], metavar=("MODEL", "TASK", "REASON"),
                    help="a cell that cannot be had; nothing is claimed then")
    ap.add_argument("--workers", type=int, default=4, help="parallel code executions")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: the sweep is scored once")
    lost = {(m, t): why for m, t, why in a.without}
    cells, where, short = read_speeds(a.runs, a.grids, lost)
    bad = wrong_tasks(a.tasks, a.task_manifest, cells)
    if bad:
        raise SystemExit("nothing is scored.\n  " + "\n  ".join(bad))
    if short:
        raise SystemExit("nothing is scored: C3b or the threshold misses 4 or 8 tokens per step (deviation 33).\n  " + "\n  ".join(short))
    wrong = [{**c, "right": np.zeros_like(c["right"]), "apart": {**c["apart"], "right": np.zeros_like(c["apart"]["right"])}} for c in cells]
    tested = {k: why for k, why in lost.items() if k in G.CELLS}
    G.analyse(wrong, {t: load_split(G.ROOT / "artifacts" / f"split_manifest_{t}.json", t) for t in G.TESTED}, 20, tested)
    print("[g3] every speed is read and the main test accepts the cells; scoring", flush=True)
    args = []
    for w in where:
        file = a.tasks / task_file(w["task"])
        args += ["--cell", w["run"], w["grid"], verdicts(w["run"], file, a.workers)]
        if w["extra"]:
            args += ["--extra", *w["extra"], verdicts(w["extra"][0], file, a.workers)]
    for (m, t), why in tested.items():
        args += ["--without", m, t, why]
    return G.main([*map(str, args), "--out", str(a.out)])


if __name__ == "__main__":
    raise SystemExit(main())
