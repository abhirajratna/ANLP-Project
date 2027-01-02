#!/usr/bin/env python3
"""Add the settings that the authors of KLASS and Fast-dLLM use to a sweep grid.  (deviation 38)

    python scripts/add_published.py --grid prereg/g3_grid_llada-8b-instruct_mbpp-train.json --task humaneval \\
        --out prereg/g3_grid_llada-8b-instruct_humaneval.json

The sweep compares decoders at equal speed, so a baseline's knobs are far from its authors' at 4 and 8 tokens per
step.  These rows show it at the knobs of ``prereg/g3_published.json`` too.  They have no speed slot:
``g3_main_test.py`` reports them by themselves, and they enter no line and no verdict.

This is the last step before the sweep, after ``pick_knobs.py`` and ``add_crc_budgets.py``.  It makes one grid per test
task, because MBPP and HumanEval share their fitted knobs but not their published ones.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from c3.provenance import sha256_file  # noqa: E402
from pick_knobs import config_key  # noqa: E402
from run_t12 import check_fit_data  # noqa: E402

SETTINGS = ROOT / "prereg" / "g3_published.json"


def add_published(grid: dict, settings: dict, task: str, refs: dict) -> dict:
    """``grid`` for the sweep of ``task``, with the published settings of its model."""
    if "published" in grid:
        raise SystemExit("the grid already has published settings")
    check_fit_data("the grid", grid.get("task"), task, "all")
    model = (grid.get("calibration") or {}).get("model")
    try:
        new = settings["settings"][model][task]
    except KeyError:
        raise SystemExit(f"no published settings for {model} on {task}")
    have = {config_key(c) for c in grid["configs"]}
    return {**grid, "configs": grid["configs"] + [c for c in new if config_key(c) not in have],
            "published": {**refs, "task": task, "configs": [config_key(c) for c in new]}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--task", required=True, choices=("gsm8k", "mbpp", "humaneval"), help="the test task of the sweep")
    ap.add_argument("--settings", default=str(SETTINGS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: artefacts are append-only, choose a new name")
    grid = add_published(json.loads(Path(a.grid).read_text(encoding="utf-8")),
                         json.loads(Path(a.settings).read_text(encoding="utf-8")), a.task,
                         {"settings_sha256": sha256_file(a.settings), "grid_sha256": sha256_file(a.grid)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(grid, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"[published] {', '.join(grid['published']['configs'])}; {len(grid['configs'])} configurations -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
