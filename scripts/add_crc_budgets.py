#!/usr/bin/env python3
"""Add C3b's conformal budgets to a sweep grid.  (deviations 28 and 30)

    python scripts/add_crc_budgets.py --grid prereg/t12_grid_gsm8k-train.json \\
        --transfer artifacts/c3/g3_budget_transfer_gsm8k.json --out prereg/g3_grid_gsm8k-train.json

``pick_knobs.py`` sets beta to match a speed, and such a row carries no guarantee.  This adds
one configuration of the grid's C3b version per budget (or cutoff) that ``c3b_budget_transfer.py`` left standing, and records
under ``crc_budgets`` what each may claim: every alpha asked for is listed, also those left
without a budget.  A table row may cite an alpha only through :func:`claim`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from c3.crc import cutoff
from c3.data.tasks import base_task
from c3.provenance import sha256_file
from pick_knobs import C3B, config_key
from run_t12 import CALIBRATOR_KIND

KIND = CALIBRATOR_KIND["c3b"]
SPLIT1, CONDITIONAL = "split == 1 only", "conditional on train and test problems being exchangeable"


def add_budgets(grid: dict, transfer: dict, transfer_ref: dict) -> dict:
    """``grid`` with the budgets of ``transfer``; both must rest on one C3b calibrator."""
    task = base_task(grid.get("task") or "")
    if not str(grid.get("task")).endswith("-train") or transfer.get("task") != task:
        raise SystemExit(f"the grid is for {grid.get('task')}, the budgets for {transfer.get('task')}; "
                         f"this wants a grid set on the train split of the budgets' task")
    if "crc_budgets" in grid:
        raise SystemExit("the grid already has conformal budgets")
    policy = transfer.get("policy", "c3b")
    others = {c["policy"] for c in grid["configs"]} & set(C3B) - {policy}
    if others:
        raise SystemExit(f"the grid has C3b as {sorted(others)}, the budgets are for {policy}")
    want = ((grid.get("calibration") or {}).get("calibrator_sha256_by_kind") or {}).get(CALIBRATOR_KIND[policy])
    got = transfer["inputs"]["fit"]["sha256"]
    if want != got:
        raise SystemExit(f"the grid's C3b calibrator is {want}, the budgets are of {got}")
    adj = float(transfer.get("adj", 0.0))
    theirs = {float(c.get("adj", 0.0)) for c in grid["configs"] if c["policy"] == "c3b"}
    if theirs - {adj}:
        raise SystemExit(f"the grid's C3b has neighbour cost {sorted(theirs)}, the budgets {adj:g}: "
                         f"another rule (c3b_adj_budget.py, then c3b_budget_transfer.py --budgets)")
    configs, budgets = list(grid["configs"]), []
    have = {config_key(c) for c in configs}
    for r in transfer["levels"]:
        key = None
        if r["beta"] is not None:
            if r["guarantee"] not in (SPLIT1, CONDITIONAL):
                raise SystemExit(f"alpha {r['alpha']}: unknown guarantee {r['guarantee']!r}")
            cfg = ({"policy": "c3b", "beta": float(r["beta"]), **({"adj": adj} if adj else {})} if policy == "c3b" else
                   {"policy": policy, "tau": cutoff(float(r["beta"]))})
            key = config_key(cfg)
            if key not in have:             # two alphas may share a budget
                configs.append(cfg)
                have.add(key)
        budgets.append({"alpha": r["alpha"], "beta": r["beta"], "config_key": key,
                        "decision": r["decision"], "guarantee": r["guarantee"]})
    return {**grid, "configs": configs,
            "crc_budgets": {"task": task, "transfer": transfer_ref, "levels": budgets}}


def claim(grid: dict, key: str, run_task: str, half: str) -> list[dict]:
    """The alphas a row of configuration ``key`` may cite, with the scope of each guarantee.

    ``half`` is the slice the row reports: ``all`` or ``report`` (``split == 1``).  Empty for a
    budget set to match a speed, for another task (HumanEval runs MBPP's budgets without a
    guarantee), for the fit half, and for a recalibrated budget on the full test set."""
    if half not in ("all", "report", "fit"):
        raise ValueError(f"unknown half {half!r}")
    b = grid.get("crc_budgets") or {}
    if half == "fit" or b.get("task") != run_task:
        return []
    return [{"alpha": r["alpha"], "guarantee": r["guarantee"]} for r in b["levels"]
            if r["config_key"] == key and (r["guarantee"] == CONDITIONAL
                                           or (r["guarantee"] == SPLIT1 and half == "report"))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--transfer", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: artefacts are append-only, choose a new name")
    grid = add_budgets(json.loads(Path(a.grid).read_text(encoding="utf-8")),
                       json.loads(Path(a.transfer).read_text(encoding="utf-8")),
                       {"path": a.transfer, "sha256": sha256_file(a.transfer),
                        "grid_sha256": sha256_file(a.grid)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(grid, indent=1) + "\n", encoding="utf-8", newline="\n")
    for r in grid["crc_budgets"]["levels"]:
        print(f"[crc] alpha {r['alpha']:g}: {r['config_key'] or 'no budget'} ({r['decision']})")
    print(f"[crc] {len(grid['configs'])} configurations -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
