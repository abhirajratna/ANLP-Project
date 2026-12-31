#!/usr/bin/env python3
"""The full test sweep's result: C3b against the raw threshold at equal speed.  (deviation 33)

    python scripts/score_t12.py RUN --task-jsonl T.jsonl --out RUN.score.json --per-record RUN.verdicts.jsonl
    python scripts/g3_main_test.py --cell RUN GRID VERDICTS [--cell ...] --out artifacts/c3/g3_main_test.json

One ``--cell`` per model and task: a ``run_t12.py --half all`` directory, the grid it ran (its speed picks
name the settings; rows at a conformal budget are left out) and the verdicts.  The main test needs all of
LLaDA and Dream on GSM8K and MBPP.  HumanEval may be added; it takes part in no test.

A decoder's accuracy at a target speed lies on the straight line in log2(speed) between its neighbouring
settings, extended by at most 10% of the target.  A decoder that cannot reach the target is compared at the
nearest speed it does reach, and that row says so.  Everything is recomputed in each resample of problems.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from c3.data.tasks import load_split  # noqa: E402
from c3.provenance import collect as provenance, sha256_file  # noqa: E402
from c3.stats import boot_pvalue, doc_boot_counts, holm, percentile_ci  # noqa: E402

MODELS = ("llada-8b-instruct", "dream-7b-instruct")
SIZE = {"gsm8k": 1319, "mbpp": 500, "humaneval": 164}
TESTED = ("gsm8k", "mbpp")                    # HumanEval: no fitting data, 164 problems
CELLS = [(m, t) for m in MODELS for t in TESTED]
OURS, MAIN = "c3b", "threshold"
SPEEDS, MAIN_SPEEDS = (2.0, 4.0, 8.0), (4.0, 8.0)
REACH = 0.10                                  # of the target: how far a line may be extended
NARROW = 0.05                                 # a segment whose speeds differ by less is not extended
FINISHED = 0.95                               # of the problems, by every setting


# ------------------------------------------------------------------------------------ reading a cell
def load_cell(run, grid_path, verdicts_path) -> dict:
    """{model, task, docs, settings: {policy: [key, ...]}, nfe, right}: arrays are settings x problems."""
    metas = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(run).glob("t12.shard*.meta.json"))]
    if not metas:
        raise SystemExit(f"{run}: no t12.shard*.meta.json")
    m = metas[0]
    if any(_shardless(x) != _shardless(m) for x in metas):
        raise SystemExit(f"{run}: its shards are of different runs")
    if m["half"] != "all" or m.get("limit") or m.get("doc_ids_file"):
        raise SystemExit(f"{run}: the sweep covers the full test set (--half all, no --limit, no --doc-ids)")
    if m["configs_sha256"] != sha256_file(grid_path):
        raise SystemExit(f"{grid_path} is not the grid {run} decoded")
    model, task = m["model"], m["task"]
    if model not in MODELS or task not in SIZE:
        raise SystemExit(f"{run}: {model} on {task} is not a cell of the sweep")
    settings: dict[str, list[str]] = {}
    grid = json.loads(Path(grid_path).read_text(encoding="utf-8"))
    for key in grid["speed_of_config"]:       # rows at a conformal budget have no speed slot
        settings.setdefault(key.split("[", 1)[0], []).append(key)
    keys = [k for ks in settings.values() for k in ks]
    verdict = {}
    for line in Path(verdicts_path).read_text(encoding="utf-8").splitlines():
        v = json.loads(line)
        k = (v["run_id"], v["config"], int(v["doc_id"]))
        if v["task"] != task or verdict.setdefault(k, bool(v["correct"])) != bool(v["correct"]):
            raise SystemExit(f"{verdicts_path}: another task, or two verdicts for {k}")
    rec = {}
    for p in sorted(Path(run).glob("t12.shard*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["config"] not in keys:
                continue
            k = (r["config"], int(r["doc_id"]))
            if k in rec:
                raise SystemExit(f"{run}: {k} is there twice")
            bad = bool(r.get("error")) or r.get("completion") is None
            v = verdict.get((r["run_id"], *k))
            if v is None and not bad:
                raise SystemExit(f"{verdicts_path}: no verdict for {k}")
            rec[k] = (np.nan if bad else float(r["n_forward"]), bool(v) and not bad)
    docs = sorted({d for _, d in rec})
    lost = [(k, d) for k in keys for d in docs if (k, d) not in rec]
    if len(docs) != SIZE[task] or lost:
        raise SystemExit(f"{run}: {len(docs)} of {SIZE[task]} problems, {len(lost)} records missing, e.g. {lost[:3]}")
    get = lambda i: np.array([[rec[k, d][i] for d in docs] for k in keys], float)
    cell = {"model": model, "task": task, "docs": docs, "keys": keys, "settings": settings, "nfe": get(0),
            "right": get(1), "gen_length": int(m["gen_length"]), "manifest": m.get("manifest"),
            "inputs": {"run": str(run), "run_ids": sorted({x["run_id"] for x in metas}),
                       "grid": {"path": str(grid_path), "sha256": sha256_file(grid_path)},
                       "verdicts": {"path": str(verdicts_path), "sha256": sha256_file(verdicts_path)},
                       "calibrator_sha256_by_kind": m.get("calibrator_sha256_by_kind"),
                       "task_jsonl_sha256": m.get("task_jsonl_sha256")}}
    done = np.isfinite(cell["nfe"]).all(0)
    if done.mean() < FINISHED:
        raise SystemExit(f"{run}: every setting finished only {int(done.sum())} of {len(docs)} problems; failures: "
                         f"{ {k: int(n) for k, n in zip(keys, np.isnan(cell['nfe']).sum(1)) if n} }")
    return cell


def _shardless(meta: dict) -> tuple:
    return tuple(json.dumps(meta.get(f), sort_keys=True) for f in (
        "model", "model_revision", "precision", "task", "task_jsonl_sha256", "half", "gen_length", "block_length",
        "prompt", "configs_sha256", "calibrator_sha256_by_kind", "osdt_schedule_sha256"))


# --------------------------------------------------------------------------- accuracy at an exact speed
def curves(cell: dict, counts: np.ndarray, where: np.ndarray) -> dict:
    """{policy: (speed, accuracy)}, each draws x settings, row 0 the data itself.  ``where``: the slice."""
    w = np.vstack([np.ones(int(where.sum())), counts]).astype(np.float64)
    nfe, right = cell["nfe"][:, where], cell["right"][:, where]
    done = np.isfinite(cell["nfe"]).all(0)[where]
    n_done = w[:, done].sum(1)[:, None]
    speed = cell["gen_length"] * n_done / (w[:, done] @ nfe[:, done].T)
    acc = (w @ right.T) / w.sum(1)[:, None]
    at = {k: i for i, k in enumerate(cell["keys"])}
    return {p: (speed[:, [at[k] for k in ks]], acc[:, [at[k] for k in ks]]) for p, ks in cell["settings"].items()}


def reachable(speeds: np.ndarray, target: float) -> float:
    """``target``, or the nearest speed the decoder reaches when its line may not be extended that far."""
    s = np.sort(speeds)
    lo, hi = s[0], s[-1]
    if lo <= target <= hi or np.isclose(target, lo) or np.isclose(target, hi):
        return float(target)
    end, near = (lo, s[:2]) if target < lo else (hi, s[-2:])
    ok = abs(end - target) <= REACH * target and near[-1] / near[0] >= 1 + NARROW
    return float(target if ok else end)


def read_at(speed: np.ndarray, acc: np.ndarray, target: float) -> np.ndarray:
    """Accuracy at ``target`` in every draw: linear in log2(speed), on the segment that holds the target or
    the end segment nearest to it."""
    order = np.argsort(speed, axis=1, kind="stable")
    x, y = np.log2(np.take_along_axis(speed, order, 1)), np.take_along_axis(acc, order, 1)
    t = np.log2(target)
    j = np.clip((x < t).sum(1), 1, x.shape[1] - 1)[:, None]
    x0, x1 = np.take_along_axis(x, j - 1, 1)[:, 0], np.take_along_axis(x, j, 1)[:, 0]
    y0, y1 = np.take_along_axis(y, j - 1, 1)[:, 0], np.take_along_axis(y, j, 1)[:, 0]
    gap = np.where(x1 > x0, x1 - x0, 1.0)
    return np.where(x1 > x0, y0 + (y1 - y0) * (t - x0) / gap, (y0 + y1) / 2)


def estimate(draws: np.ndarray) -> dict:
    return {"value": float(draws[0]), "ci": list(percentile_ci(draws[1:]))}


# --------------------------------------------------------------------------------------- the analysis
def plan(cell: dict) -> dict:
    """{(baseline, target): speed at which it is compared with C3b, or None}, from the full data; the slices
    use the same speeds."""
    one = curves(cell, np.empty((0, len(cell["docs"]))), np.ones(len(cell["docs"]), bool))
    mine = one[OURS][0][0]
    out = {}
    for p in (q for q in one if q != OURS):
        for t in SPEEDS:
            u = reachable(one[p][0][0], t)
            out[p, t] = u if reachable(mine, u) == u else None
    return out


def analyse_cell(cell: dict, counts: np.ndarray, where: np.ndarray, at: dict) -> tuple[dict, np.ndarray | None]:
    """(report, draws of C3b - threshold averaged over the main speeds); None if none can be compared."""
    c = curves(cell, counts, where)
    table = {p: [{"config": k, "tokens_per_step": float(s[0, i]), "accuracy": estimate(a[:, i])}
                 for i, k in enumerate(cell["settings"][p])] for p, (s, a) in c.items()}
    against, main = {p: {} for p in c if p != OURS}, []
    for (p, t), u in at.items():
        row = {"speed": u, "at_target": u == t}
        if u is not None:
            mine, theirs = read_at(*c[OURS], u), read_at(*c[p], u)
            row.update(c3b=estimate(mine), baseline=estimate(theirs), difference=estimate(mine - theirs))
            if p != MAIN and u != t:          # the threshold beside a baseline that misses the target
                s = c[MAIN][0][0]
                row["threshold"] = estimate(read_at(*c[MAIN], u)) if reachable(s, u) == u else None
            if p == MAIN and u == t and t in MAIN_SPEEDS:
                main.append((t, mine - theirs))
        against[p][f"{t:g}"] = row
    rows = [against[p][f"{t:g}"] for p in against for t in MAIN_SPEEDS]
    draws = np.mean([d for _, d in main], axis=0) if main else None
    return {"n": int(where.sum()), "n_failed": {k: int(np.isnan(cell["nfe"][i, where]).sum())
                                                for i, k in enumerate(cell["keys"])},
            "settings": table, "c3b_minus": against,
            "beats_every_baseline": all("difference" in r and r["difference"]["ci"][0] > 0 for r in rows),
            "main_speeds_used": [t for t, _ in main],
            "c3b_minus_threshold": estimate(draws) if draws is not None else None}, draws


def verdict(full: dict, slice1: float) -> str:
    lo, hi = full["ci"]
    if lo > 0:
        return "C3b is better" if slice1 > 0 else "no claim: split == 1 has the other sign"
    return "C3b is worse" if hi < 0 else "no difference detected"


def analyse(cells: list[dict], splits: dict, n_boot: int = 10_000) -> dict:
    """``splits``: {task: {doc_id: half}} for GSM8K and MBPP."""
    have = [(c["model"], c["task"]) for c in cells]
    if len(set(have)) != len(have) or not set(CELLS) <= set(have):
        raise SystemExit(f"the main test needs each of {CELLS} once; given {have}")
    out, draws = {}, {}
    masks, counts = {}, {}
    for c in cells:
        t = c["task"]
        name = f"{c['model']}/{t}"
        slices = {"full": np.ones(len(c["docs"]), bool)}
        if t in TESTED:
            slices["split1"] = np.array([splits[t][d] == 1 for d in c["docs"]])
        out[name] = {}
        at = plan(c)
        for s, where in slices.items():
            if (t, s) not in counts:          # the same resamples for both models and every decoder
                masks[t, s] = c["docs"]
                counts[t, s] = doc_boot_counts(int(where.sum()), n_boot, label=f"g3-main-{t}-{s}")
            elif masks[t, s] != c["docs"]:
                raise SystemExit(f"{t}: the two models were run on different problems")
            r, d = analyse_cell(c, counts[t, s], where, at)
            out[name][s] = r
            if t in TESTED:
                if d is None:
                    raise SystemExit(f"{name}: C3b and the threshold share neither 4 nor 8 tokens per step")
                draws[name, s] = d
        out[name]["inputs"] = c["inputs"]
    names = [f"{m}/{t}" for m, t in CELLS]
    main = {s: estimate(np.mean([draws[n, s] for n in names], axis=0)) for s in ("full", "split1")}
    tested = main["full"]["ci"][0] > 0 or main["full"]["ci"][1] < 0
    p = [boot_pvalue(draws[n, "full"][1:]) for n in names]
    adj, reject = holm(p)
    claims = {}
    for i, n in enumerate(names):
        full, one = (out[n][s]["c3b_minus_threshold"] for s in ("full", "split1"))
        claims[n] = {"difference": full, "split1": one, "p": p[i], "p_holm": float(adj[i])}
        if not tested:
            claims[n]["verdict"] = "not tested: the main interval holds 0"
        elif not reject[i]:
            claims[n]["verdict"] = "no difference detected"
        elif full["value"] < 0:
            claims[n]["verdict"] = "C3b is worse"
        else:
            claims[n]["verdict"] = ("C3b is better" if one["value"] > 0 else "no claim: split == 1 has the other sign")
    return {"what": "C3b minus the raw threshold, accuracy at equal speed (deviation 33)",
            "main": {**main["full"], "split1": main["split1"], "speeds": list(MAIN_SPEEDS),
                     "verdict": verdict(main["full"], main["split1"]["value"]),
                     "split1_sign_agrees": main["full"]["value"] * main["split1"]["value"] > 0},
            "cells": claims, "detail": out, "n_boot": n_boot}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", nargs=3, action="append", required=True, metavar=("RUN", "GRID", "VERDICTS"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: artefacts are append-only, choose a new name")
    manifests = {t: ROOT / "artifacts" / f"split_manifest_{t}.json" for t in TESTED}
    res = analyse([load_cell(*c) for c in a.cell], {t: load_split(p, t) for t, p in manifests.items()})
    res["manifests"] = {t: sha256_file(p) for t, p in manifests.items()}
    res["provenance"] = provenance()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    show = lambda e: f"{100 * e['value']:+.1f} [{100 * e['ci'][0]:+.1f}, {100 * e['ci'][1]:+.1f}]"
    print(f"[g3] main: {show(res['main'])} points, split == 1 {show(res['main']['split1'])}: {res['main']['verdict']}")
    for n, c in res["cells"].items():
        print(f"[g3] {n}: {show(c['difference'])}, split == 1 {show(c['split1'])}, Holm p {c['p_holm']:.4f}: {c['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
