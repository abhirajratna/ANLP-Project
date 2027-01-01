#!/usr/bin/env python3
"""The full test sweep's result: C3b against the raw threshold at equal speed.  (deviation 33)

    python scripts/score_t12.py RUN --task-jsonl T.jsonl --out RUN.score.json --per-record RUN.verdicts.jsonl
    python scripts/g3_main_test.py --cell RUN GRID VERDICTS [--cell ...] --out artifacts/c3/g3_main_test.json

    python scripts/g3_main_test.py --speeds RUN GRID        # before anything is scored: are 4 and 8 reached?
    python scripts/g3_main_test.py --speeds RUN GRID --extra-grid EXTRA.json    # if not: the one more setting

Decode EXTRA.json with the same flags as the sweep (``--calibrator``, ``--osdt-schedule`` and the rest, also if it
holds only the threshold), into a directory of its own, and add ``--extra RUN2 EXTRA.json VERDICTS2``.

One ``--cell`` per model and task: a ``run_t12.py --half all`` directory, the grid it ran (its speed slots
name the settings; rows at a conformal budget have none) and the verdicts.  The main test needs all of
LLaDA and Dream on GSM8K and MBPP; without one of them (``--without``) nothing is claimed.  HumanEval may be
added; it takes part in no test.

A decoder's accuracy at a target speed lies on the straight line in log2(speed) between its neighbouring
settings, extended by at most 10% of the target.  A baseline that cannot reach the target is taken at its end
setting, and C3b is read at that setting's speed.  Everything is recomputed in each resample of problems.

C3b's settings at a conformal budget are reported by themselves (``at_budget``): speed, accuracy and the threshold's
accuracy at that speed.  They enter no line, no other speed and no verdict.  So are the settings that KLASS's and
Fast-dLLM's authors use (``published``, deviation 38), with both C3b's and the threshold's accuracy at their speed.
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
import add_crc_budgets as B  # noqa: E402
import pick_knobs as K  # noqa: E402
from run_t12 import IDENTITY  # noqa: E402

MODELS = ("llada-8b-instruct", "dream-7b-instruct")
SIZE = {"gsm8k": 1319, "mbpp": 500, "humaneval": 164}
TESTED = ("gsm8k", "mbpp")                    # HumanEval: no fitting data, 164 problems
CELLS = [(m, t) for m in MODELS for t in TESTED]
OURS, MAIN = "c3b", "threshold"               # "c3b": whichever version of it the grids hold (deviations 32, 35)
BASELINES = ("threshold", "topk_conf", "margin", "entropy_bounded", "klass", "pc_sampler", "osdt", "c3a")
N_SETTINGS = 4                                # of C3b and of the threshold, before the one more
SPEEDS, MAIN_SPEEDS = (2.0, 4.0, 8.0), (4.0, 8.0)
REACH = 0.10                                  # of the target: how far a line may be extended
NARROW = 0.05                                 # a segment whose speeds differ by less is not extended
FINISHED = 0.95                               # of the problems, by every setting
SEED = 20261231


# ------------------------------------------------------------------------------------ reading a cell
def passes_after_end(r: dict) -> float:
    """How many forward passes of a record commit only tokens after the first end-of-text token."""
    if r.get("stop_index") is None:
        return 0.0
    first: dict[int, int] = {}                # pass -> its leftmost token
    for i, step in enumerate(r["commit_step"]):
        first.setdefault(step, i)
    return float(sum(i > r["stop_index"] for i in first.values()))


def load_cell(run, grid_path, verdicts_path=None) -> dict:
    """{model, task, docs, settings: {policy: [key, ...]}, nfe, right}: arrays are settings x problems.
    Without verdicts (speeds only), ``right`` is NaN.  ``apart`` has the rows at a conformal budget and the published
    settings."""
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
    for key in grid["speed_of_config"]:       # the rows set apart have no speed slot
        settings.setdefault(family(key.split("[", 1)[0]), []).append(key)
    version = sorted({c["policy"] for c in grid["configs"]} & set(K.C3B))
    if len(version) > 1:
        raise SystemExit(f"{grid_path} holds C3b as {version}; the sweep runs one version")
    keys = [k for ks in settings.values() for k in ks]
    levels = (grid.get("crc_budgets") or {}).get("levels", [])
    published = grid.get("published") or {"task": task, "configs": []}
    if published["task"] != task:
        raise SystemExit(f"{grid_path} has the published settings for {published['task']}, {run} decoded {task}")
    more = sorted(({r["config_key"] for r in levels if r["config_key"]} | set(published["configs"])) - set(keys))
    left = sorted({K.config_key(c) for c in grid["configs"]} - set(keys + more))
    if left:
        raise SystemExit(f"{grid_path}: {left} have no speed slot, no conformal budget and are not published, so no table would show them")
    verdict = {}
    for line in Path(verdicts_path).read_text(encoding="utf-8").splitlines() if verdicts_path else ():
        v = json.loads(line)
        k = (v["run_id"], v["config"], int(v["doc_id"]))
        if v["task"] != task or verdict.setdefault(k, bool(v["correct"])) != bool(v["correct"]):
            raise SystemExit(f"{verdicts_path}: another task, or two verdicts for {k}")
    rec = {}
    for p in sorted(Path(run).glob("t12.shard*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["config"] not in keys + more:
                continue
            k = (r["config"], int(r["doc_id"]))
            if k in rec:
                raise SystemExit(f"{run}: {k} is there twice")
            bad = bool(r.get("error")) or r.get("completion") is None
            v = verdict.get((r["run_id"], *k))
            if v is None and not bad and verdicts_path:
                raise SystemExit(f"{verdicts_path}: no verdict for {k}")
            rec[k] = (np.nan if bad else float(r["n_forward"]), (bool(v) and not bad) if verdicts_path else np.nan,
                      np.nan if bad else float(r.get("seconds") or np.nan), np.nan if bad else passes_after_end(r))
    docs = sorted({d for _, d in rec})
    lost = [(k, d) for k in keys + more for d in docs if (k, d) not in rec]
    if len(docs) != SIZE[task] or lost:
        raise SystemExit(f"{run}: {len(docs)} of {SIZE[task]} problems, {len(lost)} records missing, e.g. {lost[:3]}")
    if any(s.get("workers", 1) > 1 for x in metas for s in x["starts"]):        # their times overlap: no decoder's own
        rec = {k: (*v[:2], np.nan, v[3]) for k, v in rec.items()}
    get = lambda i, of=keys: np.array([[rec[k, d][i] for d in docs] for k in of], float).reshape(len(of), len(docs))
    apart = {"keys": more, "nfe": get(0, more), "right": get(1, more), "after_end": get(3, more),
             "published": published["configs"],
             "levels": [{"alpha": r["alpha"], "config": r["config_key"],
                         "guarantee": {s: next((x["guarantee"] for x in B.claim(grid, r["config_key"], task, half)
                                                if r["config_key"] and x["alpha"] == r["alpha"]), None)
                                       for s, half in (("full", "all"), ("split1", "report"))}} for r in levels]}
    cell = {"model": model, "task": task, "docs": docs, "keys": keys, "settings": settings, "nfe": get(0),
            "seconds": get(2), "after_end": get(3), "apart": apart, "version": version[0] if version else None,
            "identity": _shardless(m), "extends": grid.get("extends"),
            "configs": {K.config_key(c): c for c in grid["configs"] if K.config_key(c) in keys},
            "right": get(1), "gen_length": int(m["gen_length"]), "manifest": m.get("manifest"),
            "inputs": {"run": str(run), "run_ids": sorted({x["run_id"] for x in metas}),
                       "grid": {"path": str(grid_path), "sha256": sha256_file(grid_path)},
                       "verdicts": {"path": str(verdicts_path), "sha256": sha256_file(verdicts_path)} if verdicts_path else None,
                       "calibrator_sha256_by_kind": m.get("calibrator_sha256_by_kind"),
                       "task_jsonl_sha256": m.get("task_jsonl_sha256")}}
    check_finished(cell)
    return cell


def family(policy: str) -> str:
    return "c3b" if policy in K.C3B else policy


def _shardless(meta: dict) -> dict:
    return {f: meta.get(f) for f in IDENTITY if f not in ("shard", "num_shards")}


def extra_grid(cell: dict, grid_path) -> dict | None:
    """The grid of the one more setting that C3b or the threshold gets for a target it misses; None if neither
    does.  Set from speed alone: extrapolated in the coordinates of ``pick_knobs.py``."""
    one = curves(cell, np.empty((0, len(cell["docs"]))), np.ones(len(cell["docs"]), bool))
    new = []
    for p in (OURS, MAIN):
        v = one[p][0][0]
        miss = [t for t in MAIN_SPEEDS if not reaches(v, t)]
        if not miss:
            continue
        slow = v.max() < miss[-1]
        aim = K.EXTRA_TARGET if slow else min(K.TARGETS)
        order = np.argsort(-v if slow else v)           # from the setting nearest the target
        i = order[0]
        far = [j for j in order if max(v[i], v[j]) / min(v[i], v[j]) >= 1 + NARROW]
        if not far:
            raise SystemExit(f"{p}: all its settings run at one speed, {v[i]:.2f}; no knob can be set from them")
        ci, cj = (cell["configs"][cell["settings"][p][k]] for k in (i, far[0]))
        w = np.log(aim / v[i]) / np.log(v[far[0]] / v[i])
        q = ci["policy"]                                # C3b's version
        x = tuple(a + w * (b - a) for a, b in zip(K._coords(q, ci), K._coords(q, cj)))
        cfg = {"policy": q, **K._build(q, x, ci)}
        if K.config_key(cfg) in cell["keys"]:
            raise SystemExit(f"{p}: the new setting {K.config_key(cfg)} is one it already has")
        new.append(cfg)
    if not new:
        return None
    grid = json.loads(Path(grid_path).read_text(encoding="utf-8"))
    return {"what": "Deviation 33: one more setting for a decoder that misses a target in this cell, from speed alone",
            "task": grid.get("task"), "calibration": grid.get("calibration"), "extends": sha256_file(grid_path),
            "cell": [cell["model"], cell["task"]], "configs": new, "picks": [],
            "speed_of_config": {K.config_key(c): N_SETTINGS + 1 for c in new}}


def join(cell: dict, extra: dict) -> dict:
    """``cell`` with the settings of its extra run, which must differ from it in the grid only.

    ``pc_sampler_variant`` follows from the grid: "full" only if PC-Sampler is in it, which an extra run never has."""
    same = {k: v for k, v in cell["identity"].items() if k not in ("configs_sha256", "pc_sampler_variant")}
    diff = [k for k, v in same.items() if extra["identity"].get(k) != v]
    if extra.get("version") not in (None, cell.get("version")):
        diff.append("version of C3b")
    if extra["extends"] != cell["identity"]["configs_sha256"] or diff or extra["docs"] != cell["docs"]:
        raise SystemExit(f"the extra run is not one of {cell['model']} on {cell['task']} (differs in {diff or 'the grid it extends'})")
    if cell.get("extra"):
        raise SystemExit(f"{cell['model']} on {cell['task']}: a second extra run; the rule allows one")
    if set(extra["settings"]) - {OURS, MAIN} or any(len(v) != 1 for v in extra["settings"].values()):
        raise SystemExit("an extra run holds one setting of C3b, of the threshold, or of each")
    out = {**cell, "settings": {p: v + extra["settings"].get(p, []) for p, v in cell["settings"].items()},
           "keys": cell["keys"] + extra["keys"], "configs": {**cell["configs"], **extra["configs"]},
           "nfe": np.vstack([cell["nfe"], extra["nfe"]]), "right": np.vstack([cell["right"], extra["right"]]),
           "seconds": np.vstack([cell["seconds"], extra["seconds"]]),
           "after_end": np.vstack([cell["after_end"], extra["after_end"]]),
           "extra": extra["keys"], "inputs": {**cell["inputs"], "extra": extra["inputs"]}}
    check_finished(out)
    return out


def check_finished(cell: dict) -> None:
    done = np.isfinite(cell["nfe"]).all(0)
    if done.mean() < FINISHED:
        raise SystemExit(f"{cell['model']} on {cell['task']}: every setting finished only {int(done.sum())} of {done.size} "
                         f"problems; failures: { {k: int(n) for k, n in zip(cell['keys'], np.isnan(cell['nfe']).sum(1)) if n} }")


# --------------------------------------------------------------------------- accuracy at an exact speed
def _weights(cell: dict, counts: np.ndarray, where: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(draws x problems of the slice, row 0 the data itself; which of these problems every setting finished)."""
    return (np.vstack([np.ones(int(where.sum())), counts]).astype(np.float64), np.isfinite(cell["nfe"]).all(0)[where])


def curves(cell: dict, counts: np.ndarray, where: np.ndarray) -> dict:
    """{policy: (speed, accuracy)}, each draws x settings, row 0 the data itself.  ``where``: the slice."""
    w, done = _weights(cell, counts, where)
    nfe, right = cell["nfe"][:, where], cell["right"][:, where]
    n_done = w[:, done].sum(1)[:, None]
    speed = cell["gen_length"] * n_done / (w[:, done] @ nfe[:, done].T)
    acc = (w @ right.T) / w.sum(1)[:, None]
    at = {k: i for i, k in enumerate(cell["keys"])}
    return {p: (speed[:, [at[k] for k in ks]], acc[:, [at[k] for k in ks]]) for p, ks in cell["settings"].items()}


def reaches(speeds: np.ndarray, target: float) -> bool:
    """Does the line through settings of these speeds give ``target``, extended no further than allowed?"""
    s = np.sort(speeds)
    lo, hi = s[0], s[-1]
    if lo <= target <= hi or np.isclose(target, lo) or np.isclose(target, hi):
        return True
    end, near = (lo, s[:2]) if target < lo else (hi, s[-2:])
    return bool(abs(end - target) <= REACH * target and near[-1] / near[0] >= 1 + NARROW)


def read_at(speed: np.ndarray, acc: np.ndarray, target) -> np.ndarray:
    """Accuracy at ``target`` (one speed, or one per draw): linear in log2(speed), on the segment that holds the
    target or the end segment nearest to it."""
    order = np.argsort(speed, axis=1, kind="stable")
    x, y = np.log2(np.take_along_axis(speed, order, 1)), np.take_along_axis(acc, order, 1)
    if x.shape[1] == 1:                       # one setting: only ever asked at its own speed
        return y[:, 0]
    t = np.broadcast_to(np.log2(target), len(x))
    j = np.clip((x < t[:, None]).sum(1), 1, x.shape[1] - 1)[:, None]
    x0, x1 = np.take_along_axis(x, j - 1, 1)[:, 0], np.take_along_axis(x, j, 1)[:, 0]
    y0, y1 = np.take_along_axis(y, j - 1, 1)[:, 0], np.take_along_axis(y, j, 1)[:, 0]
    gap = np.where(x1 > x0, x1 - x0, 1.0)
    return np.where(x1 > x0, y0 + (y1 - y0) * (t - x0) / gap, (y0 + y1) / 2)


def estimate(draws: np.ndarray) -> dict:
    return {"value": float(draws[0]), "ci": list(percentile_ci(draws[1:])), "ci90": list(percentile_ci(draws[1:], .10))}


# --------------------------------------------------------------------------------------- the analysis
def plan(cell: dict) -> dict:
    """{(baseline, target): None, ("target", speed) or ("end", index of its end setting)}, from the full data;
    kept in every resample and slice.  None: no speed at which C3b can be read too, or the threshold misses."""
    one = curves(cell, np.empty((0, len(cell["docs"]))), np.ones(len(cell["docs"]), bool))
    mine, out = one[OURS][0][0], {}
    for p in (q for q in one if q != OURS):
        v = one[p][0][0]
        for t in SPEEDS:
            i = int(np.argmin(abs(np.log(v / t))))
            if reaches(v, t):
                out[p, t] = ("target", t) if reaches(mine, t) else None
            else:
                out[p, t] = ("end", i) if p != MAIN and reaches(mine, v[i]) else None
    return out


def ms_per_pass(cell: dict, where: np.ndarray) -> list:
    """Wall-clock milliseconds per forward pass of every setting, over the problems that all of them finished; None
    if a time is missing.  A shard decodes a problem with every setting on one machine, so the settings compare."""
    use = where & np.isfinite(cell["nfe"]).all(0)
    t, n = cell["seconds"][:, use].sum(1), cell["nfe"][:, use].sum(1)
    return [float(1000 * a / b) if np.isfinite(a) else None for a, b in zip(t, n)]


def share_after_end(cell: dict, where: np.ndarray) -> list:
    """The share of its forward passes that every setting spends after the end of the answer, over the problems that all
    of them finished (deviation 37).  Tokens per step count that padding: a cutoff fills it a block per pass, top-k does not."""
    use = where & np.isfinite(cell["nfe"]).all(0)
    return [float(x) for x in cell["after_end"][:, use].sum(1) / cell["nfe"][:, use].sum(1)]


def end_draws(cell: dict, counts: np.ndarray, where: np.ndarray, policy: str) -> np.ndarray:
    """``share_after_end`` of a decoder's settings in every resample: draws x settings, as in ``curves``."""
    w, done = _weights(cell, counts, where)
    i = [cell["keys"].index(k) for k in cell["settings"][policy]]
    end, nfe = (cell[f][i][:, where][:, done] for f in ("after_end", "nfe"))
    return (w[:, done] @ end.T) / (w[:, done] @ nfe.T)


def rows_apart(cell: dict, counts: np.ndarray, where: np.ndarray, part: str) -> dict:
    """``at_budget``, one row per alpha, and ``published``, one per setting of deviation 38.  Speeds are over the problems
    that every setting finished, these rows included, so the lines are read on the same problems.  None: the line of
    C3b or of the threshold does not reach the row's speed, or the row is a threshold itself."""
    b = cell.get("apart") or {"levels": [], "published": []}
    used = sorted({r["config"] for r in b["levels"] if r["config"]} | set(b["published"]))
    if used:
        both = {**cell, "keys": cell["keys"] + b["keys"], "nfe": np.vstack([cell["nfe"], b["nfe"]]),
                "right": np.vstack([cell["right"], b["right"]]), "after_end": np.vstack([cell["after_end"], b["after_end"]]),
                "settings": {"apart": used, **{p: cell["settings"][p] for p in (OURS, MAIN)}}}
        c = curves(both, counts, where)
        full = curves(both, np.empty((0, len(where))), np.ones(len(where), bool))
        end = dict(zip(both["keys"], share_after_end(both, where)))

    def row(key: str, *lines: str) -> dict:
        i = used.index(key)
        speed, acc = (x[:, i] for x in c["apart"])
        there = {p: reaches(full[p][0][0], full["apart"][0][0, i]) for p in lines if p != key.split("[", 1)[0]}
        return {"tokens_per_step": float(speed[0]), "after_end": end[key], "accuracy": estimate(acc),
                **{p: estimate(read_at(*c[p], speed)) if there.get(p) else None for p in lines},
                "n_failed": int(np.isnan(both["nfe"][both["keys"].index(key), where]).sum())}

    return {"at_budget": [{"alpha": r["alpha"], "config": r["config"], "guarantee": r["guarantee"].get(part),
                           **(row(r["config"], MAIN) if r["config"] else {})} for r in b["levels"]],
            "published": [{"config": k, **row(k, OURS, MAIN)} for k in b["published"]]}


def analyse_cell(cell: dict, counts: np.ndarray, where: np.ndarray, at: dict) -> tuple[dict, np.ndarray | None]:
    """(report, draws of C3b - threshold averaged over the main speeds); None if none can be compared."""
    c = curves(cell, counts, where)
    ms, end = (dict(zip(cell["keys"], f(cell, where))) for f in (ms_per_pass, share_after_end))
    table = {p: [{"config": k, "tokens_per_step": float(s[0, i]), "ms_per_pass": ms[k], "after_end": end[k], "accuracy": estimate(a[:, i])}
                 for i, k in enumerate(cell["settings"][p])] for p, (s, a) in c.items()}
    against, main = {p: {} for p in c if p != OURS}, {}
    for (p, t), how in at.items():
        row = {"speed": None, "at_target": how is not None and how[0] == "target"}
        if how is not None:
            speed, acc = c[p]
            u = t if row["at_target"] else speed[:, how[1]]
            theirs = read_at(speed, acc, t) if row["at_target"] else acc[:, how[1]]
            mine = read_at(*c[OURS], u)
            row.update(speed=float(np.ravel(u)[0]), c3b=estimate(mine), baseline=estimate(theirs),
                       difference=estimate(mine - theirs))
            if not row["at_target"]:          # the threshold beside a baseline that misses the target
                ok = reaches(c[MAIN][0][0], row["speed"])
                row["threshold"] = estimate(read_at(*c[MAIN], u)) if ok else None
            if p == MAIN and t in MAIN_SPEEDS:
                main[t] = mine - theirs
                a, b = (read_at(c[q][0], end_draws(cell, counts, where, q), t) for q in (OURS, MAIN))
                row["after_end"] = {"c3b": estimate(a), "baseline": estimate(b), "difference": estimate(a - b)}
        against[p][f"{t:g}"] = row
    draws = np.mean(list(main.values()), axis=0) if main else None
    return {"n": int(where.sum()), "n_failed": {k: int(np.isnan(cell["nfe"][i, where]).sum())
                                                for i, k in enumerate(cell["keys"])},
            "settings": table, "c3b_minus": against, "main_speeds_used": list(main),
            "signs_differ": len({bool(d[0] > 0) for d in main.values()}) > 1,
            "c3b_minus_threshold": estimate(draws) if draws is not None else None}, draws


def verdict(full: dict, one: dict, holm: bool = True) -> str:
    """The sentence the rule allows.  ``holm``: did a cell's test survive Holm?"""
    if full["ci"][0] <= 0 <= full["ci"][1]:
        return "no difference detected"
    if not holm:
        return "no claim: not significant after Holm"
    if full["ci"][1] < 0:
        return WORSE
    return BETTER if one["ci90"][0] > 0 else "gain not established on split == 1"


BETTER, WORSE = "C3b is better", "C3b is worse"


def beats_every(cell: dict) -> bool:
    """All eight baselines are there, and every difference at the main speeds has its 95% interval above 0, and the
    90% one on split 1."""
    return set(BASELINES) <= set(cell["full"]["c3b_minus"]) and all("difference" in r and r["difference"][ci][0] > 0
               for s, ci in (("full", "ci"), ("split1", "ci90"))
               for rows in cell[s]["c3b_minus"].values() for r in (rows[f"{t:g}"] for t in MAIN_SPEEDS))


def analyse(cells: list[dict], splits: dict, n_boot: int = 10_000, without: dict | None = None) -> dict:
    """``splits``: {task: {doc_id: half}} for GSM8K and MBPP.  ``without``: {(model, task): reason} of missing
    cells; then nothing is claimed."""
    have, without = [(c["model"], c["task"]) for c in cells], dict(without or {})
    if len(set(have)) != len(have) or set(CELLS) - set(have) != set(without):
        raise SystemExit(f"the main test needs each of {CELLS} once, or a reason for each missing one (--without); "
                         f"given {have}, without {sorted(without)}")
    versions = {c.get("version") for c in cells} - {None}
    if len(versions) > 1:
        raise SystemExit(f"the cells hold C3b as {sorted(versions)}; the sweep runs one version")
    for c in cells:
        for p in (OURS, MAIN):
            n = len(c["settings"].get(p, ()))
            if n != N_SETTINGS + sum(family(k.split("[", 1)[0]) == p for k in c.get("extra", ())):
                raise SystemExit(f"{c['model']} on {c['task']}: {n} settings of {p}; the rule gives it {N_SETTINGS}")
    out, draws, docs, counts = {}, {}, {}, {}
    for c in cells:
        t, at = c["task"], plan(c)
        name = f"{c['model']}/{t}"
        if docs.setdefault(t, c["docs"]) != c["docs"]:
            raise SystemExit(f"{t}: the two models were run on different problems")
        slices = {"full": np.ones(len(c["docs"]), bool)}
        if t in TESTED:
            slices["split1"] = np.array([splits[t][d] == 1 for d in c["docs"]])
        out[name] = {"inputs": c["inputs"]}
        for s, where in slices.items():
            if (t, s) not in counts:          # the same resamples for both models and every decoder
                counts[t, s] = doc_boot_counts(int(where.sum()), n_boot, SEED, label=f"g3-main-{t}-{s}")
            out[name][s], draws[name, s] = analyse_cell(c, counts[t, s], where, at)
            out[name][s].update(rows_apart(c, counts[t, s], where, s))
        if t in TESTED and draws[name, "full"] is None:
            without[c["model"], t] = "C3b and the threshold share neither 4 nor 8 tokens per step"
    names = [f"{m}/{t}" for m, t in CELLS if (m, t) not in without]
    claims = {n: {"difference": out[n]["full"]["c3b_minus_threshold"], "split1": out[n]["split1"]["c3b_minus_threshold"],
                  "speeds": out[n]["full"]["main_speeds_used"], "signs_differ": out[n]["full"]["signs_differ"],
                  "verdict": "no claim: the main test was not made", "beats_every_baseline": False,
                  "baselines_missing": sorted(set(BASELINES) - set(out[n]["full"]["c3b_minus"]))} for n in names}
    res = {"what": "C3b minus the raw threshold, accuracy at equal speed (deviation 33)", "main": None,
           "without": {f"{m}/{t}": why for (m, t), why in without.items()}, "cells": claims, "detail": out,
           "version": next(iter(versions), None), "n_boot": n_boot, "seed": SEED}
    if without:
        return res
    full, one = (estimate(np.mean([draws[n, s] for n in names], axis=0)) for s in ("full", "split1"))
    res["main"] = {**full, "split1": one, "verdict": verdict(full, one), "speeds": {n: claims[n]["speeds"] for n in names}}
    p = [boot_pvalue(draws[n, "full"][1:]) for n in names]
    adj, reject = holm(p)
    for i, n in enumerate(names):
        k = claims[n]
        k.update(p=p[i], p_holm=float(adj[i]))
        if res["main"]["verdict"] not in (BETTER, WORSE):
            k["verdict"] = "not tested: no main claim"
            continue
        k["verdict"] = verdict(k["difference"], k["split1"], holm=bool(reject[i]))
        k["beats_every_baseline"] = k["verdict"] == BETTER and beats_every(out[n])
    return res


def show_speeds(cell: dict) -> bool:
    """Print each setting's speed and whether C3b and the threshold reach the main speeds.  Reads no verdict."""
    one = curves(cell, np.empty((0, len(cell["docs"]))), np.ones(len(cell["docs"]), bool))
    good = True
    for p, (v, _) in one.items():
        miss = [t for t in MAIN_SPEEDS if not reaches(v[0], t)]
        good &= not (miss and p in (OURS, MAIN))
        print(f"[g3] {cell['model']}/{cell['task']} {p}: {', '.join(f'{x:.2f}' for x in v[0])} tokens per step"
              + (f"; does not reach {miss}" if miss else ""))
    return good


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", nargs=3, action="append", default=[], metavar=("RUN", "GRID", "VERDICTS"))
    ap.add_argument("--without", nargs=3, action="append", default=[], metavar=("MODEL", "TASK", "REASON"),
                    help="a cell that cannot be had; nothing is claimed then")
    ap.add_argument("--speeds", nargs=2, action="append", default=[], metavar=("RUN", "GRID"),
                    help="only print the speeds, before anything is scored; exit 1 if C3b or the threshold misses 4 or 8")
    ap.add_argument("--extra-grid", metavar="OUT", help="with one --speeds: write the one more setting it needs")
    ap.add_argument("--extra", nargs=3, action="append", default=[], metavar=("RUN", "GRID", "VERDICTS"),
                    help="the run of such a grid; it joins its cell")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.speeds:
        if a.cell or a.out:
            raise SystemExit("--speeds goes alone: it is read before anything is scored")
        cells = [load_cell(*x) for x in a.speeds]
        good = all([show_speeds(c) for c in cells])
        if a.extra_grid:
            if len(cells) != 1 or Path(a.extra_grid).exists():
                raise SystemExit("--extra-grid takes one --speeds and a new file name")
            grid = extra_grid(cells[0], a.speeds[0][1])
            if grid:
                Path(a.extra_grid).write_text(json.dumps(grid, indent=1) + "\n", encoding="utf-8", newline="\n")
                print(f"[g3] one more setting: {list(grid['speed_of_config'])} -> {a.extra_grid}")
        return 0 if good else 1
    if not a.cell or not a.out:
        raise SystemExit("give --cell and --out, or --speeds")
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: artefacts are append-only, choose a new name")
    manifests = {t: ROOT / "artifacts" / f"split_manifest_{t}.json" for t in TESTED}
    cells = [load_cell(*c) for c in a.cell]
    for x in (load_cell(*e) for e in a.extra):
        i = [n for n, c in enumerate(cells) if (c["model"], c["task"]) == (x["model"], x["task"])]
        if not i:
            raise SystemExit(f"an extra run of {x['model']} on {x['task']}, which is not among the cells")
        cells[i[0]] = join(cells[i[0]], x)
    res = analyse(cells, {t: load_split(p, t) for t, p in manifests.items()},
                  without={(m, t): why for m, t, why in a.without})
    res["manifests"] = {t: sha256_file(p) for t, p in manifests.items()}
    res["provenance"] = provenance()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
    show = lambda e, ci="ci": f"{100 * e['value']:+.1f} [{100 * e[ci][0]:+.1f}, {100 * e[ci][1]:+.1f}]"
    m = res["main"]
    print(f"[g3] main: {show(m)} points, split == 1 {show(m['split1'], 'ci90')} (90%): {m['verdict']}" if m else
          f"[g3] the main test is not made: {res['without']}")
    for n, c in res["cells"].items():
        at = " and ".join(f"{t:g}" for t in c["speeds"])
        print(f"[g3] {n} at {at}: {show(c['difference'])}, split == 1 {show(c['split1'], 'ci90')} (90%): {c['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
