#!/usr/bin/env python3
"""Pick T12's per-task decoder knobs from fit-half calibration runs.

    python3 -I scripts/pick_knobs.py runs/t12/cal-gsm8k runs/t12/cal-mbpp [--out-dir DIR]

Input: one ``run_t12.py`` output directory per task, run with ``prereg/t12_cal.json`` and
``--half fit`` (``jarvis_t12.sh calibrate`` makes both).  Output, per task, a grid with the
7 decoders x 3 speeds of T12, written as ``DIR/t12_grid_<task>.json`` with ``--out-dir``
(nothing is written without it).  Run T12 once per task with that task's file, e.g.
``GRID=prereg/t12_grid_gsm8k.json bash scripts/jarvis_t12.sh run sweep-gsm8k gsm8k report``.

* Speed of a configuration = ``gen_length * N / sum(n_forward)`` over its N problems, the
  aggregate tokens per forward pass.  It is not the mean of per-problem ratios (those
  differ by ~10% at tau 0.9).  Only problems every configuration of the run finished count.
* topk_conf, margin and pc_sampler are exact: k = 2, 4, 8 tokens per step (block 32).
* threshold, entropy_bounded, klass, c3a, osdt and c3b (with a cutoff: as threshold): the knob is interpolated so that the
  speed is 2, 4 and 8 tokens per step, linearly in log(speed) against logit(tau) /
  logit(alpha) / log(gamma) / (logit(tau), log(eps_kl)) / (logit(kappa), log(eps)) /
  log(beta) along the calibrated path,
  between the first pair
  of neighbouring settings that crosses the target.  The picks are therefore monotone in the
  target.  Knobs follow speed only, never fit-half accuracy.
* A target above the fastest calibrated setting is served by that setting if it is within
  10% of the target.  Otherwise the run is refused (extend the grid by a new PR), except
  KLASS at the top target and OSDT at either end (deviation 33): the nearest setting takes that slot, flagged
  ``unmatched_at_target`` in ``picks`` with the speed it achieved.  Downstream matching
  reads it as '---' at 8.  October's KLASS took two warm-up steps per block and could not reach 8; since 2d2e871 it takes
  one, and prereg/g3_knobs.json goes up to where the rule itself ends, two steps per block (deviation 36).
* ``--extend RUN`` adds a later run's settings to the run of the same model and task, for a decoder whose settings did
  not enclose a target (train splits only, deviation 37).  The problems and every input but the grid must be the same.  The
  code may be newer: the grid names both commits.  The later settings have no ms/forward, since their node may differ.
* If a decoder's slowest setting comes from such a later run and is still above 2, it serves that target, flagged in the
  same way: Dream fills the 256 tokens after a short answer with end-of-text, a block per step at any cutoff.
* Refuses any run whose meta ``half`` is not ``fit``, which has no manifest to check against,
  whose prompt is not the chat prompt, or that holds a record of a report-half problem.

Standalone (standard library only): ``jarvis_t12.sh calibrate`` runs it with ``python -I``.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

TARGETS = (2.0, 4.0, 8.0)
# Deviation 33: on a train split these two get a fourth setting, so that 8 lies between two of them.
CUTS = ("c3b_cut", "c3b_cut_strict")            # C3b with a cutoff, with the plain and with the strict label
C3B = ("c3b",) + CUTS                           # its versions; "c3b" has a budget
EXTRA_TARGET, EXTRA_POLICIES = 10.0, ("threshold",) + C3B
TOLERANCE = 0.10
SHARED = ("task", "model", "model_revision", "precision", "prompt", "gen_length", "block_length",
          "task_jsonl_sha256", "manifest_sha256", "configs_sha256", "calibrator_sha256",
          "calibrator_sha256_by_kind", "c3a_clamp", "osdt_schedule_sha256", "doc_ids_file_sha256")
KNOB_FIELDS = ("policy", "k", "tau", "alpha", "gamma", "eps_kl", "history", "fallback", "lam",
               "kappa", "eps", "beta", "adj")
# Required in every calibration run: the prereg's seven decoders.  ADAPTIVE is the wider
# set whose knob can be interpolated; an optional one is picked only when the run actually
# calibrated it, so adding osdt here does not oblige a frozen prereg grid to carry it.
ADAPTIVE_REQUIRED = ("threshold", "entropy_bounded", "klass", "c3a")
ADAPTIVE = ADAPTIVE_REQUIRED + ("osdt",) + C3B
SPEED_METRIC = ("tokens/step of a configuration = gen_length * N / sum(n_forward) over its N "
                "problems (aggregate, not the mean of per-problem ratios)")
MATCHING = ("for each C3a setting and task, each baseline at its setting whose tokens/step "
            "(speed_metric, same task) is nearest, used only if within +-10% of C3a's, else "
            "'---'; difference = paired accuracy difference (C3a - baseline) on the shared "
            "doc_ids, 95% percentile CI from 2,000 bootstrap resamples of problems.")


class OutOfRange(ValueError):
    """The calibrated settings do not reach a target (and the 10% allowance does not cover it)."""


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def expit(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def config_key(cfg: dict) -> str:
    """The same key as scripts/run_t12.py:config_key (a test keeps them equal)."""
    knobs = ",".join(f"{k}={cfg[k]}" for k in sorted(cfg) if k != "policy")
    return f"{cfg['policy']}[{knobs}]"


def aggregate_speed(records: list[dict], gen_length: int) -> float:
    """Tokens per forward pass over a set of problems: gen_length * N / sum(n_forward)."""
    if not records:
        raise ValueError("no records")
    return gen_length * len(records) / sum(r["n_forward"] for r in records)


# ---- the knob of each adaptive policy -----------------------------------------------------
# axis: larger = more aggressive (faster).  coords: the interpolation coordinates of a setting.
# build: coordinates -> the knob fields written into the grid.

def _sig2(x: float) -> float:
    return float(f"{x:.2g}")


def _osdt_cut(cfg: dict) -> float:
    """OSDT's effective cutoff from its knobs: min(tau, kappa) (1 - eps), with tau <- kappa.

    The schedule's own tau is per block and comes from Phase 1, so the only part a grid
    controls is the cap and the slack; the cap binds wherever the profiled tau exceeds it.
    """
    if not 0.0 < cfg["eps"] < 1.0:
        raise ValueError(f"OSDT eps must be in (0, 1) to be swept in log space, got {cfg['eps']!r}")
    return cfg["kappa"] * (1.0 - cfg["eps"])


def _axis(policy: str, cfg: dict) -> float:
    if policy in CUTS:
        policy = "threshold"                                  # the same knob
    return {"threshold": lambda: -cfg["tau"], "klass": lambda: -cfg["tau"],
            "entropy_bounded": lambda: cfg["gamma"], "c3a": lambda: cfg["alpha"],
            "osdt": lambda: -_osdt_cut(cfg), "c3b": lambda: cfg["beta"]}[policy]()


def _coords(policy: str, cfg: dict) -> tuple:
    if policy == "threshold" or policy in CUTS:
        return (logit(cfg["tau"]),)
    if policy == "c3a":
        return (logit(cfg["alpha"]),)
    if policy == "entropy_bounded":
        return (math.log(cfg["gamma"]),)
    if policy == "c3b":
        # The budget is a a sum of (1 - pi_hat) over the committed prefix, so it is a
        # positive scale, not a probability: log, not logit.  C3b refuses beta <= 0.
        if not cfg["beta"] > 0.0:
            raise ValueError(f"C3b beta must be > 0 to be swept in log space, got {cfg['beta']!r}")
        return (math.log(cfg["beta"]),)
    if policy == "osdt":
        _osdt_cut(cfg)                                                      # validates eps
        return (logit(cfg["kappa"]), math.log(cfg["eps"]))
    return (logit(cfg["tau"]), math.log(cfg["eps_kl"]))                      # klass


def _build(policy: str, x: tuple, template: dict) -> dict:
    if policy == "threshold" or policy in CUTS:
        return {"tau": round(expit(x[0]), 3)}
    if policy == "c3a":
        return {"alpha": round(expit(x[0]), 3)}
    if policy == "entropy_bounded":
        return {"gamma": _sig2(math.exp(x[0]))}
    if policy == "c3b":
        return {"beta": _sig2(math.exp(x[0])), **{k: template[k] for k in ("adj",) if k in template}}
    if policy == "osdt":
        return {"kappa": round(expit(x[0]), 3), "eps": _sig2(math.exp(x[1]))}
    return {"tau": round(expit(x[0]), 3), "eps_kl": _sig2(math.exp(x[1])),
            "history": template["history"], "fallback": template["fallback"]}


def _knobs_of(policy: str, cfg: dict) -> dict:
    keys = {"threshold": ("tau",), **{p: ("tau",) for p in CUTS}, "c3a": ("alpha",), "entropy_bounded": ("gamma",),
            "osdt": ("kappa", "eps"), "c3b": ("beta",),
            "klass": ("tau", "eps_kl", "history", "fallback")}[policy]
    return {**{k: cfg[k] for k in keys},
            **({"adj": cfg["adj"]} if policy == "c3b" and "adj" in cfg else {})}


def pick_for_target(policy: str, points: list[tuple], target: float,
                    tolerance: float = TOLERANCE, slowest_may_serve: bool = False) -> tuple[dict, dict]:
    """The knob of ``policy`` whose speed is ``target``: (knob fields, info).

    ``points``: [(tokens/step, config)] of the calibrated settings of this policy, in any
    order.  Raises OutOfRange when the target is not reached (see the module docstring).
    ``info``: ``unmatched_at_target``, ``achieved_tokens_per_step`` (the speed of the setting
    used when no interpolation happened, else None) and ``bracket`` (the two speeds
    interpolated between, else None).
    """
    pts = sorted(points, key=lambda p: _axis(policy, p[1]))
    ys = [p[0] for p in pts]

    def whole(i, unmatched=False):
        return (_knobs_of(policy, pts[i][1]),
                {"unmatched_at_target": unmatched, "achieved_tokens_per_step": ys[i],
                 "bracket": None})

    j = next((i for i, y in enumerate(ys) if y >= target), None)
    if j is None:                                         # the target is above every setting
        fastest = max(range(len(ys)), key=ys.__getitem__)
        if ys[fastest] >= target * (1 - tolerance):
            return whole(fastest)
        if policy == "osdt" or policy == "klass" and target == max(TARGETS):
            return whole(fastest, unmatched=True)
        raise OutOfRange(f"{policy}: fastest calibrated setting is {ys[fastest]:.2f} tok/step, "
                         f"target {target:g}")
    if j == 0:
        if ys[0] <= target * (1 + tolerance):
            return whole(0)
        if policy == "osdt" or slowest_may_serve and target == min(TARGETS):    # OSDT's eps and kappa only lower its thresholds
            return whole(0, unmatched=True)
        raise OutOfRange(f"{policy}: slowest calibrated setting is {ys[0]:.2f} tok/step, "
                         f"target {target:g}")
    y0, y1 = ys[j - 1], ys[j]                             # y0 < target <= y1
    w = (math.log(target) - math.log(y0)) / (math.log(y1) - math.log(y0))
    x0, x1 = _coords(policy, pts[j - 1][1]), _coords(policy, pts[j][1])
    x = tuple(a + w * (b - a) for a, b in zip(x0, x1))
    return (_build(policy, x, pts[j - 1][1]),
            {"unmatched_at_target": False, "achieved_tokens_per_step": None,
             "bracket": [y0, y1]})


# ---- reading a calibration run --------------------------------------------------------------

def load_run(run_dir) -> tuple[dict, dict[str, list[dict]]]:
    """(meta, records by configuration key) of a fit-half calibration run, or SystemExit."""
    run = str(run_dir)
    metas = sorted(glob.glob(run + "/t12.shard*.meta.json"))
    if not metas:
        sys.exit(f"{run}: no t12.shard*.meta.json")
    meta = json.loads(Path(metas[0]).read_text())
    for m in metas:
        half = json.loads(Path(m).read_text()).get("half")
        if half != "fit":
            sys.exit(f"{run}: meta half={half!r}; the knob calibration uses the fit half only")
    named = {Path(m).name[:-len(".meta.json")] for m in metas}
    lost = sorted(p.name for p in Path(run).glob("t12.shard*.jsonl") if p.stem not in named)
    if lost:
        sys.exit(f"{run}: {lost} have no meta.json, so their run is unknown")
    if (meta.get("prompt") or {}).get("format") != "chat":
        sys.exit(f"{run}: prompt {meta.get('prompt')}; the calibration must use the chat "
                 "prompt of the sweep")
    if not meta.get("manifest"):
        sys.exit(f"{run}: the meta names no split manifest, so the fit half cannot be verified")
    # Shards of one calibration run share everything but their shard number.  Two that differ
    # in a calibrator or an OSDT schedule would otherwise pool into one speed per setting.
    for m in metas[1:]:
        other = json.loads(Path(m).read_text())
        diff = [f for f in SHARED if other.get(f) != meta.get(f)]
        if diff:
            sys.exit(f"{run}: {Path(m).name} differs from {Path(metas[0]).name} in {diff}; "
                     "not shards of one run")
    # c3.data.tasks.load_split, repeated because this script imports nothing: a task and its
    # train split share doc_ids, so the manifest must be this task's own.
    man = Path(meta["manifest"])
    man_meta = man.with_suffix(".meta.json")
    named = json.loads(man_meta.read_text()).get("task") if man_meta.exists() else None
    if named != meta["task"]:
        sys.exit(f"{run}: the manifest is the split of {named or 'an unnamed task'}, the run is "
                 f"{meta['task']}; the fit half cannot be verified")
    split = json.loads(man.read_text())
    by: dict[str, list[dict]] = defaultdict(list)
    for p in sorted(glob.glob(run + "/t12.shard*.jsonl")):
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                                   # a torn last line
            half = split.get(str(r["doc_id"]))
            if half != 0:
                sys.exit(f"{run}: doc {r['doc_id']} is "
                         f"{'report half' if half == 1 else 'not in the manifest'}; "
                         "the knob calibration uses the fit half only")
            if not r.get("error"):
                by[r["config"]].append(r)
    if not by:
        sys.exit(f"{run}: no usable records")
    return meta, by


def extend_run(run, meta: dict, by: dict[str, list[dict]], extra) -> None:
    """Add the settings of ``extra``, a later run of the same cell on the same problems, to ``by``."""
    more_meta, more = load_run(extra)
    diff = [f for f in SHARED if f != "configs_sha256" and more_meta.get(f) != meta.get(f)]
    if diff:
        sys.exit(f"{extra} does not extend {run}: they differ in {diff}")
    twice = sorted(set(by) & set(more))
    if twice:
        sys.exit(f"{extra} repeats settings of {run}: {twice}")
    docs = [{r["doc_id"] for rs in b.values() for r in rs} for b in (by, more)]
    if docs[0] != docs[1]:
        sys.exit(f"{extra} has other problems than {run}: {len(docs[0] ^ docs[1])} are in one only")
    if not meta["task"].endswith("-train"):
        sys.exit(f"{run}: only a knob run on a train split is extended (deviation 37)")
    by.update(more)
    meta["later"] = meta.get("later", []) + [
        {"configs_sha256": more_meta.get("configs_sha256"), "git_commits": commits(more), "settings": sorted(more)}]


def commits(by: dict[str, list[dict]]) -> list[str]:
    return sorted({r["git_commit"] for rs in by.values() for r in rs if r.get("git_commit")})


def measure(by: dict[str, list[dict]], gen_length: int) -> tuple[dict, int]:
    """Per configuration, on the problems every configuration finished:
    {key: {config, n, tokens_per_step, mean_of_ratios, ms_per_forward}}, and that N."""
    common = set.intersection(*[{r["doc_id"] for r in rs} for rs in by.values()])
    if not common:
        sys.exit("no problem was finished by every configuration")
    out = {}
    for key, rs in sorted(by.items()):
        rs = [r for r in rs if r["doc_id"] in common]
        nfe = sum(r["n_forward"] for r in rs)
        out[key] = {"config": {k: rs[0][k] for k in KNOB_FIELDS if k in rs[0]},
                    "n": len(rs), "tokens_per_step": aggregate_speed(rs, gen_length),
                    "mean_of_ratios": sum(r["tokens_per_step"] for r in rs) / len(rs),
                    "ms_per_forward": 1000 * sum(r["seconds"] for r in rs) / nfe}
    return out, len(common)


# ---- the grid of one task --------------------------------------------------------------------

def exact_configs() -> list[dict]:
    """topk_conf, margin and pc_sampler at k = 2, 4, 8 (block 32 is divisible by each)."""
    return ([{"policy": "topk_conf", "k": k} for k in (2, 4, 8)]
            + [{"policy": "margin", "k": k} for k in (2, 4, 8)]
            + [{"policy": "pc_sampler", "k": k, "lam": 0.25, "alpha": 10.0} for k in (2, 4, 8)])


def build_grid(task: str, meas: dict, n_problems: int, meta: dict) -> dict:
    configs = exact_configs()
    slots = {config_key(c): 1 + (2, 4, 8).index(c["k"]) for c in configs}
    by_policy = defaultdict(list)
    for m in meas.values():
        by_policy[m["config"]["policy"]].append((m["tokens_per_step"], m["config"]))
    # An optional adaptive policy counts only when the run calibrated it.  One lone setting
    # is a malformed grid, not an opt-out, so it still falls into the check below.
    optional = [p for p in ADAPTIVE if p not in ADAPTIVE_REQUIRED and by_policy[p]]
    policies = list(ADAPTIVE_REQUIRED) + optional
    if len(set(policies) & set(C3B)) > 1:
        sys.exit(f"{task}: several versions of C3b {[p for p in C3B if p in policies]}; choose one with --version")
    picks, chosen = [], {p: [] for p in policies}
    later = {k for x in meta.get("later", []) for k in x["settings"]}
    for pol in policies:
        if len(by_policy[pol]) < 2:
            sys.exit(f"{task}: {len(by_policy[pol])} calibrated {pol} settings; need at least 2")
        if pol == "c3b" and len({cfg.get("adj", 0.0) for _, cfg in by_policy[pol]}) > 1:
            sys.exit(f"{task}: c3b settings with different adj; one variant per calibration run")
        extra = (EXTRA_TARGET,) if task.endswith("-train") and pol in EXTRA_POLICIES else ()
        slowest = min((cfg for _, cfg in by_policy[pol]), key=lambda cfg: _axis(pol, cfg))
        for slot, target in enumerate(TARGETS + extra, 1):
            try:
                knobs, info = pick_for_target(pol, by_policy[pol], target, slowest_may_serve=config_key(slowest) in later)
            except OutOfRange as exc:
                sys.exit(f"{task}: {exc}; the calibration grid does not bracket this target")
            cfg = {"policy": pol, **knobs}
            # One end setting of OSDT may serve two targets: decoded once, under the first's slot.
            if not (pol == "osdt" and cfg in chosen[pol]):
                chosen[pol].append(cfg)
                slots[config_key(cfg)] = slot
            picks.append({"policy": pol, "speed": slot, "target_tokens_per_step": target,
                          "config_key": config_key(cfg), "knobs": knobs, **info})
    for pol in policies:
        configs += chosen[pol]
    keys = [config_key(c) for c in configs]
    if len(set(keys)) != len(keys):
        dup = sorted({k for k in keys if keys.count(k) > 1})
        sys.exit(f"{task}: two speeds picked the same setting {dup}; run_t12 refuses duplicate "
                 "configurations. Look at the calibration table and decide by PR.")
    return {
        "what": (f"T12 report-half sweep grid for {task} (plan v2 T12; plan to the final, Parth "
                 f"5): {meta.get('model') or 'model not recorded'} {meta.get('precision')}, zero-shot chat prompt, gen_length 256, "
                 f"block_length 32, greedy. {3 + len(policies)} decoders x 3 speeds, target "
                 "tokens/step 2 / 4 / 8 "
                 "(speed 1 / 2 / 3)" + ("; threshold and C3b also at 10 (deviation 33)" if
                                       task.endswith("-train") else "") + ". Knobs interpolated from FIT-half calibration runs of this "
                 "task only (scripts/pick_knobs.py)."),
        "status": "calibrated", "task": task, "half_used_for_calibration": "fit",
        "speed_metric": SPEED_METRIC,
        "targets": {"speed1": TARGETS[0], "speed2": TARGETS[1], "speed3": TARGETS[2],
                    **({"speed4": EXTRA_TARGET} if task.endswith("-train") else {})},
        "matching": MATCHING,
        "calibration": {"n_problems": n_problems, "run_id": meta.get("run_id"),
                        "configs_sha256": meta.get("configs_sha256"),
                        **({"git_commits": meta["git_commits"], "extended_by": meta["later"]} if later else {}),
                        "precision": meta.get("precision"), "model": meta.get("model"),
                        # run_t12 refuses the sweep if it is given other files than these.
                        "calibrator_sha256_by_kind": meta.get("calibrator_sha256_by_kind"),
                        "osdt_schedule_sha256": meta.get("osdt_schedule_sha256"),
                        "settings": {k: {f: m[f] for f in ("n", "tokens_per_step",
                                                           "mean_of_ratios", "ms_per_forward")}
                                     for k, m in meas.items()}},
        "picks": picks,
        "speed_of_config": slots,
        "configs": configs,
    }


def pick_runs(run_dirs, adj: float | None = None, version: str | None = None, extend=()) -> dict[str, dict]:
    """{task: grid} from fit-half calibration runs, one run per task.  ``version`` and, for the budget, ``adj``: the
    C3b to keep.  ``extend``: later runs with more settings, each for the run of its task."""
    if adj is not None:
        if version not in (None, "c3b"):
            sys.exit(f"{version} has no neighbour cost")
        version = "c3b"
    grids, later = {}, defaultdict(list)
    for x in extend:
        later[load_run(x)[0]["task"]].append(x)
    for run in run_dirs:
        meta, by = load_run(run)
        task = meta["task"]
        if task in grids:
            sys.exit(f"two runs for task {task}: one calibration run per task")
        meta["git_commits"] = commits(by)
        for x in later.pop(task, []):
            extend_run(run, meta, by, x)
        meas, n = measure(by, int(meta["gen_length"]))      # before the choice: every variant on the same problems
        for x in meta.get("later", []):
            for k in x["settings"]:
                meas[k]["ms_per_forward"] = None            # another job, perhaps another node
        if version is not None:
            drop = [k for k, m in meas.items() if m["config"]["policy"] in C3B and (
                m["config"]["policy"] != version or adj is not None and float(m["config"].get("adj", 0.0)) != adj)]
            meas = {k: m for k, m in meas.items() if k not in drop}
            if not any(m["config"]["policy"] == version for m in meas.values()):
                sys.exit(f"{run}: no {version} setting" + (f" with adj {adj:g}" if adj is not None else ""))
        grids[task] = build_grid(task, meas, n, meta)
    if later:
        sys.exit(f"{sorted(map(str, sum(later.values(), [])))}: no run of that task to extend")
    return grids


def report(grid: dict) -> str:
    cal = grid["calibration"]
    lines = [f"== {grid['task']}: {cal['n_problems']} common fit-half problems"]
    for key, m in cal["settings"].items():
        lines.append(f"  {key:56s} n={m['n']:3d}  {m['tokens_per_step']:6.2f} tok/step "
                     f"(mean of ratios {m['mean_of_ratios']:6.2f})  " + ("added later" if m["ms_per_forward"] is None
                                                                            else f"{m['ms_per_forward']:5.1f} ms/forward"))
    lines.append(f"  picks (target tok/step 2 / 4 / 8):")
    for p in grid["picks"]:
        how = (f"setting at {p['achieved_tokens_per_step']:.2f}" if p["bracket"] is None
               else f"between {p['bracket'][0]:.2f} and {p['bracket'][1]:.2f}")
        flag = "   UNMATCHED at target: '---' downstream" if p["unmatched_at_target"] else ""
        lines.append(f"  {p['policy']:16s} speed {p['speed']} (target {p['target_tokens_per_step']:g}): "
                     f"{json.dumps(p['knobs'])}  [{how}]{flag}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="fit-half calibration run directories, one per task")
    ap.add_argument("--out-dir", default=None,
                    help="write t12_grid_<task>.json here (default: print only)")
    ap.add_argument("--adj", type=float, default=None,
                    help="keep C3b at this neighbour cost, the choice of c3b_dev.py (deviation 32)")
    ap.add_argument("--version", choices=C3B, default=None,
                    help="keep this version of C3b, the choice of c3b_dev.py (deviation 35)")
    ap.add_argument("--extend", nargs="+", default=[], metavar="RUN",
                    help="later runs of the same cells on the same problems, with more settings (deviation 37)")
    a = ap.parse_args(argv)
    grids = pick_runs(a.runs, a.adj, a.version, a.extend)
    for grid in grids.values():
        print(report(grid))
    if a.out_dir:
        out = Path(a.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for task, grid in grids.items():
            # LLaDA keeps the pre-registered names; another model must not overwrite them.
            model = grid["calibration"]["model"]
            tag = "" if model in (None, "llada-8b-instruct") else f"{model}_"
            path = out / f"t12_grid_{tag}{task}.json"
            path.write_text(json.dumps(grid, indent=1) + "\n", encoding="utf-8", newline="\n")
            print(f"[pick_knobs] wrote {path}")
    else:
        print("[pick_knobs] nothing written; add --out-dir prereg to write t12_grid_<task>.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
