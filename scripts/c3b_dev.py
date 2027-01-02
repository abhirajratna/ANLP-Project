#!/usr/bin/env python3
"""Step 2 of deviation 32, with the two cutoffs of deviations 34 and 35: set the speeds of the development
variants, then choose C3b's version.

    python scripts/c3b_dev.py grid SPEED_RUN --calibrator C3B.json --features STEP1.json --out dev_grid.json
    python scripts/c3b_dev.py grid SPEED_RUN --full DEV_RUN [DEV_RUN2 ...] --calibrator ... --out redo_grid.json
    python scripts/c3b_dev.py choose DEV_RUN [DEV_RUN2 ...] --task-jsonl gsm8k-train.jsonl --out choice.json
    python scripts/c3b_dev.py confirm RUN --task-jsonl gsm8k-train.jsonl --out confirm.json

``SPEED_RUN``: ``run_t12.py`` on ``prereg/g3_dev_speed.json`` and the first 50 development problems; or on
``prereg/g3_dev_speed_cut.json``, which gives the grid of the cutoffs (add ``--strict STRICT.json``).
``DEV_RUN``: the grid on every development problem.

``grid`` sets each variant to 4 and 8 tokens per step from speed alone: log(speed) is interpolated
against log(beta) or logit(tau).  With ``--full`` it keeps the settings that are within 5% of their target
on all problems and writes new ones for the others.  A new setting is interpolated on the same 50
problems, for the target times (speed there / speed on all problems) of the setting that missed.
It never opens a completion.  It refuses a calibrator without the features that step 1 chose
(``STEP1.json``, from ``c3b_feature_choice.py``).

``choose`` scores nothing until every variant has a setting within 5% at both speeds on every problem.
Two variants 5% either side of a target are still 10% apart, which can be worth more than the 1.0 point
that decides, so each C3b accuracy is moved to its exact target along one slope: the change in accuracy per
doubling of speed, averaged over the three variants (recomputed in every resample).  Then: the smallest
adj whose adjusted accuracy, averaged over the two speeds, is at most 1.0 point below the highest of the
three.  A cutoff (``c3b_cut``, or ``c3b_cut_strict`` with the strict label) replaces that variant if its adjusted
accuracy is at least 1.0 point higher; if both are, the plain label is taken unless the strict one is at least 1.0 point
better still.  Raw values are reported beside, with the version they would give.  A failed problem counts as wrong,
and speeds are taken over the problems that every setting finished, at least 95% of them.  The other
rows take no part.  The chosen version minus the raw threshold and minus top-k, at the exact speeds, are printed last,
with what the co-PI's rule makes of the first: ``sweep``, ``diagnose`` or ``stop`` (``sweep_rule``, deviation 35).

``confirm`` (deviation 39): the chosen version and the raw threshold, settings unchanged, on 1,000 problems that
neither the fits nor the choice have used.  Same differences, same rule, but there is no second ``diagnose``:
what is not ``sweep`` is ``stop``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pick_knobs as K  # noqa: E402

TARGETS = (4.0, 8.0)
SPEED_N = 50                 # problems of the speed run
WITHIN = 0.05                # of the target speed
FINISHED = 0.95              # of the problems, by every setting, for a speed to count
DOC_IDS = ROOT / "artifacts" / "c3" / "g3_dev_docs_gsm8k-train.json"
CONFIRM_IDS = ROOT / "artifacts" / "c3" / "g3_confirm_docs_gsm8k-train.json"           # deviation 39
CONFIRM_GRID = ROOT / "prereg" / "g3_confirm_grid.json"
CONFIRM_WITHIN = 0.10        # its settings are not set anew, so a speed may be further off; corrected along the slope
SLACK = 0.010                # accuracy an adj may lose to the highest and still be taken; what a cutoff must gain
STRICT = "position_logistic_strict"                 # run_t12.py's kind for the strict label's calibrator
ADJ = (0.0, 2.0, 8.0)
BUDGET = [("c3b", a) for a in ADJ]
VARIANTS = BUDGET + [("threshold", 0.0), ("topk_conf", 0.0), ("topk_conf", 8.0)]       # of deviation 32
CUTS = [("c3b_cut", 0.0), ("c3b_cut_strict", 0.0)]                                     # of 34 and 35
CONFIRM = [("c3b", 0.0), ("threshold", 0.0)]                                           # of 39
TAU = ("tau", K.logit, K.expit)                                                        # lower is faster
KNOB = {"c3b": ("beta", math.log, math.exp), "threshold": TAU, "c3b_cut": TAU, "c3b_cut_strict": TAU}
# The calibrators are compared kind by kind: the cutoffs' runs have one more.
SAME = tuple(f for f in K.SHARED if f not in ("configs_sha256", "calibrator_sha256", "calibrator_sha256_by_kind"))


def variant(cfg: dict) -> tuple[str, float]:
    return cfg["policy"], float(cfg.get("adj", 0.0))


def setting(var, knob: float) -> dict:
    policy, adj = var
    name = "k" if policy == "topk_conf" else KNOB[policy][0]
    return {"policy": policy, name: knob, **({"adj": adj} if policy == "c3b" or adj else {})}


def differs(a: dict, b: dict) -> list:
    """The fields in which two runs do not match; a calibrator that only one of them has is no difference."""
    x, y = (m.get("calibrator_sha256_by_kind") or {} for m in (a, b))
    return [f for f in SAME if a.get(f) != b.get(f)] + [f"the {k} calibrator" for k in x if k in y and x[k] != y[k]]


def read(dirs, doc_ids=None) -> tuple[dict, dict]:
    """(meta, {config key: {doc_id: record}}) of runs on the development problems that differ in their
    grid, and in having a calibrator or not, only.  ``meta["commits"]`` lists the code versions.
    ``doc_ids``: another list of problems than the development ones."""
    from c3.provenance import sha256_file

    doc_ids = doc_ids or DOC_IDS
    meta, recs, commits, kinds = None, {}, set(), {}
    for d in dirs:
        m, by = K.load_run(d)
        diff = differs({**meta, "calibrator_sha256_by_kind": kinds}, m) if meta else []
        if diff:
            raise SystemExit(f"{d} differs from {dirs[0]} in {diff}")
        meta = meta or m
        kinds.update(m.get("calibrator_sha256_by_kind") or {})
        if m.get("doc_ids_file_sha256") != sha256_file(doc_ids):
            raise SystemExit(f"{d}: not a run on the problems of {doc_ids.name} (run_t12.py --doc-ids)")
        commits |= {r.get("git_commit") for rs in by.values() for r in rs}
        for key, rs in by.items():
            if key in recs:
                raise SystemExit(f"{d}: {key} was decoded in an earlier run too")
            recs[key] = {int(r["doc_id"]): r for r in rs}
    return {**meta, "calibrator_sha256_by_kind": kinds or None, "commits": sorted(map(str, commits))}, recs


def speed(recs: dict, docs, gen_length: int) -> float:
    rs = [recs[d] for d in docs if d in recs]
    return K.aggregate_speed(rs, gen_length)


def config_of(recs: dict) -> dict:
    r = next(iter(recs.values()))
    return {k: r[k] for k in K.KNOB_FIELDS if k in r}


def interpolate(var, points, target: float) -> float:
    """The knob for ``target``, between the first neighbouring pair of ``points`` (knob, speed) that holds it."""
    name, to, back = KNOB[var[0]]
    pts = sorted((to(x), math.log(y)) for x, y in points)
    if name == "tau":
        pts = pts[::-1]                       # a lower tau is faster
    t = math.log(target)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 <= t <= y1 and y1 > y0:
            return float(f"{back(x0 + (x1 - x0) * (t - y0) / (y1 - y0)):.3g}")
    raise SystemExit(f"{var}: no two settings enclose {target:.2f} tokens per step; measured "
                     f"{[(x, round(y, 2)) for x, y in sorted(points)]}")


def finished(recs: dict, docs) -> set:
    """The problems every setting finished; refused below 95%, where speeds would rest on a remnant."""
    done = set(docs).intersection(*(set(r) for r in recs.values()))
    if len(done) < FINISHED * len(docs):
        raise SystemExit(f"only {len(done)} of {len(docs)} problems were finished by every setting; failures: "
                         f"{ {k: n for k, r in recs.items() if (n := len(set(docs) - set(r)))} }")
    return done


def matched(full: dict, docs, gen_length: int, variants=tuple(VARIANTS), within: float = WITHIN) -> tuple[dict, dict]:
    """({(variant, target): config key} ``within`` 5%, {config key: speed}); the nearest where two are."""
    done = finished(full, docs)
    v = {key: speed(r, done, gen_length) for key, r in full.items()}
    got = {}
    for var in variants:
        for t in TARGETS:
            near = [(abs(s / t - 1), key) for key, s in v.items() if variant(config_of(full[key])) == var]
            if near and min(near)[0] <= within:
                got[var, t] = min(near)[1]
    return got, v


def every_problem(dirs, limit: int | None = None, doc_ids=None) -> list[int]:
    """The development problems, or those of ``doc_ids`` (the first ``limit``); refused unless each setting of the runs' grids has
    a record, failed or not, for each."""
    doc_ids = doc_ids or DOC_IDS
    want = None
    have: dict[str, set] = {}
    for d in dirs:
        ids: set[int] = set()
        for m in Path(d).glob("t12.shard*.meta.json"):
            meta = json.loads(m.read_text())
            if (meta.get("limit") or None) != limit:              # run_t12.py writes 0 for no limit
                raise SystemExit(f"{d}: ran with --limit {meta.get('limit')}, expected {limit}")
            ids |= {int(i) for i in meta["doc_ids"]}
            for c in meta["configs"]:
                have.setdefault(K.config_key(c), set())
        if want is not None and ids != want:
            raise SystemExit(f"{d}: other problems than {dirs[0]} (a missing shard?)")
        want = ids
        for p in Path(d).glob("t12.shard*.jsonl"):
            for line in p.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                have.setdefault(r["config"], set()).add(int(r["doc_id"]))
    listed = sorted(int(i) for i in json.loads(doc_ids.read_text())["doc_ids"])[:limit]
    if want != set(listed):
        raise SystemExit(f"{len(want)} problems in the runs, {len(listed)} in {doc_ids.name}: a shard is missing")
    short = {k: len(want - v) for k, v in have.items() if want - v}
    if short:
        raise SystemExit(f"unfinished settings (problems left): {short}")
    return sorted(want)


def make_grid(speed_run, full_runs=()) -> tuple[dict, dict]:
    """(grid for run_t12, {setting: speed on every problem}), of the cutoffs if the speed run is theirs."""
    meta, small = read([speed_run])
    cuts = {variant(config_of(r)) for r in small.values()} & set(CUTS)
    variants = CUTS if cuts else VARIANTS
    gen = int(meta["gen_length"])
    docs50 = finished(small, every_problem([speed_run], SPEED_N))
    points = {v: [] for v in variants if v[0] in KNOB}
    for r in small.values():
        c = config_of(r)
        points.setdefault(variant(c), []).append((c[KNOB[c["policy"]][0]], speed(r, docs50, gen)))
    done, speeds, full = {}, {}, {}
    if full_runs:
        m2, full = read(full_runs)
        diff = differs(m2, meta)
        if diff:
            raise SystemExit(f"{full_runs[0]} differs from {speed_run} in {diff}")
        docs = every_problem(full_runs)
        done, speeds = matched(full, docs, gen, variants)
    configs = []
    for var in variants:
        for t in TARGETS:
            if (var, t) in done:
                continue
            if var[0] not in KNOB:
                configs.append(setting(var, int(t)))
                continue
            pts, goal = list(points[var]), t
            tried = [k for k in full if variant(config_of(full[k])) == var]
            if tried:
                for k in tried:
                    pts.append((config_of(full[k])[KNOB[var[0]][0]], speed(full[k], docs50, gen)))
                miss = min(tried, key=lambda k: abs(speeds[k] / t - 1))
                goal = t * speed(full[miss], docs50, gen) / speeds[miss]
            configs.append(setting(var, interpolate(var, pts, goal)))
    again = {K.config_key(c) for c in configs} & set(full)
    if again:
        raise SystemExit(f"the correction gives settings that were already decoded: {sorted(again)}")
    return {"what": ("Deviations 34 and 35: C3b with a cutoff" if cuts else "Deviation 32, step 2: development variants")
                    + " at 4 and 8 tokens per step, set by speed alone",
            "task": meta["task"], "targets": list(TARGETS),
            "calibration": {"model": meta.get("model"), "n_problems": len(docs50),
                            "calibrator_sha256_by_kind": meta.get("calibrator_sha256_by_kind"),
                            "osdt_schedule_sha256": meta.get("osdt_schedule_sha256")},
            "configs": configs}, speeds


def check_features(meta: dict, calibrator, step1, kind: str = "position_logistic") -> None:
    """The runs used ``calibrator``, and its features are the set that step 1 chose for this task and model."""
    from c3.provenance import sha256_file

    if (meta.get("calibrator_sha256_by_kind") or {}).get(kind) != sha256_file(calibrator):
        raise SystemExit(f"{calibrator} is not the C3b calibrator of the runs ({kind})")
    cal, s = json.loads(Path(calibrator).read_text())["calibrator"], json.loads(Path(step1).read_text())
    if (s["task"], s["model"]) != (meta["task"], meta["model"]):
        raise SystemExit(f"{step1} chose features for {s['model']} on {s['task']}, the runs are "
                         f"{meta['model']} on {meta['task']}")
    want, got = ({f for k in ("position_features", "field_features") for f in d[k]}
                 for d in (s["sets"][s["chosen"]], cal))
    if want != got:
        raise SystemExit(f"{calibrator} does not have the features of {s['chosen']}, the choice of {step1}: "
                         f"{sorted(want ^ got)} differ")


def to_target(acc: dict, speeds: dict, along=tuple(BUDGET)) -> tuple[dict, object]:
    """({slot: accuracy at the exact target}, slope); values may be arrays of draws.
    The slope is the change per doubling of speed, the mean of the own slopes of ``along``: deviation 32's three."""
    x = {s: math.log2(speeds[s]) for s in acc}
    lo, hi = TARGETS
    b = sum((acc[v, hi] - acc[v, lo]) / (x[v, hi] - x[v, lo]) for v in along) / len(along)
    return {s: acc[s] + b * (math.log2(s[1]) - x[s]) for s in acc}, b


def pick_adj(accuracy: dict) -> float:
    """``accuracy``: {adj: mean over the two speeds}.  The rule of deviation 32."""
    best = max(accuracy.values())
    return min(a for a, v in accuracy.items() if v >= best - SLACK - 1e-9)


def pick_version(accuracy: dict) -> tuple[str, float]:
    """``accuracy``: {variant: mean over the two speeds}.  Deviation 32's choice, unless deviation 35 puts a
    cutoff in its place."""
    base = ("c3b", pick_adj({a: accuracy[v, a] for v, a in BUDGET}))
    plain, strict = CUTS
    ahead = [v for v in CUTS if accuracy[v] >= accuracy[base] + SLACK - 1e-9]
    if len(ahead) == 2:
        return strict if accuracy[strict] >= accuracy[plain] + SLACK - 1e-9 else plain
    return ahead[0] if ahead else base


def sweep_rule(ahead: dict) -> str:
    """The co-PI's rule of 2 Jan 2027 on the chosen version minus the raw threshold: ``sweep`` if the mean is at least
    ``SLACK`` and no single speed's interval lies below 0; ``stop`` if the mean's interval does; else ``diagnose``, at
    most three days on train problems.  It says how GPU time is spent and is no evidence of a gain."""
    if ahead["mean"]["ci"][1] < 0:
        return "stop"
    behind = any(ahead[f"{t:g}"]["ci"][1] < 0 for t in TARGETS)
    return "sweep" if ahead["mean"]["value"] >= SLACK - 1e-9 and not behind else "diagnose"


def scorer(meta: dict, full: dict, docs, task_jsonl):
    """right(config key) -> 0/1 per problem; one without a usable record is wrong."""
    import numpy as np

    from c3.data.scoring import score
    from c3.data.tasks import load_task
    from c3.provenance import sha256_file
    if meta.get("task_jsonl_sha256") != sha256_file(task_jsonl):
        raise SystemExit(f"{task_jsonl} is not the file the runs decoded")
    refs = {int(r["doc_id"]): r for r in load_task(meta["task"], task_jsonl)}

    def right(key):
        r = full[key]
        return np.array([d in r and score(meta["task"], refs[d], r[d]["completion"])["correct"]
                         for d in docs], float)
    return right


def choose(dirs, task_jsonl, n_boot: int = 10_000) -> dict:
    import numpy as np

    from c3.provenance import sha256_file
    from c3.stats import doc_boot_counts, percentile_ci

    meta, full = read(dirs)
    docs = every_problem(dirs)
    every, mine = VARIANTS + CUTS, BUDGET + CUTS
    got, speeds = matched(full, docs, int(meta["gen_length"]), every)
    lost = [f"{v[0]} adj={v[1]:g} at {t:g}" for v in every for t in TARGETS if (v, t) not in got]
    if lost:
        raise SystemExit(f"not within {WITHIN:.0%} of the target speed: {lost}. Nothing was scored; "
                         f"make a new grid with --full. Speeds: { {k: round(s, 2) for k, s in speeds.items()} }")
    right = scorer(meta, full, docs, task_jsonl)
    ok = {slot: right(key) for slot, key in got.items()}
    counts = doc_boot_counts(len(docs), n_boot, label="c3b-dev")

    def est(x):
        return {"value": float(x.mean()), "ci": list(percentile_ci(counts @ x / len(docs)))}
    at = {(v, t): speeds[got[v, t]] for v in every for t in TARGETS}
    point, slope = to_target({s: ok[s].mean() for s in at}, at)
    draws, slopes = to_target({s: counts @ ok[s] / len(docs) for s in at}, at)

    def of(d, u, ts):
        return sum(d[u, t] for t in ts) / len(ts)

    def minus(v, ref, ts):
        return {"value": float(of(point, v, ts) - of(point, ref, ts)),
                "ci": list(percentile_ci(of(draws, v, ts) - of(draws, ref, ts)))}

    def adjusted(v, ts):
        return {"value": float(of(point, v, ts)), "ci": list(percentile_ci(of(draws, v, ts))),
                "minus_c3b_adj0": minus(v, base, ts)}
    rows, base = [], BUDGET[0]
    for v in every:
        both = np.mean([ok[v, t] for t in TARGETS], axis=0)
        ref = np.mean([ok[base, t] for t in TARGETS], axis=0)
        rows.append({"policy": v[0], "adj": v[1], "accuracy": est(both), "minus_c3b_adj0": est(both - ref),
                     "at_target": adjusted(v, TARGETS) if v in mine else None,
                     "by_speed": {f"{t:g}": {"config": got[v, t], "tokens_per_step": speeds[got[v, t]],
                                             "accuracy": est(ok[v, t]),
                                             "minus_c3b_adj0": est(ok[v, t] - ok[base, t]),
                                             "at_target": adjusted(v, (t,)) if v in mine else None,
                                             "n_failed": sum(d not in full[got[v, t]] for d in docs)}
                                  for t in TARGETS}})
    fair, raw = ({(r["policy"], r["adj"]): r[k]["value"] for r in rows if r[k]} for k in ("at_target", "accuracy"))

    def version(v):
        return {"policy": v[0], "adj": v[1]}
    best = pick_version(fair)

    def ahead(ref, note):
        return {"mean": minus(best, ref, TARGETS), **{f"{t:g}": minus(best, ref, (t,)) for t in TARGETS}, "note": note}
    lean = "at the exact speeds, on the problems that chose the version, so it leans up; "
    over_threshold = ahead(("threshold", 0.0), lean + "sweep is what the co-PI's rule makes of it")
    return {"what": "C3b's version, step 2 of deviation 32 with deviations 34 and 35",
            "chosen": version(best), "chosen_raw": version(pick_version(raw)),
            "chosen_by_deviation_32": pick_adj({a: fair[v, a] for v, a in BUDGET}),
            "rule": f"accuracy at the exact target speeds, averaged over the two: smallest adj within {SLACK:g} of the highest; "
                    f"a cutoff if it is {SLACK:g} above that; of two such cutoffs the plain label, unless the strict one is {SLACK:g} better",
            "chosen_minus_threshold": over_threshold, "sweep": sweep_rule(over_threshold),
            "chosen_minus_topk": ahead(("topk_conf", 0.0), lean + "reported beside, not part of the rule"),
            "accuracy_per_doubling": {"value": float(slope), "ci": list(percentile_ci(slopes))},
            "note": "a choice between versions, not a test", "task": meta["task"], "model": meta["model"],
            "n_docs": len(docs), "n_finished_by_every_setting": len(finished(full, docs)), "commits": meta["commits"],
            "raw": "accuracy and minus_c3b_adj0 are at the measured speeds, up to 5% from the target; at_target is at "
                   "the exact ones (C3b's versions only), so a raw difference to another policy includes the speed gap",
            "rows": rows,
            "off_target": {k: s for k, s in speeds.items() if k not in got.values()},
            "calibrator_sha256_by_kind": meta.get("calibrator_sha256_by_kind"),
            "doc_ids_file_sha256": meta["doc_ids_file_sha256"], "n_boot": n_boot,
            "inputs": [{"path": str(p), "sha256": sha256_file(p)}
                       for d in dirs for p in sorted(Path(d).glob("t12.shard*.jsonl"))]}


def confirm(dirs, task_jsonl, n_boot: int = 10_000) -> dict:
    """Deviation 39: the chosen version minus the raw threshold on problems that no fit and no choice has used.
    Nothing is scored unless all four settings have every problem and a speed within 10% of the target."""
    from c3.provenance import sha256_file
    from c3.stats import doc_boot_counts, percentile_ci

    meta, full = read(dirs, CONFIRM_IDS)
    want = {K.config_key(c) for c in json.loads(CONFIRM_GRID.read_text())["configs"]}
    if set(full) != want:
        raise SystemExit(f"other settings than {CONFIRM_GRID.name}: {sorted(set(full) ^ want)}")
    docs = every_problem(dirs, doc_ids=CONFIRM_IDS)
    got, speeds = matched(full, docs, int(meta["gen_length"]), CONFIRM, CONFIRM_WITHIN)
    lost = [f"{v[0]} at {t:g}" for v in CONFIRM for t in TARGETS if (v, t) not in got]
    if lost:
        raise SystemExit(f"not within {CONFIRM_WITHIN:.0%} of the target speed: {lost}. Nothing was scored. "
                         f"Speeds: { {k: round(s, 2) for k, s in speeds.items()} }")
    right = scorer(meta, full, docs, task_jsonl)
    ok = {slot: right(key) for slot, key in got.items()}
    at = {slot: speeds[key] for slot, key in got.items()}
    counts = doc_boot_counts(len(docs), n_boot, label="c3b-confirm")
    point, slope = to_target({s: ok[s].mean() for s in at}, at, CONFIRM)
    draws, slopes = to_target({s: counts @ ok[s] / len(docs) for s in at}, at, CONFIRM)
    new, ref = CONFIRM

    def minus(ts):
        x = [sum(d[new, t] - d[ref, t] for t in ts) / len(ts) for d in (point, draws)]
        return {"value": float(x[0]), "ci": list(percentile_ci(x[1]))}
    diff = {"mean": minus(TARGETS), **{f"{t:g}": minus((t,)) for t in TARGETS}}
    verdict = sweep_rule(diff)
    return {"what": "Deviation 39: C3b's chosen version and the raw threshold on problems that no fit and no choice has used",
            "chosen_minus_threshold": {**diff, "note": "at the exact speeds"},
            "rule": verdict, "sweep": "sweep" if verdict == "sweep" else "stop",
            "accuracy_per_doubling": {"value": float(slope), "ci": list(percentile_ci(slopes))},
            "rows": [{"policy": v[0], "adj": v[1], "target": t, "config": got[v, t], "tokens_per_step": at[v, t],
                      "accuracy": {"value": float(ok[v, t].mean()), "ci": list(percentile_ci(counts @ ok[v, t] / len(docs)))},
                      "at_target": float(point[v, t]), "n_failed": sum(d not in full[got[v, t]] for d in docs)}
                     for v in CONFIRM for t in TARGETS],
            "only_one_right": {f"{t:g}": {"c3b": int((ok[new, t] > ok[ref, t]).sum()),
                                          "threshold": int((ok[new, t] < ok[ref, t]).sum())} for t in TARGETS},
            "task": meta["task"], "model": meta["model"], "n_docs": len(docs),
            "n_finished_by_every_setting": len(finished(full, docs)), "commits": meta["commits"],
            "calibrator_sha256_by_kind": meta.get("calibrator_sha256_by_kind"),
            "doc_ids_file_sha256": meta["doc_ids_file_sha256"], "n_boot": n_boot,
            "inputs": [{"path": str(p), "sha256": sha256_file(p)}
                       for d in dirs for p in sorted(Path(d).glob("t12.shard*.jsonl"))]}


def show(name: str, diff: dict) -> None:
    for t, d in diff.items():
        if t != "note":
            print(f"[dev] {name}, {t}: {100 * d['value']:+.1f} points [{100 * d['ci'][0]:.1f}, {100 * d['ci'][1]:.1f}]")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid")
    g.add_argument("speed_run")
    g.add_argument("--full", nargs="+", default=[])
    g.add_argument("--calibrator", required=True)
    g.add_argument("--strict", help="the calibrator of fit_c3b_strict.py, for the cutoffs' speed run")
    g.add_argument("--features", required=True, help="the output of c3b_feature_choice.py")
    runs = [sub.add_parser("choose"), sub.add_parser("confirm")]
    for p in runs:
        p.add_argument("runs", nargs="+")
        p.add_argument("--task-jsonl", required=True)
    for p in (g, *runs):
        p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists; choose a new name")
    if a.cmd == "grid":
        meta = read([a.speed_run])[0]
        check_features(meta, a.calibrator, a.features)
        if a.strict or STRICT in meta["calibrator_sha256_by_kind"]:
            if not a.strict:
                raise SystemExit("the speed run has the strict calibrator: give it with --strict")
            check_features(meta, a.strict, a.features, STRICT)
        rec, speeds = make_grid(a.speed_run, a.full)
        for k, s in speeds.items():
            print(f"[dev] {k}: {s:.2f} tokens per step on every problem")
        if not rec["configs"]:
            print("[dev] every variant is within 5% at both speeds; run choose")
            return 0
        print("[dev] to decode:", *(K.config_key(x) for x in rec["configs"]), sep="\n  ")
    elif a.cmd == "confirm":
        from c3.provenance import collect as provenance
        rec = {**confirm(a.runs, a.task_jsonl), "provenance": provenance()}
        for r in rec["rows"]:
            print(f"[dev] {r['config']}: {r['tokens_per_step']:.2f} tokens per step, {r['accuracy']['value']:.3f}, "
                  f"at the exact speed {r['at_target']:.3f}")
        show("C3b minus raw threshold", rec["chosen_minus_threshold"])
        print(f"[dev] the rule says {rec['rule']}; deviation 39: {rec['sweep']}")
    else:
        from c3.provenance import collect as provenance
        rec = {**choose(a.runs, a.task_jsonl), "provenance": provenance()}
        for r in rec["rows"]:
            fair = f", at the exact speeds {r['at_target']['value']:.3f}" if r["at_target"] else ""
            print(f"[dev] {r['policy']} adj={r['adj']:g}: {r['accuracy']['value']:.3f}{fair}")
        print("[dev] chosen: {policy} adj={adj:g}".format(**rec["chosen"]),
              "(raw accuracies: {policy} adj={adj:g})".format(**rec["chosen_raw"]))
        for key, name in (("chosen_minus_topk", "top-k"), ("chosen_minus_threshold", "raw threshold")):
            show(f"chosen minus {name}", rec[key])
        print(f"[dev] the co-PI's rule (deviation 35): {rec['sweep']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"[dev] wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
