#!/usr/bin/env python3
"""T12 driver: free-running LLaDA-8B-Instruct on GSM8K / MBPP with every policy of a grid.

    # sanity check (plan, Sun 25): fit-half GSM8K at Fast-dLLM's settings (lm-eval 5-shot)
    python scripts/run_t12.py --task gsm8k --task-jsonl runs/corpus/tasks/gsm8k_test.jsonl \\
        --manifest artifacts/split_manifest_gsm8k.json --half fit --limit 200 \\
        --prompt lmeval --fewshot 5 --configs grid_sanity.json --out-dir runs/t12/sanity

    # the sweep (Sun 25 - Thu 29): the report halves, zero-shot chat, C3a with its calibrator
    python scripts/run_t12.py ... --half report --prompt chat \\
        --calibrator artifacts/c3/llada-8b-instruct_fp16_c3a-gsm8k.json

    # C3a and C3b in one run: --calibrator once per kind (each file's own ``kind`` decides
    # which policy gets it)
    python scripts/run_t12.py ... --configs grid_c3a_c3b.json \\
        --calibrator <c3a calibrator from scripts/fit_c3a_calibrator.py>.json \\
        --calibrator <c3b calibrator from scripts/fit_c3b_calibrator.py>.json

    # OSDT: Phase 1 once per task, on one fit-half problem, then the sweep reads the file
    python scripts/run_t12.py ... --half fit --profile-osdt runs/t12/osdt-gsm8k.json
    python scripts/run_t12.py ... --configs grid.json --osdt-schedule runs/t12/osdt-gsm8k.json

Each problem is decoded by ``c3.decode.generate.generate``: the prompt, 256 masks, blocks
of 32, greedy.  The grid is ``{"configs": [{"policy": "topk_conf", "k": 2}, ...]}`` with
the policies of ``c3.decode.policies.POLICIES``; C3a and C3b each need ``--calibrator``
(repeatable, at most one file per calibrator kind).  fp16 is
the default: the C3a calibrator is fitted on fp16 traces, and Ada (the overflow) has no
bf16; an A100 runs fp16 as fast.

Output, per shard, in ``--out-dir``:

* ``t12.shard<i>of<n>.jsonl``: one record per (problem, configuration) -- the completion
  text, all 256 generated ids and the first stop index, forward passes, tokens per step,
  wall-clock, an ``error`` if the problem failed, C3a's per-step log, and the run id,
  precision and git commit;
* ``t12.shard<i>of<n>.meta.json``: the run's identity (model, precision, revision, prompt
  format, lengths, task / split / grid / calibrator digests, commit) and every start.
  ``calibrator_sha256_by_kind`` maps kind to digest; ``calibrator_sha256`` (and
  ``calibrator``, the path) is filled only when exactly one calibrator was given.

Problems are the outer loop, so stopping early leaves every configuration on the same
problems.  Resumable: each record is appended and fsync'd as soon as it is decoded, a
torn last line is cut off on restart, and a restart skips every (configuration, problem)
already recorded -- but only into the same run: if the meta's identity differs (or the
git commit, unless ``--allow-mixed-commits``) the driver refuses.  Accuracy is computed
afterwards by the T12 scoring module (``scripts/score_t12.py``).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from c3.data.tasks import TASKS, fitted_on, load_split
from c3.decode.generate import (LMEVAL, PROMPTS, cut_at_strings, generate, lmeval_contexts,
                                lmeval_prompt, load_fewshot_pool, stop_ids, task_prompt)
from c3.decode.policies import CALIBRATED, POLICIES
from c3.provenance import collect as provenance, sha256_file

# Meta fields that define a run: a resume must match them all.
IDENTITY = ("model", "model_revision", "precision", "task", "task_jsonl_sha256",
            "manifest_sha256", "half", "gen_length", "block_length", "decoding", "prompt",
            "configs_sha256", "calibrator_sha256", "calibrator_sha256_by_kind", "c3a_clamp",
            "osdt_schedule_sha256", "pc_sampler_variant", "shard", "num_shards", "doc_ids_file_sha256")

# The calibrator ``kind`` each policy of CALIBRATED takes, and the script that fits it.
# A file with ``"label": "strict"`` (deviation 34) is a kind of its own, so that one run can hold both.
STRICT = "position_logistic_strict"
CALIBRATOR_KIND = {"c3a": "context_logistic", "c3b": "position_logistic",
                   "c3b_cut": "position_logistic", "c3b_cut_strict": STRICT}
FIT_SCRIPT = {"context_logistic": "scripts/fit_c3a_calibrator.py",
              "position_logistic": "scripts/fit_c3b_calibrator.py",
              STRICT: "scripts/fit_c3b_strict.py"}


def config_key(cfg: dict) -> str:
    knobs = ",".join(f"{k}={cfg[k]}" for k in sorted(cfg) if k != "policy")
    return f"{cfg['policy']}[{knobs}]"


def load_configs(path) -> list[dict]:
    d = json.loads(Path(path).read_text())
    cfgs = d["configs"] if isinstance(d, dict) else d
    keys = [config_key(c) for c in cfgs]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{path}: duplicate configurations")
    unknown = sorted({c["policy"] for c in cfgs} - set(POLICIES))
    if unknown:
        raise SystemExit(f"{path}: unknown policies {unknown}; known: {sorted(POLICIES)}")
    return cfgs


def load_calibrator(path):
    """The calibrator at ``path``, as whichever class wrote it.

    C3a's is a ``ContextLogistic`` (per-state features) and C3b's a
    ``PositionLogistic`` (per-position as well); they share one flag, so loading one
    as the other would silently read the wrong coefficients.  The file's own ``kind``
    decides.
    """
    from c3.calibrators import ContextLogistic, PositionLogistic

    d = json.loads(Path(path).read_text())
    d = d.get("calibrator", d)
    kinds = {"context_logistic": ContextLogistic, "position_logistic": PositionLogistic}
    kind = d.get("kind")
    if kind not in kinds:
        raise SystemExit(f"{path}: unknown calibrator kind {kind!r}; known: {sorted(kinds)}")
    return kinds[kind].from_dict(d)


def calibrator_kind(path, cal) -> str:
    kind, label = cal.to_dict()["kind"], json.loads(Path(path).read_text()).get("label")
    if label is None:
        return kind
    if (kind, label) != ("position_logistic", "strict"):
        raise SystemExit(f"{path}: a {kind} calibrator with the unknown label {label!r}")
    return STRICT


def load_calibrators(paths) -> dict:
    """``kind -> calibrator`` for every path of ``paths`` (in their order); two files of
    one kind are refused, since only one of them could be used."""
    out, source = {}, {}
    for path in paths or []:
        cal = load_calibrator(path)
        kind = calibrator_kind(path, cal)
        if kind in out:
            raise SystemExit(f"two --calibrator files of kind {kind!r}: {source[kind]} and "
                             f"{path}; give one per kind")
        out[kind], source[kind] = cal, path
    return out


def calibrator_meta(paths, calibrators: dict) -> dict:
    """The meta's calibrator fields; ``calibrators`` is ``load_calibrators(paths)``.  With
    several files the single-valued ``calibrator`` / ``calibrator_sha256`` are None."""
    if not paths:
        return {"calibrator": None, "calibrator_sha256": None}
    by_kind = {kind: sha256_file(path) for kind, path in zip(calibrators, paths)}
    single = len(paths) == 1
    return {"calibrator": paths[0] if single else None,
            "calibrator_sha256": next(iter(by_kind.values())) if single else None,
            "calibrator_by_kind": dict(zip(calibrators, paths)),
            "calibrator_sha256_by_kind": by_kind}


# What a schedule must share with the run that uses it: thresholds profiled under another
# model, precision, task, prompt or block layout are not this run's OSDT.
OSDT_MATCH = ("model", "model_revision", "precision", "gen_length", "block_length", "prompt")


def check_fit_data(what: str, task: str | None, run_task: str, half: str) -> None:
    """Refuse something fitted on ``task`` for a run of ``run_task`` it was not fitted for, or,
    in a sweep of all problems, something fitted on a part of a test set."""
    if task not in TASKS or task == "humaneval" or fitted_on(task) != fitted_on(run_task):
        raise SystemExit(f"{what}: fitted on task {task}, which is not fitting data for {run_task}")
    if half == "all" and not task.endswith("-train"):
        raise SystemExit(f"{what}: fitted on {task} test problems; --half all scores the whole "
                         f"test set, so it needs a fit on {fitted_on(run_task)}-train")


def check_calibrators(paths, run_task: str, half: str, model: str | None = None,
                      block_length: int = 32, gen_length: int = 256) -> None:
    """``check_fit_data`` on the trace each ``--calibrator`` file says it was fitted on, which
    must also be of the run's ``model`` when both are named.

    Outside the fit half a C3a or C3b calibrator must also come from traces decoded in this run's
    blocks: the G1 budgets, from traces without blocks, break their alpha on the rows a
    block decoder ranks (deviation 30)."""
    for p in paths or []:
        d = json.loads(Path(p).read_text())
        tr = d.get("traces") or {}
        check_fit_data(str(p), tr.get("dataset"), run_task, half)
        if model and tr.get("model") and tr["model"] != model:
            raise SystemExit(f"{p}: fitted on traces of {tr['model']}, this run decodes {model}")
        kind = (d.get("calibrator") or {}).get("kind")
        if "block_progress" in (d.get("field_features") or []) and d.get("gen_length") != gen_length:
            raise SystemExit(f"{p}: block_progress counts blocks of {d.get('gen_length')} slots, this "
                             f"run decodes {gen_length}")
        if (half != "fit" and kind in ("context_logistic", "position_logistic")
                and tr.get("block_length") != block_length):
            raise SystemExit(f"{p}: a {kind} calibrator from traces with block_length "
                             f"{tr.get('block_length')}; this run decodes blocks of {block_length}")


def check_grid_inputs(configs_path, meta: dict) -> None:
    """A grid from ``pick_knobs.py`` holds fitted knobs, so ``check_fit_data`` applies to the
    task they were set on.  It also names the model, calibrators and schedule they were set
    with; at another one's settings they no longer give the speeds they were picked for.
    In a sweep of all problems a digest the grid lacks counts as a mismatch."""
    d = json.loads(Path(configs_path).read_text())
    cal = d.get("calibration") if isinstance(d, dict) else None
    if not cal:
        return
    check_fit_data(str(configs_path), d.get("task"), meta["task"], meta["half"])
    if (d.get("published") or {}).get("task", meta["task"]) != meta["task"]:
        raise SystemExit(f"{configs_path}: has the published settings for {d['published']['task']}, "
                         f"this run decodes {meta['task']} (deviation 38)")
    for f in ("model", "calibrator_sha256_by_kind", "osdt_schedule_sha256"):
        want = cal.get(f)
        if (want is not None or meta["half"] == "all") and want != meta.get(f):
            raise SystemExit(f"{configs_path}: its knobs were set with {f} {want}, this run has "
                             f"{meta.get(f)}")


def load_osdt_schedule(path, run: dict, manifest=None, half: str = "report") -> dict:
    """The Phase 1 file ``--profile-osdt`` wrote, with block indices as ints again.

    Refused unless it matches ``run`` on every ``OSDT_MATCH`` field and was profiled on
    fitting data for the run's task: the task's train split (MBPP's for HumanEval), or a
    problem the split ``manifest`` puts in the fit half of the task itself.
    """
    d = json.loads(Path(path).read_text())
    if d.get("kind") != "osdt_schedule":
        raise SystemExit(f"{path}: not an OSDT schedule (kind {d.get('kind')!r})")
    diff = {k: (d.get(k), run.get(k)) for k in OSDT_MATCH if d.get(k) != run.get(k)}
    if diff:
        raise SystemExit(f"{path}: profiled under different conditions (schedule, run): {diff}")
    check_fit_data(str(path), d.get("task"), run["task"], half)
    if not d["task"].endswith("-train"):
        if d["task"] != run["task"] or not manifest:
            raise SystemExit(f"{path}: profiled on {d['task']} test problem {d['doc_id']}; without "
                             f"that task's split manifest it cannot be shown to be fit data")
        for f in ("task_jsonl_sha256", "manifest_sha256"):
            if d.get(f) != run.get(f):
                raise SystemExit(f"{path}: {f} differs from this run's, so problem "
                                 f"{d['doc_id']} may be another problem here")
        if load_split(manifest, d["task"]).get(int(d["doc_id"])) != 0:
            raise SystemExit(f"{path}: profiled on problem {d['doc_id']}, which {manifest} does not "
                             f"put in the fit half; the thresholds would be tuned on scored data")
    # JSON turns the block keys into strings; OSDT looks blocks up by int and would fall
    # back to the static tau at every block without complaint.
    return {**d, "schedule": {int(b): v for b, v in d["schedule"].items()}}


def profile_osdt_file(model, record: dict, prompt_ids, run: dict, out, tau: float = 0.9,
                      mode: str = "block", mu: str = "q1") -> dict:
    """OSDT Phase 1 on one problem, written to ``out`` for ``--osdt-schedule``."""
    import numpy as np

    from c3.decode.policies import profile_osdt

    x = np.concatenate([np.asarray(prompt_ids, np.int64),
                        np.full(run["gen_length"], int(model.mask_token_id), np.int64)])
    sched = profile_osdt(model, x, tau=tau, mode=mode, mu=mu, block_length=run["block_length"])
    d = {"kind": "osdt_schedule", "task": run["task"], **{k: run.get(k) for k in OSDT_MATCH},
         "doc_id": int(record["doc_id"]),
         "task_jsonl_sha256": run.get("task_jsonl_sha256"),
         "manifest_sha256": run.get("manifest_sha256"), "tau": tau, "mode": mode, "mu": mu,
         "schedule": {str(b): v for b, v in sched.items()}, "provenance": run.get("provenance")}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=2, default=str))
    return d


def profile_paths(out, n: int) -> list[Path]:
    """Where the schedules of the first ``n`` problems go: ``out``, then ``<out>_p2``, ``_p3``, ..."""
    out = Path(out)
    return [out] + [out.with_name(f"{out.stem}_p{j}{out.suffix}") for j in range(2, n + 1)]


def build_policy(cfg: dict, calibrators: dict | None = None, log_freq=None,
                 clamp: bool = False, osdt: dict | None = None):
    name = cfg["policy"]
    kw = {k: v for k, v in cfg.items() if k != "policy"}
    if name in CALIBRATED:
        kind = CALIBRATOR_KIND.get(name)
        if kind is None:
            raise SystemExit(f"{name} is in CALIBRATED but has no CALIBRATOR_KIND entry")
        if kind not in (calibrators or {}):
            raise SystemExit(f"{name} needs a --calibrator of kind {kind!r} "
                             f"(fit with {FIT_SCRIPT[kind]})")
        kw["calibrator"] = calibrators[kind]
        kw["clamp"] = clamp
    if name == "osdt":
        if osdt is None:
            raise SystemExit("osdt needs --osdt-schedule (write one with --profile-osdt)")
        # A block the profile never reached falls back to the tau it was profiled with.
        kw = {"tau": osdt["tau"], **kw, "schedule": osdt["schedule"]}
    if name == "pc_sampler" and log_freq is not None:
        kw["log_freq"] = log_freq
    return POLICIES[name](**kw)


def keep_listed(records, path, task: str) -> list:
    """The records of a doc_id list (``{"task": ..., "doc_ids": [...]}``), which must be this task's."""
    d = json.loads(Path(path).read_text())
    if d.get("task") != task:
        raise SystemExit(f"{path} lists problems of {d.get('task')}, not {task}: doc_ids collide")
    want = {int(i) for i in d["doc_ids"]}
    lost = want - {int(r["doc_id"]) for r in records}
    if lost:
        raise SystemExit(f"{path}: {len(lost)} doc_ids are not in {task}")
    return [r for r in records if int(r["doc_id"]) in want]


def select_records(records, manifest, half, limit, shard, num_shards, train=False):
    """The task records of ``half`` (fit = 0, report = 1, all), first ``limit``, this shard.

    A ``train`` manifest leaves out the problems the test split repeats, so an id it lacks is
    skipped.  In a test set's manifest a missing id is an error."""
    if half != "all":
        split = {int(k): int(v) for k, v in json.loads(Path(manifest).read_text()).items()}
        want = 0 if half == "fit" else 1
        half_of = split.get if train else split.__getitem__
        records = [r for r in records if half_of(int(r["doc_id"])) == want]
    records = sorted(records, key=lambda r: int(r["doc_id"]))
    if limit:
        records = records[:limit]
    return [r for r in records if int(r["doc_id"]) % num_shards == shard]


def shard_contexts(task, all_records, records, pool, k) -> dict:
    """The lm-eval few-shot contexts of this shard's ``records``.  The draws run once, in
    doc_id order, over the unsharded selection ``all_records``: drawing over a shard's own
    records would give each problem different examples at a different ``--num-shards``."""
    ctx = lmeval_contexts(task, all_records, pool, k)
    return {int(r["doc_id"]): ctx[int(r["doc_id"])] for r in records}


def lmeval_shard_contexts(a, tasks, records) -> dict:
    """What ``main`` uses for ``--prompt lmeval``: the few-shot contexts of this shard's
    ``records``, drawn over the UNSHARDED selection (same half and limit, one shard), so a
    problem gets the same examples at any ``--num-shards``.  ``a`` is the parsed arguments,
    ``tasks`` every record of the task."""
    full = select_records(tasks, a.manifest, a.half, a.limit, 0, 1, a.task.endswith("-train"))
    pool = load_fewshot_pool(a.task, a.fewshot_jsonl)
    return shard_contexts(a.task, full, records, pool, a.fewshot)


def repair_tail(path: Path) -> None:
    """Cut a torn last line (a killed write) so the next record starts on its own line."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        path.write_bytes(data[:data.rfind(b"\n") + 1])


def done_pairs(path: Path) -> set:
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((r["config"], int(r["doc_id"])))
    return done


def open_run(meta_path: Path, meta: dict, allow_mixed_commits: bool, workers: int = 1) -> dict:
    """The run's meta: new, or the existing one if ``meta`` is the same run (then this
    start is appended to its ``starts``).  Refuses to resume into a different run."""
    start = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
             "git_commit": meta["provenance"].get("git_commit"),
             "git_dirty": meta["provenance"].get("git_dirty"), "workers": workers}
    if not meta_path.exists():
        meta = {**meta, "run_id": uuid.uuid4().hex[:12], "starts": [start]}
    else:
        old = json.loads(meta_path.read_text())
        diff = {k: (old.get(k), meta.get(k)) for k in IDENTITY if old.get(k) != meta.get(k)}
        # A meta written before the by-kind digests: its one digest identifies the calibrator.
        if "calibrator_sha256_by_kind" not in old and old.get("calibrator_sha256") is not None:
            diff.pop("calibrator_sha256_by_kind", None)
        commit = old["starts"][0]["git_commit"]
        if commit != start["git_commit"] and not allow_mixed_commits:
            diff["git_commit"] = (commit, start["git_commit"])
        if diff:
            raise SystemExit(f"refusing to resume {meta_path.parent}: not the same run "
                             f"(old, new): {diff}; use a new --out-dir"
                             + ("" if "git_commit" not in diff else
                                " or --allow-mixed-commits"))
        meta = {**old, "starts": old["starts"] + [start]}
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return meta


def run_sweep(model, tok, records, prompts, configs, out: Path, stem: str, meta: dict,
              calibrators: dict | None = None, log_freq=None, clamp: bool = False, until=None,
              allow_mixed_commits: bool = False, osdt: dict | None = None, workers: int = 1) -> Path:
    """Decode every (problem, configuration) not yet recorded; problems are the outer loop.

    ``workers`` threads share the one model, each on a problem of its own.  A model laid out over two
    GPUs uses them in turn, so a second worker fills the idle one.  The forward passes stay those of one
    worker (one problem each), and so do the records, but for their order and ``seconds``."""
    # Before the run is opened: a grid that cannot be built must not leave a meta behind.
    # A set of policies per worker: C3a and C3b keep a log of the problem they are on.
    grids = [[(config_key(c), c, build_policy(c, calibrators, log_freq, clamp, osdt))
              for c in configs] for _ in range(workers)]
    out.mkdir(parents=True, exist_ok=True)
    meta = open_run(out / f"{stem}.meta.json", meta, allow_mixed_commits, workers)
    stamp = {"run_id": meta["run_id"], "precision": meta["precision"],
             "git_commit": meta["starts"][-1]["git_commit"]}
    rec_path = out / f"{stem}.jsonl"
    repair_tail(rec_path)
    done = done_pairs(rec_path)
    stops = stop_ids(tok)
    print(f"[t12] {meta['task']} {meta['half']}: {len(records)} problems, {len(configs)} "
          f"configurations, {len(done)} records already done (run {meta['run_id']}), "
          f"{workers} worker(s)", flush=True)
    t_all, n_new = time.time(), 0
    todo, lock, stop = iter(records), threading.Lock(), threading.Event()
    with rec_path.open("a", encoding="utf-8") as fh:
        def one(d: int, key: str, cfg: dict, policy) -> dict:
            if hasattr(policy, "log"):
                policy.log = []
            rec = {"config": key, **cfg, "task": meta["task"], "doc_id": d, **stamp}
            try:
                g = generate(model, prompts[d], policy, stops, meta["gen_length"],
                             meta["block_length"])
            except (FloatingPointError, MemoryError, RuntimeError) as exc:
                oom = "out of memory" in str(exc).lower()
                if isinstance(exc, RuntimeError) and not oom:
                    raise
                if workers > 1 and not isinstance(exc, FloatingPointError):
                    # The other worker's memory may be the cause: not a failure of this setting.
                    raise SystemExit(f"out of memory with {workers} workers on problem {d}, {key}: "
                                     f"resume the run with --workers 1") from exc
                _free_cuda()
                rec.update({"completion": None, "error": f"{type(exc).__name__}: {exc}"})
            else:
                text = tok.decode(g["completion_ids"], skip_special_tokens=True)
                rec.update({"completion": cut_at_strings(text, until), **g, "error": None})
            if getattr(policy, "log", None) is not None:
                rec["c3a_steps"] = policy.log
            return rec

        def work(policies) -> None:
            nonlocal n_new
            try:
                while not stop.is_set():
                    with lock:
                        r = next(todo, None)
                    if r is None:
                        return
                    d = int(r["doc_id"])
                    for key, cfg, policy in policies:
                        if (key, d) in done:
                            continue
                        if stop.is_set():
                            return
                        line = json.dumps(one(d, key, cfg, policy)) + "\n"
                        with lock:
                            fh.write(line)
                            fh.flush()
                            os.fsync(fh.fileno())
                            n_new += 1
            except BaseException:
                stop.set()                     # the others finish their record and stop
                raise

        if workers == 1:
            work(grids[0])
        else:
            with ThreadPoolExecutor(workers) as pool:
                jobs = [pool.submit(work, g) for g in grids]
            for j in jobs:
                j.result()
    print(f"[t12] {n_new} new records in {time.time() - t_all:.0f} s -> {rec_path}", flush=True)
    return rec_path


def _free_cuda() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="llada-8b-instruct")
    ap.add_argument("--model-path", default=None, help="a local copy of the pinned checkpoint")
    ap.add_argument("--precision", default="fp16", help="fp16 (default; Ada and the calibrator's "
                                                        "traces) or bf16 (A100 only)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--device-map", default=None, choices=["auto"])
    ap.add_argument("--max-memory", default=None, help="e.g. 0=9GiB,1=9GiB (Ada, fp16)")
    ap.add_argument("--task", required=True, choices=sorted(TASKS))
    ap.add_argument("--task-jsonl", default=None, help="the task file (default: the pinned hub revision)")
    ap.add_argument("--manifest", default=None, help="the committed task split, for --half fit/report")
    ap.add_argument("--half", choices=["fit", "report", "all"], required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N problems of the half (0 = all)")
    ap.add_argument("--doc-ids", default=None, help="JSON list of problems to keep (before --limit)")
    ap.add_argument("--prompt", choices=PROMPTS, default="chat",
                    help="chat: the traces' zero-shot chat prompt (the sweep); lmeval: lm-eval's "
                         "few-shot context in one chat turn (the sanity check)")
    ap.add_argument("--fewshot", type=int, default=5, help="examples for --prompt lmeval")
    ap.add_argument("--fewshot-jsonl", default=None,
                    help="the few-shot pool (GSM8K train split; default: the pinned hub revision)")
    ap.add_argument("--configs", default=None, help="policy grid JSON (required for a sweep)")
    ap.add_argument("--osdt-schedule", default=None,
                    help="OSDT's thresholds, from --profile-osdt; required if the grid has osdt")
    ap.add_argument("--profile-osdt", default=None, metavar="OUT",
                    help="run OSDT's Phase 1 on the first selected problem (--half fit), write "
                         "its thresholds to OUT and stop")
    ap.add_argument("--calibrator", action="append", default=None,
                    help="frozen C3a / C3b calibrator (artifacts/c3/...); repeat for one per kind")
    ap.add_argument("--clamp", action="store_true",
                    help="C3a: clamp state features to the calibrator's fit-half range")
    ap.add_argument("--unigram-docs", default=None,
                    help="background text for PC-Sampler's p_D (reserve docs; never scored)")
    ap.add_argument("--gen-length", type=int, default=256)
    ap.add_argument("--block-length", type=int, default=32)
    ap.add_argument("--workers", type=int, default=1,
                    help="problems decoded at a time, by threads that share the model; 2 when it lies over two "
                         "GPUs.  The records are those of 1, but their seconds no longer time a decoder")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--allow-mixed-commits", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if a.half != "fit" and a.task.endswith("-train"):
        raise SystemExit(f"{a.task} is fitting data only: use --half fit")
    if a.workers < 1:
        raise SystemExit("--workers must be at least 1")
    if a.half != "all" and not a.manifest:
        raise SystemExit("--half fit/report needs --manifest")
    if (a.configs is None) == (a.profile_osdt is None):
        raise SystemExit("give exactly one of --configs (a sweep) or --profile-osdt")
    if a.profile_osdt and a.task == "humaneval":
        raise SystemExit("HumanEval has no fitting data: profile OSDT on mbpp-train")
    if a.profile_osdt and (not a.limit or a.num_shards != 1):
        raise SystemExit("--profile-osdt writes one schedule per problem: give --limit, unsharded")
    if a.profile_osdt and a.half != "fit":
        raise SystemExit("--profile-osdt needs --half fit: it sets the policy's thresholds")
    if a.prompt == "lmeval" and a.task not in LMEVAL:
        raise SystemExit(f"--prompt lmeval is defined for {sorted(LMEVAL)} only")

    # Before the model is loaded: a manifest or a calibrator of other data than this task's.
    if a.manifest:
        load_split(a.manifest, a.task)
    check_calibrators(a.calibrator, a.task, a.half, a.model, a.block_length, a.gen_length)

    from c3.data.tasks import load_task
    from c3.traces.models import build_model, parse_max_memory, set_deterministic

    det = set_deterministic(0)
    tasks = load_task(a.task, a.task_jsonl)
    if a.doc_ids:
        tasks = keep_listed(tasks, a.doc_ids, a.task)
    records = select_records(tasks, a.manifest, a.half, a.limit, a.shard, a.num_shards,
                             a.task.endswith("-train"))
    configs = load_configs(a.configs) if a.configs else []
    log_freq = None
    calibrators = load_calibrators(a.calibrator)
    if a.configs:                                            # before the model loads
        check_grid_inputs(a.configs, {
            "task": a.task, "half": a.half, "model": a.model,
            **calibrator_meta(a.calibrator, calibrators),
            "osdt_schedule_sha256": sha256_file(a.osdt_schedule) if a.osdt_schedule else None})
    t_load = time.perf_counter()
    model = build_model(a.model, a.precision, path=a.model_path, device=a.device,
                        device_map=a.device_map, max_memory=parse_max_memory(a.max_memory))
    t_load = time.perf_counter() - t_load
    tok = model.tokenizer
    if any(c["policy"] == "pc_sampler" for c in configs) and a.unigram_docs:
        from c3.data.fineweb import tokenize_documents
        from c3.decode.policies import unigram_log_freq
        bg = tokenize_documents(a.unigram_docs, tok, 256)
        log_freq = unigram_log_freq([ids for _, ids in bg], int(model.vocab_size))

    until = None
    if a.prompt == "lmeval":
        ctx = lmeval_shard_contexts(a, tasks, records)
        prompts = {d: lmeval_prompt(c, tok) for d, c in ctx.items()}
        until = list(LMEVAL[a.task]["until"])
        prompt_id = {"format": "lmeval", "fewshot": a.fewshot, "seed": LMEVAL[a.task]["seed"],
                     "until": until,
                     "pool_sha256": sha256_file(a.fewshot_jsonl) if a.fewshot_jsonl else "hub"}
    else:
        prompts = {int(r["doc_id"]): task_prompt(a.task, r, tok) for r in records}
        prompt_id = {"format": "chat", "fewshot": 0}

    meta = {"label": a.label, "model": a.model, "precision": a.precision,
            "model_revision": getattr(model, "revision", None), "model_load_seconds": t_load,
            "task": a.task, "task_jsonl": a.task_jsonl,
            "task_jsonl_sha256": sha256_file(a.task_jsonl) if a.task_jsonl else None,
            "manifest": a.manifest, "manifest_sha256": sha256_file(a.manifest) if a.manifest else None,
            "half": a.half, "limit": a.limit, "shard": a.shard, "num_shards": a.num_shards,
            "doc_ids": [int(r["doc_id"]) for r in records], "doc_ids_file": a.doc_ids,
            "doc_ids_file_sha256": sha256_file(a.doc_ids) if a.doc_ids else None,
            "gen_length": a.gen_length, "block_length": a.block_length, "decoding": "greedy",
            "prompt": prompt_id, "stop_ids": sorted(stop_ids(tok)),
            "configs": configs, "configs_path": a.configs,
            "configs_sha256": sha256_file(a.configs) if a.configs else None,
            **calibrator_meta(a.calibrator, calibrators),
            "c3a_clamp": bool(a.clamp),
            "pc_sampler_variant": "full" if log_freq is not None else "position-only",
            "deterministic": det, "provenance": provenance(with_gpu=True)}
    if a.profile_osdt:
        # One schedule per selected problem (--limit): the first is the baseline's, the others show
        # how much it depends on the problem (deviation 32).  A schedule that exists is kept.
        for rec, path in zip(records, profile_paths(a.profile_osdt, len(records))):
            if path.exists():
                print(f"[t12] {path} exists: kept", flush=True)
                continue
            d = profile_osdt_file(model, rec, prompts[int(rec["doc_id"])], meta, path)
            print(f"[t12] OSDT schedule from problem {d['doc_id']}: {d['schedule']} -> {path}", flush=True)
        return 0
    osdt = None
    if a.osdt_schedule:
        osdt = load_osdt_schedule(a.osdt_schedule, meta, a.manifest, a.half)
        meta.update(osdt_schedule=a.osdt_schedule,
                    osdt_schedule_sha256=sha256_file(a.osdt_schedule))
    run_sweep(model, tok, records, prompts, configs, Path(a.out_dir),
              f"t12.shard{a.shard}of{a.num_shards}", meta, calibrators, log_freq, a.clamp,
              until, a.allow_mixed_commits, osdt, a.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
