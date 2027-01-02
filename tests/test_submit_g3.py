"""Which jobs ``submit_g3.sh sweep`` asks Slurm for, from a dry run in a small repository of its own."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from shell_helpers import BASH, needs_bash

ROOT = Path(__file__).resolve().parents[1]
MODELS, TASKS = ("llada-8b-instruct", "dream-7b-instruct"), ("gsm8k", "mbpp", "humaneval")
pytestmark = needs_bash


@pytest.fixture(scope="module")
def sweep(tmp_path_factory):
    repo = tmp_path_factory.mktemp("repo")
    (repo / "slurm").mkdir()
    shutil.copy(ROOT / "slurm" / "submit_g3.sh", repo / "slurm")
    files = [f"artifacts/c3/g3_{m}_fp16_{k}-{t}-train.json" for m in MODELS for k in ("c3a", "c3b", "c3bstrict") for t in TASKS[:2]]
    files += [f"artifacts/c3/g3_osdt_{m}_{t}-train.json" for m in MODELS for t in TASKS[:2]]
    files += [f"prereg/g3_grid_{m}_{t}.json" for m in MODELS for t in TASKS]
    for f in files:
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        (repo / f).write_text('{"published": {}}\n')
    for c in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", *c], cwd=repo, check=True, capture_output=True)

    def run(**env):
        """{job name: (array, shards)} and the finished process."""
        given = " ".join(f"{k}={v!r}" for k, v in {"C3_REPO": ".", "DRY_RUN": "1", **env}.items())
        r = subprocess.run([BASH, "-c", f"unset C3_MODELS C3_TASKS C3_PARTS C3_SHARDS; {given} bash slurm/submit_g3.sh sweep"],
                           cwd=repo, capture_output=True, text=True, encoding="utf-8")
        return {n: (a, int(s)) for a, n, s in re.findall(r"--array=(\S+) --job-name=c3-g3-sweep-(\S+) .*?C3_NUM_SHARDS=(\d+)", r.stdout)}, r
    return run


def test_one_model_fits_the_twenty_jobs_of_an_account(sweep):
    jobs, r = sweep(C3_MODELS=MODELS[1])
    assert r.returncode == 0, r.stderr
    assert jobs == {f"{MODELS[1]}-gsm8k": ("0-7", 8), f"{MODELS[1]}-mbpp": ("0-3", 4), f"{MODELS[1]}-humaneval": ("0-3", 4)}
    both, _ = sweep()
    assert {n.rsplit("-", 1)[0] for n in both} == set(MODELS) and len(both) == 6


def test_the_parts_of_one_cell_keep_the_number_of_shards(sweep):
    jobs, _ = sweep(C3_MODELS=MODELS[0], C3_TASKS="gsm8k", C3_PARTS="4-7")
    assert jobs == {f"{MODELS[0]}-gsm8k": ("4-7", 8)}
    jobs, _ = sweep(C3_MODELS=MODELS[0], C3_TASKS="gsm8k", C3_PARTS="0,2", C3_SHARDS="3")
    assert jobs == {f"{MODELS[0]}-gsm8k": ("0,2", 3)}


@pytest.mark.parametrize("env", [{}, {"C3_MODELS": MODELS[0]}, {"C3_TASKS": "gsm8k"}])
def test_parts_of_more_than_one_cell_are_refused(sweep, env):
    jobs, r = sweep(C3_PARTS="0-3", **env)
    assert r.returncode == 1 and not jobs and "C3_PARTS is for one cell" in r.stderr
