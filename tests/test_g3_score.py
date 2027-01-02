"""The order of deviation 33: every cell complete, every speed read, whatever the main test refuses refused; then the scores."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g3_main_test as G
import g3_score as S
from c3.provenance import sha256_file
from test_g3_main_test import EVERY, N, SPEED, law, make_cell

ALL = [f"g3-sweep-{m}-{t}" for m in G.MODELS for t in G.SIZE]


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """(run, log, speeds): made-up cells without verdicts in place of the runs, and a log of what was called, in order."""
    log, speeds = [], {}
    splits = {t: {d: d % 2 for d in range(n)} for t, n in N.items()}
    (tmp_path / "tasks").mkdir()
    for t in G.SIZE:
        (tmp_path / "tasks" / f"{t}_test.jsonl").write_text(t)
    sha = {t: sha256_file(tmp_path / "tasks" / f"{t}_test.jsonl") for t in G.SIZE}
    (tmp_path / "manifest.json").write_text(json.dumps({"tasks": [{"task": t, "sha256": x} for t, x in sha.items()]}))

    def load_cell(run, grid, verdicts_path=None):
        name = Path(run).name
        kind, m, t = name.split("-", 2)[1], *name.split("-", 2)[2].rsplit("-", 1)
        log.append(f"read {name}")
        c = make_cell(m, t, law, speed=speeds.get(name, {**EVERY, **SPEED}), n=164 if t == "humaneval" else None)
        c["right"] = np.full_like(c["right"], np.nan)
        return {**c, "kind": kind, "inputs": {"task_jsonl_sha256": speeds.get("decoded from", sha)[t]}, "apart": {"keys": [], "right": np.empty((0, len(c["docs"]))), "nfe": np.empty((0, len(c["docs"]))),
                                             "after_end": np.empty((0, len(c["docs"]))), "levels": [], "published": []}}

    def join(cell, extra):
        assert (cell["kind"], extra["kind"]) == ("sweep", "extra")
        return cell

    def score(args):
        log.append(f"score {Path(args[0]).name}")
        assert args[args.index("--task-jsonl") + 1].endswith("_test.jsonl")
        Path(args[args.index("--per-record") + 1]).write_text("{}\n")

    def main_test(args):
        log.append("main test")
        speeds["args"] = args
        return 0

    monkeypatch.setattr(G, "load_cell", load_cell)
    monkeypatch.setattr(G, "join", join)
    monkeypatch.setattr(S.score_t12, "main", score)
    monkeypatch.setattr(G, "main", main_test)
    monkeypatch.setattr(S, "load_split", lambda p, t: splits[t])

    def run(*more):
        return S.main(["--runs", str(tmp_path), "--tasks", str(tmp_path / "tasks"),
                       "--task-manifest", str(tmp_path / "manifest.json"), "--out", str(tmp_path / "r.json"), *more])
    return run, log, speeds


def test_every_speed_is_read_before_any_answer_is_scored(bench, tmp_path):
    run, log, speeds = bench
    assert run() == 0
    assert log == [f"read {x}" for x in ALL] + [f"score {x}" for x in ALL] + ["main test"]
    args = speeds["args"]
    assert args.count("--cell") == 6 and "--extra" not in args and "--without" not in args
    assert args[1:4] == [str(tmp_path / ALL[0]), str(Path("prereg/g3_grid_llada-8b-instruct_gsm8k.json")), str(tmp_path / f"{ALL[0]}.verdicts.jsonl")]
    log.clear()                                              # a stopped job goes on: its verdicts are kept
    (tmp_path / f"{ALL[2]}.verdicts.jsonl").unlink()
    assert run() == 0 and [x for x in log if x.startswith("score")] == [f"score {ALL[2]}"]
    (tmp_path / "r.json").write_text("{}")
    with pytest.raises(SystemExit, match="scored once"):
        run()


def test_a_missed_target_stops_the_scoring_until_its_extra_run_is_there(bench, tmp_path):
    run, log, speeds = bench
    name = "g3-sweep-dream-7b-instruct-mbpp"
    speeds[name] = {**EVERY, **SPEED, "threshold": (1.5, 2.5, 4.0, 6.0)}
    with pytest.raises(SystemExit, match="C3_TASKS=mbpp submit_g3.sh extra dream-7b-instruct"):
        run()
    assert log == [f"read {x}" for x in ALL]
    more = tmp_path / "g3-extra-dream-7b-instruct-mbpp"
    more.mkdir()
    with pytest.raises(SystemExit, match="no t12.shard"):
        run()
    (more / "t12.shard0of4.meta.json").write_text(json.dumps({"configs_path": "/home2/another/c3/prereg/more.json"}))
    log.clear()
    assert run() == 0 and len([x for x in log if x.startswith("score")]) == 7
    i = speeds["args"].index("--extra")
    assert speeds["args"][i + 1:i + 4] == [str(more), str(Path("prereg/more.json")), f"{more}.verdicts.jsonl"]
    there = tmp_path / "there.json"
    there.write_text("{}")
    (more / "t12.shard0of4.meta.json").write_text(json.dumps({"configs_path": str(there)}))
    assert run() == 0 and speeds["args"][speeds["args"].index("--extra") + 2] == str(there)


def test_humaneval_gets_no_extra_setting(bench, tmp_path):
    run, log, speeds = bench
    speeds["g3-sweep-llada-8b-instruct-humaneval"] = {**EVERY, **SPEED, "threshold": (1.5, 2.5, 4.0, 6.0)}
    assert run() == 0 and log[-1] == "main test"
    (tmp_path / "g3-extra-llada-8b-instruct-humaneval").mkdir()
    log.clear()
    with pytest.raises(SystemExit, match="humaneval is in no test, so deviation 33"):
        run()
    assert not [x for x in log if not x.startswith("read")]


def test_an_extra_run_without_a_missed_speed_is_refused(bench, tmp_path):
    run, log, speeds = bench
    (tmp_path / "g3-extra-dream-7b-instruct-mbpp").mkdir()
    with pytest.raises(SystemExit, match="g3-extra-dream-7b-instruct-mbpp: C3b and the threshold reach 4 and 8 without it"):
        run()
    assert not [x for x in log if not x.startswith("read")]


def test_the_task_files_are_checked_before_any_score(bench, tmp_path):
    run, log, speeds = bench
    (tmp_path / "tasks" / "humaneval_test.jsonl").unlink()
    (tmp_path / "tasks" / "mbpp_test.jsonl").write_text("another")
    with pytest.raises(SystemExit) as e:
        run()
    assert "humaneval_test.jsonl is missing" in str(e.value) and "mbpp_test.jsonl is not the file of" in str(e.value)
    assert "gsm8k" not in str(e.value) and log == [f"read {x}" for x in ALL]
    # a cell that cannot be had needs no file
    (tmp_path / "tasks" / "mbpp_test.jsonl").write_text("mbpp")
    lost = [x for m in G.MODELS for x in ("--without", m, "humaneval", "lost")]
    assert run(*lost) == 0 and len([x for x in log if x.startswith("score")]) == 4


def test_a_run_decoded_from_another_task_file_is_refused(bench):
    run, log, speeds = bench
    speeds["decoded from"] = {"gsm8k": "0" * 64, **{t: "1" * 64 for t in ("mbpp", "humaneval")}}
    with pytest.raises(SystemExit, match="dream-7b-instruct on humaneval was decoded from another task file"):
        run()
    assert not [x for x in log if x.startswith("score")]


def test_what_the_main_test_refuses_is_refused_before_the_scores(bench):
    run, log, speeds = bench
    speeds["g3-sweep-dream-7b-instruct-gsm8k"] = {**EVERY, **SPEED, "c3b": (2.0, 4.0, 8.0)}
    with pytest.raises(SystemExit, match="3 settings of c3b"):
        run()
    assert not [x for x in log if x.startswith("score")]


def test_a_missing_cell_is_named_and_passed_on(bench):
    run, log, speeds = bench
    assert run("--without", "dream-7b-instruct", "mbpp", "lost", "--without", "dream-7b-instruct", "humaneval", "lost") == 0
    assert len([x for x in log if x.startswith("read")]) == 4 and speeds["args"].count("--cell") == 4
    i = speeds["args"].index("--without")                    # HumanEval is in no test, so the main test does not ask for it
    assert speeds["args"][i:i + 4] == ["--without", "dream-7b-instruct", "mbpp", "lost"] and speeds["args"].count("--without") == 1
