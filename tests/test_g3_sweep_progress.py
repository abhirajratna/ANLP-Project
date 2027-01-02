"""The progress report of the sweep: it counts, finds what is wrong, and never shows an answer."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g3_sweep_progress as P

CELL = "dream-7b-instruct_gsm8k"
GRID = ROOT / "prereg" / f"g3_grid_{CELL}.json"
META = next((ROOT / "artifacts" / "t12" / "g3knobs-dream-7b-instruct-gsm8k-train").glob("*.meta.json"))


@pytest.fixture
def run(tmp_path):
    """Two of the eight parts, 40 and 2 problems done with every setting, at the speeds that the grid aims at."""
    grid, folder = json.loads(GRID.read_text(encoding="utf-8")), tmp_path / "g3-sweep-dream-7b-instruct-gsm8k"
    folder.mkdir()
    meta = json.loads(META.read_text(encoding="utf-8"))
    speed = {q["config_key"]: q.get("achieved_tokens_per_step") or q["target_tokens_per_step"] for q in grid["picks"]}
    keys = [c if isinstance(c, str) else f"{c['policy']}[{','.join(f'{k}={c[k]}' for k in sorted(c) if k != 'policy')}]" for c in grid["configs"]]
    for shard, n in ((0, 40), (1, 2)):
        ids = list(range(shard, 1319, 8))
        meta.update(task="gsm8k", half="all", limit=0, doc_ids_file=None, shard=shard, num_shards=8, doc_ids=ids, pc_sampler_variant="full",
                    configs_sha256=hashlib.sha256(GRID.read_bytes()).hexdigest(), starts=[{"git_commit": "a" * 40, "git_dirty": False}])
        (folder / f"t12.shard{shard}of8.meta.json").write_text(json.dumps(meta))
        (folder / f"t12.shard{shard}of8.jsonl").write_text("".join(json.dumps(
            {"config": k, "doc_id": d, "run_id": "x", "n_forward": round(256 / speed.get(k, 4)), "seconds": 9., "error": None, "completion": "SECRET 42"}) + "\n"
            for d in ids[:n] for k in keys))
    return folder


def change(path, **new):
    x = json.loads(path.read_text())
    x.update(new)
    path.write_text(json.dumps(x))


def test_a_healthy_cell(run, capsys):
    with (run / "t12.shard1of8.jsonl").open("a") as fh:
        fh.write('{"config": "c3b[be')                                # the line being written
    assert P.main([str(run)]) == 0
    out = capsys.readouterr().out
    assert "1428 of 44846 records (3%), 2 of 8 parts started, commit aaaaaaaa" in out and "part 0 of 8: 1360 of 5610 records, 3.4 h, about 11 h left" in out
    assert "c3b[adj=0.0,beta=0.5]" in out and "off" not in out and "nothing is wrong" in out
    assert "SECRET" not in out and "completion" not in P.FIELDS


@pytest.mark.parametrize("new,says", [
    ({"half": "report"}, "half is 'report'"), ({"limit": 50}, "limit is 50"), ({"doc_ids_file": "x.json"}, "doc_ids_file is"), ({"pc_sampler_variant": "position-only"}, "pc_sampler_variant"), ({"configs_sha256": "0"}, "configs_sha256"),
    ({"osdt_schedule_sha256": "0"}, "osdt_schedule_sha256"), ({"block_length": 64}, "block_length differs"), ({"num_shards": 4}, "num_shards differs"),
    ({"starts": [{"git_commit": "b" * 40, "git_dirty": False}]}, "more than one commit"), ({"starts": [{"git_commit": "a" * 40, "git_dirty": True}]}, "uncommitted")])
def test_a_part_with_other_settings_is_reported(run, capsys, new, says):
    change(run / "t12.shard1of8.meta.json", **new)
    assert P.main([str(run)]) == 1
    assert says in capsys.readouterr().out


def test_errors_a_repeated_problem_and_a_wrong_speed_are_reported(run, capsys):
    f = run / "t12.shard0of8.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    for r in rows:
        if r["config"] == "threshold[tau=0.456]":
            r["n_forward"] *= 2
    rows[0].update(error="OutOfMemoryError: CUDA out of memory", n_forward=None, seconds=None)
    f.write_text("".join(json.dumps(r) + "\n" for r in [*rows, rows[1]]))
    assert P.main([str(run)]) == 1
    out = capsys.readouterr().out
    assert "errors: {'OutOfMemoryError': 1}" in out and "decoded twice" in out and out.count("<- off") == 1


def test_a_line_broken_in_the_middle_stops_it(run):
    f = run / "t12.shard0of8.jsonl"
    f.write_text("{broken\n" + f.read_text())
    with pytest.raises(SystemExit, match="line 1 is broken"):
        P.main([str(run)])
