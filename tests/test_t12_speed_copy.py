"""The public copy of a run gives the same speeds and cannot be scored."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import c3b_dev as D
import pick_knobs as K
import t12_speed_copy as C
from test_c3b_dev import SMALL, _speed, bench  # noqa: F401  (a fixture)
from c3.provenance import sha256_file


def test_same_grid_and_no_answers(bench, tmp_path):
    fail = {(K.config_key(SMALL[0]), 3)}
    run, out = bench("small", SMALL, _speed, docs=list(range(20)), limit=20, fail=fail), tmp_path / "copy"
    assert C.main([str(run), str(out)]) == 0
    assert D.make_grid(out) == D.make_grid(run)
    rows = [json.loads(x) for x in (out / "t12.shard0of1.jsonl").read_text().splitlines()]
    assert len(rows) == 20 * len(SMALL) and sum(r["error"] is not None for r in rows) == 1
    assert all(set(r) <= set(C.KEEP) for r in rows) and "####" not in (out / "t12.shard0of1.jsonl").read_text()
    source = json.loads((out / "source.json").read_text())
    assert source["fields_left_out"] == ["completion"] and source["n_records"] == {"t12.shard0of1.jsonl": len(rows)}
    assert source["original_sha256"] == {p.name: sha256_file(p) for p in run.iterdir()}
    with pytest.raises(SystemExit, match="exists"):
        C.main([str(run), str(out)])


def test_nothing_about_the_answer_is_on_the_list():
    told = {"completion", "generated_ids", "completion_ids", "stop_index", "stopped", "commit_ell", "commit_step",
            "commit_pi", "c3a_steps", "correct", "extracted", "answer"}
    assert not told & set(C.KEEP)


def test_a_run_without_meta_or_with_a_torn_line_is_refused(bench, tmp_path):
    run = bench("small", SMALL[:1], _speed, docs=[0, 1], limit=2)
    records = run / "t12.shard0of1.jsonl"
    whole = records.read_text()
    records.write_text(whole[:-9])
    with pytest.raises(json.JSONDecodeError):
        C.main([str(run), str(tmp_path / "a")])
    records.write_text(whole)
    (run / "t12.shard0of1.meta.json").unlink()
    with pytest.raises(SystemExit, match="without its meta"):
        C.main([str(run), str(tmp_path / "b")])
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()
