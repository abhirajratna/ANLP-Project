"""The table of OSDT's five schedules: the committed one is current, and a run with another schedule is refused."""
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g3_osdt_outputs as Q
from test_g3_paper_outputs import columns_agree

T12 = ROOT / "artifacts" / "t12"
DREAM = ("dream-7b-instruct", "gsm8k-train")


@pytest.fixture(autouse=True)
def at_root(monkeypatch):
    monkeypatch.chdir(ROOT)


def test_committed_files_are_up_to_date(tmp_path):
    assert Q.main(["--speeds", str(T12), "--out-dir", str(tmp_path)]) == 0
    for p in tmp_path.iterdir():
        assert p.read_bytes() == (ROOT / "artifacts" / "c3" / "g3" / p.name).read_bytes(), p.name


def test_the_table_has_the_problems_of_deviation_32():
    r = Q.read(T12)
    columns_agree(Q.table(r))
    assert {k: [x["problem"] for x in v] for k, v in r.items()} == {
        (m, t): ids for m in Q.MODEL for t, ids in (("gsm8k-train", [0, 1, 2, 3, 4]), ("mbpp-train", [0, 2, 3, 4, 5]))}
    assert all(len(x["cutoffs"]) == 8 and all(0 < c <= 1 for c in x["cutoffs"]) for v in r.values() for x in v)
    slow, fast, n = r[DREAM][0]["speeds"]
    assert n == 50 and 2.1 < slow < 2.2 and 31 < fast <= 32


def copy_as(folder, n, digest):
    """The first schedule's run of Dream on GSM8K, OSDT's settings only, as a run of the n-th schedule."""
    run = folder / f"g3osdt-{'-'.join(DREAM)}-p{n}"
    shutil.copytree(T12 / f"g3knobs-{'-'.join(DREAM)}", run)
    meta = next(run.glob("*.meta.json"))
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "osdt_schedule_sha256": digest}))
    f = next(run.glob("t12.shard*.jsonl"))
    f.write_text("".join(x + "\n" for x in f.read_text().splitlines() if '"osdt[' in x))


def test_all_five_give_the_range_and_another_schedule_is_refused(tmp_path):
    shutil.copytree(T12 / f"g3knobs-{'-'.join(DREAM)}", tmp_path / f"g3knobs-{'-'.join(DREAM)}")
    for n in range(2, 6):
        copy_as(tmp_path, n, Q.sha256_file(Q.schedule(*DREAM, n)))
    m = dict(Q.macros(Q.read(tmp_path)))
    assert m == {"DreamGsmSlowest": "2.2", "DreamGsmSlowestMin": "2.2", "DreamGsmSlowestMax": "2.2", "DreamGsmReachFour": "5"}
    shutil.rmtree(tmp_path / f"g3osdt-{'-'.join(DREAM)}-p5")
    copy_as(tmp_path, 5, Q.sha256_file(Q.schedule(*DREAM, 4)))
    with pytest.raises(SystemExit, match=re.escape("not decoded with g3_osdt_dream-7b-instruct_gsm8k-train_p5.json")):
        Q.read(tmp_path)
