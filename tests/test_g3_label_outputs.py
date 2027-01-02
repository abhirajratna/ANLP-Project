"""Deviation 34 in the paper: the committed table and macros are the comparison's own numbers, and the text may say what it says."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import g3_label_outputs as L
from test_g3_paper_outputs import columns_agree

FILES = sorted((ROOT / "artifacts" / "c3").glob("g3_safe_label_*-train.json"))


def test_committed_files_are_up_to_date(tmp_path):
    assert len(FILES) == 4
    assert L.main([*map(str, FILES), "--out-dir", str(tmp_path)]) == 0
    assert {p.name for p in tmp_path.iterdir()} == {"g3_labels.tex", "macros_g3_labels.tex"}
    for p in tmp_path.iterdir():
        assert p.read_bytes() == (ROOT / "artifacts" / "c3" / "g3" / p.name).read_bytes(), p.name


def test_numbers_are_those_of_deviation_34():
    """Against the table in prereg/deviations.md, which was typed from the same files by another route."""
    cells = dict(map(L.read, FILES))
    tex = L.table(cells)
    columns_agree(tex)
    text = (ROOT / "prereg" / "deviations.md").read_text(encoding="utf-8")
    names = ("raw threshold", "plain label, cutoff", "strict label, cutoff", "C3b: plain label, budget", "strict label, budget", "top-k")
    rows = [next(re.findall(r"\d+\.\d", r.split("|", 2)[2]) for r in text.splitlines() if r.strip().startswith(f"| {n}")) for n in names]
    for i, cell in enumerate(("LLaDA GSM8K", "LLaDA MBPP", "Dream GSM8K", "Dream MBPP")):
        row = next(r for r in tex.splitlines() if r.startswith(cell)).split(" & ")
        for got, want in zip(row[2:8], rows):
            assert 100 * float(got.strip("$")) == pytest.approx(float(want[i]), abs=.051)
    assert "$0.099$ {\\scriptsize[$0.093$, $0.105$]}" in next(r for r in tex.splitlines() if r.startswith("LLaDA GSM8K"))


def test_the_text_may_say_what_it_says():
    """The budget is worse than the cutoff with either label, and the strict label never helps the budget, in every cell.  The
    raw threshold is ahead of the plain cutoff on LLaDA and behind on Dream, with intervals that exclude 0."""
    for n, d in map(L.read, FILES):
        s = {r: L.share(d, r) for r in L.RULES}
        assert s["c3b"] > s["plain_each"] and s["safe_budget"] > s["safe_each"] and s["safe_budget"] > s["c3b"]
        assert s["topk"] == max(s.values())
        lo, hi = d["threshold_minus"]["plain_each"]["both"][1]
        assert hi < 0 if n.startswith("llada") else lo > 0


def test_other_files_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="not a comparison"):
        L.read(next((ROOT / "artifacts" / "c3").glob("g3_*_c3b-gsm8k-train.json")))
    with pytest.raises(SystemExit, match="two files"):
        L.main([str(FILES[0]), str(FILES[0]), "--out-dir", str(tmp_path)])
    d = json.loads(FILES[0].read_text(encoding="utf-8"))
    d["missing_docs"] = {"x": 1}
    (tmp_path / "m.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="missing"):
        L.read(tmp_path / "m.json")
