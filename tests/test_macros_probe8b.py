"""The appendix numbers of the 8B probe run: scripts/macros_probe8b.py on the committed grids."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts" / "probe" / "results"
NEWCOMMAND = re.compile(r"^\\newcommand\{\\([^}]*)\}\{(.*)\}$", re.M)


def run(out: Path) -> dict:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "macros_probe8b.py"), "--out", str(out)],
                   check=True, capture_output=True, text=True, cwd=ROOT)
    return dict(NEWCOMMAND.findall(out.read_text()))


def cells(tag: str) -> dict:
    d = json.loads((RESULTS / f"grid_llada-8b-base-{tag}.json").read_text())
    return {(c["rule"], c["k"], c["rho"]): c for c in d["cells"]}


def test_numbers_match_the_grids_and_references(tmp_path):
    m = run(tmp_path / "m.tex")
    shot0, shot8 = cells("shot0"), cells("shot8")
    for word, arm in (("ZeroShot", shot0), ("Shot", shot8)):
        b = [c["B"]["mean"] for c in arm.values()]
        assert m[f"CTwoLladaProbeB{word}Min"] == f"{min(b):.1f}"
        assert m[f"CTwoLladaProbeB{word}Max"] == f"{max(b):.1f}"
    assert m["CTwoLladaProbeBSlotShot"] == f"{shot8['confidence', 1, 0.0]['B_per_field']['mean']:.3f}"
    assert m["CTwoLladaProbeASlotKEightRhoOne"] == \
        f"{shot8['confidence', 8, 1.0]['A_per_field']['mean']:.3f}"
    # the two references and the copy count, as abhiraj's review computed them independently
    assert m["CTwoLladaProbeBSlotUniform"] == "0.285"
    assert m["CTwoLladaProbeBSlotReader"] == "0.115"
    assert m["CTwoLladaProbeNCopies"] == "36"
    assert m["CTwoLladaProbeNInstances"] == "1{,}000"
    assert m["CTwoLladaProbeShots"] == "8"


def test_committed_file_is_current(tmp_path):
    run(tmp_path / "m.tex")
    assert (tmp_path / "m.tex").read_text() == \
        (ROOT / "artifacts" / "probe" / "macros_probe8b.tex").read_text()
