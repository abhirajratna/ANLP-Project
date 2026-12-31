"""Slimming drops only the calibrators and refuses a file that is not the recorded one."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import slim_c1_results as S  # noqa: E402

DATA = {"label": "A", "by_mask_kind": {"uniform": {"ece": {"ece": 0.1}, "calibrators": {"big": [1] * 9}}}}


def test_local_keeps_everything_but_the_calibrators(tmp_path):
    (tmp_path / "in" / "c1" / "A").mkdir(parents=True)
    (tmp_path / "in" / "c1" / "A" / "results.json").write_text(json.dumps(DATA))
    S.main(["--local", str(tmp_path / "in"), "--out", str(tmp_path / "o")])
    assert json.loads((tmp_path / "o/c1/A/results.json").read_text()) == {
        "label": "A", "by_mask_kind": {"uniform": {"ece": {"ece": 0.1}}}}
    m = json.loads((tmp_path / "o/slim_manifest.json").read_text())
    assert m["files"][0]["file"] == "c1/A/results.json" and m["provenance"]
    with pytest.raises(SystemExit, match="already holds"):          # artefacts are append-only
        S.main(["--local", str(tmp_path / "in"), "--out", str(tmp_path / "o")])


@pytest.mark.parametrize("good", [True, False])
def test_published_checks_the_recorded_hash(tmp_path, monkeypatch, good):
    raw = json.dumps(DATA).encode()
    blob = gzip.compress(raw)
    src = tmp_path / "s.json"
    src.write_text(json.dumps({"sources": {
        "c1/A/results.json": {"hf_path": "x/results.json",
                              "hf_sha256": hashlib.sha256(raw).hexdigest() if good else "0" * 64},
        "macros/c1-A": {"sha256": "1"}}}))

    def fetch(rel, tmp):
        p = tmp / (Path(rel).name + ".gz")          # compressed on the Hub since
        p.write_bytes(blob)
        return p
    monkeypatch.setattr(S, "fetch", fetch)
    args = ["--sources", str(src), "--out", str(tmp_path / "o")]
    if good:
        S.main(args)
        assert "calibrators" not in (tmp_path / "o/c1/A/results.json").read_text()
    else:
        with pytest.raises(SystemExit):
            S.main(args)
