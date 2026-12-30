#!/usr/bin/env python3
"""The published C1 result files, small enough to commit.

    python scripts/slim_c1_results.py --out artifacts/c1/published        # from Hugging Face
    python scripts/slim_c1_results.py --local <results root> --out artifacts/c1/corrected/<tag>

Each ``results.json`` is 0.1 to 1.5 GB because it stores the fitted calibrators' tables; nothing
in the paper reads them.  Without ``--local`` this downloads every result file that
``paper/tables/c1/c1_sources.json`` lists, one at a time, checks it against the sha256 recorded
there, drops ``by_mask_kind.*.calibrators`` and writes the rest under ``--out`` with the same
relative path.  ``slim_manifest.json`` records the sha256 of every source and output.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from c3.provenance import collect as provenance, sha256_file  # noqa: E402

REPO = "ANLP-project/c3-traces-8b"


def slim(src: Path, dst: Path) -> None:
    data = json.loads(src.read_text())
    for r in (data.get("by_mask_kind") or {}).values():
        r.pop("calibrators", None)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(data, indent=1, default=float) + "\n", encoding="utf-8")


def fetch(rel: str, tmp: Path) -> Path:
    """The file, or its ``.gz``: some were compressed on the Hub after the sources were recorded."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    get = lambda r: Path(hf_hub_download(REPO, r, repo_type="dataset", local_dir=str(tmp)))  # noqa: E731
    try:
        return get(rel)
    except EntryNotFoundError:
        return get(rel + ".gz")


def unzip(path: Path) -> Path:
    if path.suffix != ".gz":
        return path
    with gzip.open(path, "rb") as a, open(path.with_suffix(""), "wb") as b:
        shutil.copyfileobj(a, b)
    return path.with_suffix("")


def published(sources: Path, out: Path, scratch: str | None) -> list[dict]:
    rows = []
    for rel, s in json.loads(sources.read_text())["sources"].items():
        if "hf_path" not in s:
            continue
        with tempfile.TemporaryDirectory(dir=scratch) as t:
            got = fetch(s["hf_path"], Path(t))
            raw = unzip(got)
            want = s.get("hf_gunzipped_sha256") or s.get("hf_sha256") or s["sha256"]
            sha = sha256_file(raw)          # always of the unpacked JSON
            if sha != want:
                raise SystemExit(f"{rel}: sha256 {sha} is not the recorded {want}")
            got = raw
            slim(got, out / rel)
            rows.append({"file": rel, "source": f"hf:{REPO}/{s['hf_path']}", "source_sha256": sha,
                         "sha256": sha256_file(out / rel)})
            print(f"[slim] {rel}: {(out / rel).stat().st_size / 1e3:.0f} kB", flush=True)
    return rows


def local(root: Path, out: Path) -> list[dict]:
    rows = []
    for f in sorted(root.rglob("results.json")):
        rel = f.relative_to(root)
        slim(f, out / rel)
        rows.append({"file": rel.as_posix(), "source": rel.as_posix(), "source_sha256": sha256_file(f),
                     "sha256": sha256_file(out / rel)})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default="paper/tables/c1/c1_sources.json")
    ap.add_argument("--local", default=None, help="slim every results.json under this directory instead")
    ap.add_argument("--scratch", default=None, help="where the downloads go (default: the system's)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if (out / "slim_manifest.json").exists():
        raise SystemExit(f"{out} already holds slimmed results; name another directory")
    rows = local(Path(a.local), out) if a.local else published(Path(a.sources), out, a.scratch)
    if not rows:
        raise SystemExit("no result files found")
    (out / "slim_manifest.json").write_text(json.dumps(
        {"dropped": "by_mask_kind.*.calibrators", "files": rows, "provenance": provenance()},
        indent=1, default=str) + "\n", encoding="utf-8")
    print(f"[slim] {len(rows)} files -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
