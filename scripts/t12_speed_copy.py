#!/usr/bin/env python3
"""A copy of a decoding run that holds its speeds and nothing about its answers, for the public repository.

    python scripts/t12_speed_copy.py RUN_DIR artifacts/t12/<name>

Each record keeps only the fields in ``KEEP``: which setting, which problem, how many forward passes, how
long, and whether it failed.  Completions, token ids, where the text stopped and the per-step records are left
out, so the copy cannot be scored.  ``c3b_dev.py grid`` and ``pick_knobs.py`` read it like the run itself.
The meta files are copied byte for byte; ``source.json`` gives the sha256 of every original file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from c3.provenance import sha256_file  # noqa: E402
from pick_knobs import KNOB_FIELDS  # noqa: E402

KEEP = ("config", *KNOB_FIELDS, "task", "doc_id", "run_id", "precision", "git_commit",
        "n_forward", "n_committed", "tokens_per_step", "seconds", "error")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args(argv)
    if a.out_dir.exists():
        raise SystemExit(f"{a.out_dir} exists; artefacts are not overwritten")
    records = sorted(a.run_dir.glob("t12.shard*.jsonl"))
    metas = [p.with_suffix(".meta.json") for p in records]
    if not records or not all(m.exists() for m in metas):
        raise SystemExit(f"{a.run_dir}: no t12.shard*.jsonl, or one without its meta.json")
    copies, left_out = {}, set()
    for p in records:                            # a line that does not parse stops the copy: the run is unfinished
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
        left_out |= {k for r in rows for k in r} - set(KEEP)
        copies[p.name] = "".join(json.dumps({k: r[k] for k in KEEP if k in r}) + "\n" for r in rows)
    a.out_dir.mkdir(parents=True)
    for name, text in copies.items():
        (a.out_dir / name).write_text(text, encoding="utf-8", newline="\n")
    for m in metas:
        (a.out_dir / m.name).write_bytes(m.read_bytes())
    source = {"what": "speeds of a decoding run, without its answers (scripts/t12_speed_copy.py)",
              "original_sha256": {p.name: sha256_file(p) for p in sorted(records + metas)},
              "n_records": {name: text.count("\n") for name, text in copies.items()},
              "fields_left_out": sorted(left_out)}
    (a.out_dir / "source.json").write_text(json.dumps(source, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"[speed-copy] {sum(source['n_records'].values())} records -> {a.out_dir}; left out: {', '.join(source['fields_left_out'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
