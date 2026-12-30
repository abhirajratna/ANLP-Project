#!/usr/bin/env python3
"""Re-summarise a T10 run's probe rows, adding the paired D_par minus disagreement intervals.

No model is loaded: the per-state rows are read back from <run>.probe.parquet and put
through c3.disagreement.summarise_probe with the run's own n_boot and seed.  The stored
correlations must come out unchanged.

    python scripts/paired_t10.py artifacts/c2/t10_local-110m_fp32_train110m-v3-kl.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from c3.disagreement import summarise_probe
from c3.provenance import collect as provenance, sha256_file


def main(path: str) -> int:
    import pandas as pd

    src = Path(path)
    dest = src.with_name(src.stem + "-paired.json")
    if dest.exists():
        raise SystemExit(f"{dest} already exists; artefacts are append-only")
    run = json.loads(src.read_text())
    rows_path = src.with_suffix(".probe.parquet")
    rows = pd.read_parquet(rows_path)
    n_boot, seed = run["config"]["n_boot"], run["config"]["boot_seed"]
    out = {"task": "T10-paired", "source": str(src), "source_sha256": sha256_file(src),
           "rows_sha256": sha256_file(rows_path), "n_boot": n_boot, "boot_seed": seed,
           "probe_calibration": {}}
    for tag, rec in run["probe_calibration"].items():
        grid = json.loads(Path(rec["grid"]).read_text())
        got = summarise_probe(rows[rows["tag"] == tag].to_dict("records"), grid,
                              n_boot=n_boot, seed=seed, label=tag)
        keep = {k: v for k, v in got.items() if k.startswith(("spearman", "pearson"))}
        for k, v in keep.items():
            if k in rec and rec[k] != v:
                raise SystemExit(f"{tag}: {k} does not reproduce: {rec[k]} != {v}")
        out["probe_calibration"][tag] = keep
        for k in ("spearman_D_par_minus_disagreement", "pearson_D_par_minus_disagreement"):
            print(f"{tag} {k}: {keep[k]['diff']:.3f} {[round(x, 3) for x in keep[k]['ci95']]}")
    out["provenance"] = provenance()
    dest.write_text(json.dumps(out, indent=1))
    print(f"-> {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
