#!/usr/bin/env python3
"""The calibrator of deviation 34's ``safe_each``: C3b's fit with the strict label.

    python scripts/fit_c3b_strict.py --traces <the traces C3b was fitted on>.dataset.json \\
        --manifest artifacts/split_manifest_gsm8k-train.json \\
        --features artifacts/c3/g3_feature_choice_llada-8b-instruct_gsm8k-train.json \\
        --c3b artifacts/c3/g3_llada-8b-instruct_fp16_c3b-gsm8k-train.json --out OUT.json

Same documents (the model half), features, knots and weights as the committed C3b; only the label differs
(``safe_label`` in ``c3b_safe_label.py``).  The same rows are first fitted with the plain label, and nothing is written
unless that gives the committed C3b again.  ``run_t12.py`` gives this file to ``c3b_cut_strict`` and no other policy.

There is no conformal budget here.  If this version is chosen, its levels are calibrated on the calibration half, which
this script does not read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from c3b_safe_label import both_labels
from fit_c3b_calibrator import chosen_features, refuse_overwrite, require_active_block
from c3.assemble import trace_meta
from c3.calibrators import PositionLogistic, pool_weights
from c3.data.tasks import load_split
from c3.frame import hash_halves
from c3.provenance import collect as provenance, sha256_file

SAME = 1e-3                       # largest difference in pi_hat between the refitted and the committed C3b
KEEP = ("features_chosen_by", "position_features", "structural_features", "block_length", "active_block_only",
        "state_features_over", "gen_length", "field_features", "arms", "weights", "traces", "split")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("traces", "manifest", "features", "c3b", "out"):
        ap.add_argument(f"--{x}", required=True)
    a = ap.parse_args(argv)
    refuse_overwrite(a.out)

    c3b = json.loads(Path(a.c3b).read_text())
    for what, path, want in (("traces", a.traces, c3b["traces"]["sha256"]), ("manifest", a.manifest, c3b["split"]["sha256"]),
                             ("features", a.features, (c3b["features_chosen_by"] or {}).get("sha256"))):
        if sha256_file(path) != want:
            raise SystemExit(f"{path} is not the --{what} file that {a.c3b} was fitted with")
    frozen, seed = PositionLogistic.from_dict(c3b["calibrator"]), c3b["crc"]["conformal_seed"]
    block = require_active_block(a.traces, True, c3b["block_length"])
    f = chosen_features(a.features, a.traces, c3b["arms"], seed)
    split = load_split(a.manifest, trace_meta(a.traces).get("dataset"))
    docs = np.array(sorted(d for d, h in split.items() if h == 0), np.int64)
    rows, strict, _ = both_labels(a.traces, c3b["arms"], docs[hash_halves(docs, seed) == 0], f, block)
    n_docs = int(np.unique(rows.pos.doc_id).size)
    if (n_docs, len(rows)) != (c3b["n_calibrator_docs"], c3b["n_calibrator_positions"]):
        raise SystemExit(f"{n_docs} documents with {len(rows)} rows here, {a.c3b} was fitted on "
                         f"{c3b['n_calibrator_docs']} with {c3b['n_calibrator_positions']}")

    per_position = tuple(f["position_features"] + f["structural_features"])
    feats, w = rows.features(list(per_position) + f["field_features"]), pool_weights(rows.pos)

    def fit(label):
        cal = PositionLogistic(position_features=per_position, field_features=tuple(f["field_features"]),
                               n_knots=frozen.n_knots)
        cal.fit(rows.pos.ell, label, feats, w)
        if not cal.converged:
            raise SystemExit("the fit did not converge; nothing is written")
        return cal
    off = float(np.abs(fit(rows.pos.agree).predict_arrays(rows.pos.ell, feats)
                       - frozen.predict_arrays(rows.pos.ell, feats)).max())
    if off > SAME:
        raise SystemExit(f"with the plain label this does not give {a.c3b} again: pi_hat differs by up to {off:.2g}")
    cal = fit(strict)
    rec = {"what": "C3b's calibrator with the strict label of deviation 34: P(this token and every token of the block "
                   "committed before it or in the same step is right)", "label": "strict", "calibrator": cal.to_dict(),
           "calibrator_fitted_on": "the model half, as the plain one; the calibration half is not read",
           **{k: c3b[k] for k in KEEP},
           "n_calibrator_docs": n_docs, "n_calibrator_positions": len(rows),
           "label_share": {"plain": float(rows.pos.agree.mean()), "strict": float(strict.mean())},
           "plain": {"path": a.c3b, "sha256": sha256_file(a.c3b), "refit_max_difference": off},
           "conformal_seed": seed, "provenance": provenance()}
    Path(a.out).write_text(json.dumps(rec, indent=1, default=float), newline="")
    print(f"[strict] plain label refitted: pi_hat within {off:.2g} of {a.c3b}")
    print(f"[strict] label 1 in {rec['label_share']['strict']:.3f} of {len(rows):,} rows ({n_docs} documents) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
