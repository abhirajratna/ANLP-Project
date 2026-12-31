#!/usr/bin/env python3
"""One C1 results root for the paper: published regressions, corrected ECE and E2 (deviation 20).

    python scripts/merge_c1_corrected.py --published artifacts/c1/published \
        --rerun artifacts/c1/corrected --out <results root>
    python scripts/summarize_c1.py ... ; python scripts/c1_paper_outputs.py --results <results root>

For the two primary mask arms of every C1 label:

  E1, Eq. 2/3                     as published (the rerun must reproduce E1 and the frozen E2)
  ece, smooth_ece, native         from the rerun's ``frozen/``: over all masked positions
  decomposition, field_contrast,  from the rerun's ``corrected/``, with two-stage intervals
  icc_residuals
  *_frozen                        the published E2, ICC and ECE, for the appendix

The other mask arms were not rerun: they keep E1 and the regressions, and lose every number the
mask bug or the calibrators touch, so that no stale value can reach the paper.  ``E3`` and T8
files are copied unchanged.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_traces import arm_tag, write_macros  # noqa: E402
from c3.stats import declare  # noqa: E402

PRIMARY = ("uniform", "decoder:topk_conf:k4")
STALE = ("ece", "smooth_ece", "native", "decomposition", "field_contrast", "icc_residuals")
VARIANTS = ("knots5", "knots13", "additive", "clean")


# E1 is a plain average and reproduces to rounding.  The frozen E2 goes through an iterative
# logistic fit that stops at a 1e-10 relative change of the log-likelihood (c3/logit.py), which
# fixes its predictions only to about 1e-7: on another node E2 moved by up to 1.8e-7.  The paper
# prints at most four decimals.
TOL = {"contrast": 1e-9, "field_contrast": 1e-6}


def same(a, b, tol: float) -> bool:
    """Equal value and interval of two ``{value, ci}`` records."""
    return all(math.isclose(x, y, abs_tol=tol)
               for x, y in zip([a["value"], *a["ci"]], [b["value"], *b["ci"]]))


def corrected_field(c: dict, floor: float) -> dict:
    """The corrected E2 with its two-stage interval, declared by the frozen rule."""
    f = c["contrasts_two_stage"]["field"]
    return {**f, "declared": declare(f["value"], f["ci"], floor), "intervals": "two-stage"}


def merge_kind(pub: dict, frozen: dict, corr: dict, where: str) -> dict:
    for name, tol in TOL.items():
        if not same(pub[name], frozen[name], tol):
            raise SystemExit(f"{where}: the rerun's frozen {name} {frozen[name]['value']:.6f} "
                             f"{frozen[name]['ci']} is not the published {pub[name]['value']:.6f} {pub[name]['ci']}")
    if not same(pub["contrast"], corr["contrast"], TOL["contrast"]):
        raise SystemExit(f"{where}: E1 differs between the frozen and the corrected run")
    out = copy.deepcopy(pub)
    for k in STALE:
        if k in pub:
            out[f"{k}_frozen"] = pub[k]
    for k in ("ece", "smooth_ece", "native"):
        if k in frozen:
            out[k] = frozen[k]
    out["decomposition"] = corr["decomposition_two_stage"]
    out["contrasts_two_stage"] = corr["contrasts_two_stage"]
    out["icc_residuals"] = corr["icc_residuals"]
    out["field_contrast"] = corrected_field(corr, pub["contrast"]["floor"])
    return out


def add_curse(corr: dict, later: dict | None, label: str) -> dict:
    """``corr`` with the whole-curse contrast of a later run of the same analysis."""
    if later is None:
        return corr
    for kind in PRIMARY:
        old, new = (d["by_mask_kind"][kind]["contrasts_two_stage"] for d in (corr, later))
        for name in old:
            if not same(old[name], new[name], TOL["field_contrast"]):
                raise SystemExit(f"{label} {kind}: {name} differs between the corrected run and the --curse run")
        old["curse"] = new["curse"]
    return corr


def merge_label(pub: dict, frozen: dict, corr: dict, label: str) -> dict:
    out = {k: v for k, v in pub.items() if k != "by_mask_kind"}
    out["by_mask_kind"] = {}
    for kind, r in pub["by_mask_kind"].items():
        if kind in PRIMARY:
            out["by_mask_kind"][kind] = merge_kind(r, frozen["by_mask_kind"][kind],
                                                   corr["by_mask_kind"][kind], f"{label} {kind}")
        else:
            out["by_mask_kind"][kind] = {k: v for k, v in r.items() if k not in STALE}
    out["corrected"] = {"deviation": 20, "config": corr["config"], "provenance": corr["provenance"]}
    return out


def macros(path: Path, prefix: str, res: dict) -> None:
    """analyze_traces' macros of the merged results, without the lines of dropped numbers."""
    full = copy.deepcopy(res)
    dropped = []
    for kind, r in full["by_mask_kind"].items():
        if kind not in PRIMARY:
            r.update(ece={"ece": float("nan")}, decomposition=[])
            dropped.append(f"ECE{arm_tag(kind)}")
    full["provenance"] = res["corrected"]["provenance"]
    write_macros(path, prefix, full)
    lines = [l for l in path.read_text().splitlines()
             if not re.search(rf"\{{\\{prefix}({'|'.join(dropped) or '$^'})\}}", l)]
    if any("nan" in l for l in lines):
        raise SystemExit(f"{path}: a macro is nan")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write(out: Path, name: str, res: dict, prefix: str) -> None:
    d = out / "c1" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    macros(d / "macros.tex", prefix, res)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--published", required=True)
    ap.add_argument("--rerun", required=True, help="holds frozen/<Label> and corrected/<Label>[_<variant>]")
    ap.add_argument("--curse", help="a later corrected-only rerun (<Label>/results.json) that also has the "
                                    "whole-curse contrast of deviation 23; its other contrasts must be the rerun's")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    pub, rerun, out = Path(a.published), Path(a.rerun), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; name another directory")
    read = lambda p: json.loads((p / "results.json").read_text())  # noqa: E731
    curse = lambda lab: read(Path(a.curse) / lab) if a.curse else None  # noqa: E731
    labels = sorted(d.name for d in (pub / "c1").iterdir()
                    if (d / "results.json").exists() and not d.name.endswith(tuple("_" + v for v in VARIANTS)))
    for label in labels:
        res = merge_label(read(pub / "c1" / label), read(rerun / "frozen" / label),
                          add_curse(read(rerun / "corrected" / label), curse(label), label), label)
        write(out, label, res, f"COne{label}")
        for v in VARIANTS:                          # corrected settings too; E1 and E2 only
            d = rerun / "corrected" / f"{label}_{v}"
            if not (d / "results.json").exists():
                continue
            var = read(d)
            for r in var["by_mask_kind"].values():
                r["field_contrast"] = corrected_field(r, r["contrast"]["floor"])
                r["decomposition"] = r["decomposition_two_stage"]
            var["corrected"] = {"provenance": var["provenance"]}
            word = {"knots5": "KnotsFive", "knots13": "KnotsThirteen"}.get(v, v.title())
            write(out, f"{label}_{v}", var, f"COne{label}{word}")
    for sub in ("e3", "t8"):
        if (pub / sub).is_dir():
            shutil.copytree(pub / sub, out / sub, dirs_exist_ok=True)
    print(f"[merge] {len(labels)} arms -> {out}: {', '.join(labels)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
