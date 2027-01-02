#!/usr/bin/env python3
"""The development run for the paper (deviations 32, 34, 35 and 39): every version of C3b that was decoded, and the one chosen.

    python scripts/g3_dev_outputs.py artifacts/t12/g3-dev-choice --out-dir artifacts/c3/g3

Writes g3_dev.tex and macros_g3_dev.tex from choice.json (``c3b_dev.py choose``), seqcal.json (``seq_calibration.py``) and
diagnostics.json (``c3b_dev_diagnostics.py``) of LLaDA on 500 GSM8K train problems.  Accuracies and their differences are
fractions, macros that end in Pct are per cent.  These problems chose the version, so its numbers lean in its favour.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from g3_paper_outputs import DASH, SPEED, est, num, tabular
from c3.provenance import sha256_file

FILES = ("choice.json", "seqcal.json", "diagnostics.json")
NAME = {("c3b", 0.0): "C3b, budget", ("c3b", 2.0): "C3b, budget, neighbour cost 2", ("c3b", 8.0): "C3b, budget, neighbour cost 8",
        ("c3b_cut", 0.0): "C3b, cutoff, plain label", ("c3b_cut_strict", 0.0): "C3b, cutoff, strict label",
        ("threshold", 0.0): "Threshold", ("topk_conf", 0.0): "Top-$k$", ("topk_conf", 8.0): "Top-$k$, neighbour cost 8"}
SPEEDS = ("4", "8")


def read(folder) -> dict:
    """The three files, refused unless they are about the same decodings."""
    c, s, d = (json.loads((Path(folder) / f).read_text(encoding="utf-8")) for f in FILES)
    if not c["what"].startswith("C3b's version") or {(r["policy"], r["adj"]) for r in c["rows"]} != set(NAME):
        raise SystemExit(f"{folder}: not the choice among the eight variants")
    runs = [sorted(x["sha256"] for x in y) for y in (c["inputs"], s["inputs"]["records"], d["inputs"]["records"])]
    if runs[0] != runs[1] or runs[0] != runs[2] or not c["n_docs"] == s["n_docs"] == d["n_docs"]:
        raise SystemExit(f"{folder}: its files are not about the same runs")
    return {"choice": c, "seqcal": s, "diag": d}


def row(c: dict, policy: str, adj: float) -> dict:
    return next(r for r in c["rows"] if (r["policy"], r["adj"]) == (policy, adj))


def chosen(r: dict) -> dict:
    return row(r["choice"], r["choice"]["chosen"]["policy"], r["choice"]["chosen"]["adj"])


def table(r: dict) -> str:
    c = r["choice"]
    rows = [" & \\multicolumn{2}{c}{4 tokens per step} & \\multicolumn{2}{c}{8 tokens per step} & Mean at the \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
            " & Speed & Accuracy [95\\%] & Speed & Accuracy [95\\%] & exact speeds [95\\%] \\\\", "\\midrule"]
    for key, name in NAME.items():
        x = row(c, *key)
        if x is chosen(r):
            name = f"\\textbf{{{name}}}"
        by = [f"{x['by_speed'][t]['tokens_per_step']:.2f} & {est(x['by_speed'][t]['accuracy'])}" for t in SPEEDS]
        rows.append(" & ".join([name, *by, est(x["at_target"]) if x["at_target"] else DASH]) + " \\\\")
        if key == ("c3b_cut_strict", 0.0):
            rows.append("\\midrule")
    return tabular("lrrrrr", rows)


def macros(r: dict) -> list[tuple[str, str]]:
    c, out = r["choice"], []

    def ci(key, e):
        out.extend((key + k, num(v).strip("$")) for k, v in (("", e["value"]), ("Lo", e["ci"][0]), ("Hi", e["ci"][1])))
    out.append(("N", str(c["n_docs"])))
    for ref, what in (("Threshold", "chosen_minus_threshold"), ("TopK", "chosen_minus_topk")):
        for t in ("mean", *SPEEDS):
            ci(f"Minus{ref}{'' if t == 'mean' else SPEED[t]}", c[what][t])
    ours = chosen(r)["by_speed"]
    ref = row(c, "threshold", 0.0)["by_speed"]
    for t in SPEEDS:
        a, b = ours[t]["config"], ref[t]["config"]
        cal = next(p for p in r["seqcal"]["pairs"] if (p["a"], p["b"]) == (a, b))
        ci(f"Auroc{SPEED[t]}", cal["raw_geo"]["auroc"])                # deviation 31: raw against raw between decoders,
        added = r["seqcal"]["own_minus_raw"][a]["geo"]                 # own minus raw within C3b for what the calibrator adds
        ci(f"CalEce{SPEED[t]}", added["ece"])
        ci(f"CalBrier{SPEED[t]}", added["brier"])
        pair = next(p for p in r["diag"]["pairs"] if (p["a"], p["b"]) == (a, b))["a_minus_b"]
        ci(f"KeepEighty{SPEED[t]}", pair["raw_accuracy_at_0.8"])
        for name, k in (("Alone", "unanchored"), ("Together", "pairs_in_one_pass")):    # points fewer than the threshold
            out.append((f"{name}Fewer{SPEED[t]}", f"{-100 * pair[k]['value']:.1f}"))
        for name, k in (("CThreeB", a), ("Threshold", b)):
            g = r["diag"]["configs"][k]
            out.append((f"{name}LowPct{SPEED[t]}", f"{100 * g['low']['share_with_forced']['value']:.1f}"))
            out.append((f"{name}FewPct{SPEED[t]}", f"{100 * g['passes']['one_or_two']['value']:.1f}"))
    out.append(("ThresholdKnobEight", ref["8"]["config"].split("tau=")[1].rstrip("]")))
    for name, key in (("TopK", ("topk_conf", 0.0)), ("TopKCost", ("topk_conf", 8.0)), ("CThreeB", ("c3b", 0.0)), ("CThreeBCost", ("c3b", 8.0))):
        x = row(c, *key)["by_speed"]["8"]
        out.append((f"{name}AccEight", num(x["accuracy"]["value"]).strip("$")))
        out.append((f"{name}RepeatPctEight", f"{100 * r['diag']['configs'][x['config']]['neighbours']['same_token_among_them']:.1f}"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="with choice.json, seqcal.json and diagnostics.json")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    r = read(a.folder)
    head = ("% Generated by scripts/g3_dev_outputs.py -- do not edit by hand.\n"
            + "".join(f"% g3-dev-choice/{f} sha256 {sha256_file(Path(a.folder) / f)}\n" for f in FILES))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in (("g3_dev.tex", table(r)), ("macros_g3_dev.tex", "".join(
            f"\\newcommand{{\\CThreeGThreeDev{k}}}{{{v}}}\n" for k, v in macros(r)))):
        (out / name).write_text(head + text, encoding="utf-8", newline="\n")
    print(head + f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
