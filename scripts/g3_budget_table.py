#!/usr/bin/env python3
"""C3b's conformal budgets for the paper: a table and macros from ``c3b_budget_transfer.py``.  (deviation 28)

    python scripts/g3_budget_table.py artifacts/c3/g3_budget_transfer_*.json --out-dir artifacts/c3/g3

Writes g3_budgets.tex and macros_g3_budgets.tex.  For every alpha: the budget calibrated on train problems and its
risk there and on split == 0 of the test set (95% interval), the budget recalibrated on split == 0 and its risk, and
what may be claimed.  Deviation 28 asks for both budgets and both risks whichever is used; the one in use is bold.

The table calls split == 0 the fit half, as the paper does.  Nothing is decided here: the budget in use and the scope of its guarantee are that script's.  A kept budget whose
measured risk is above alpha, which the rule allows if the interval holds alpha, carries a dagger.  ``---`` is a
level for which no budget exists.  Run it again on the new files if C3b gets a neighbour cost or a cutoff; with a
cutoff the columns give tau and the macros end in ``Tau``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from add_crc_budgets import CONDITIONAL, SPLIT1
from g3_paper_outputs import ALPHA, DASH, MODEL, TASK, est, label, num, order, parts, tabular
from c3.crc import cutoff
from c3.provenance import sha256_file

SCOPE = {CONDITIONAL: "full test set (conditional)", SPLIT1: "report half (not exact)", None: "none"}
OVER = "$^\\dagger$"


def read(path, root=ROOT) -> tuple[str, dict]:
    """("model/task", the record), after checking that the fit it names is the one in the repository."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    fit = d["inputs"]["fit"]
    here = Path(root) / fit["path"]
    if not here.exists() or sha256_file(here) != fit["sha256"]:
        raise SystemExit(f"{path}: its fit {fit['path']} is missing here or has changed")
    model = [m for m in MODEL if f"_{m}_" in here.name]
    if len(model) != 1 or d["task"] not in TASK:
        raise SystemExit(f"{path}: no model and task of the sweep in {here.name}, {d['task']}")
    return f"{model[0]}/{d['task']}", d


def cut(d: dict) -> bool:
    return d.get("policy", "c3b") != "c3b"


def over(x: dict) -> bool:
    return x["guarantee"] == CONDITIONAL and x["train"]["risk_on_split0"] > x["alpha"]


def table(cells: dict) -> str:
    knob = "$\\tau$" if any(map(cut, cells.values())) else "$\\beta$"
    rows = [" & \\multicolumn{3}{c}{Calibrated on train} & \\multicolumn{2}{c}{Recal.\\ on fit half} & \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
            f"$\\alpha$ & {knob} & Risk, train & Risk, fit half [95\\%] & {knob} & Risk & Guarantee \\\\"]
    for n in order(cells):
        d = cells[n]
        rows += ["\\midrule", f"\\multicolumn{{7}}{{l}}{{\\textbf{{{label(n)}}} ($N={d['n_docs']}$ of {d['n_split0']})}} \\\\"
                 if d["n_docs"] != d["n_split0"] else f"\\multicolumn{{7}}{{l}}{{\\textbf{{{label(n)}}} ($N={d['n_docs']}$)}} \\\\"]
        for x in d["levels"]:
            t, s = x["train"], x["recalibrated_on_split0"]
            value = cutoff if cut(d) else float
            bold = lambda b, used: f"$\\mathbf{{{value(b):.3f}}}$" if used else num(value(b))
            row = [f"${x['alpha']:g}$"]
            row += [bold(t["beta_hat"], x["guarantee"] == CONDITIONAL), num(t["risk_on_calibration"]),
                    est({"value": t["risk_on_split0"], "ci": t["ci"]}) + (OVER if over(x) else "")] if t["usable"] else [DASH] * 3
            row += [bold(s["beta_hat"], x["guarantee"] == SPLIT1), num(s["risk"])] if s["usable"] else [DASH] * 2
            rows.append(" & ".join(row + [SCOPE[x["guarantee"]]]) + " \\\\")
    return tabular("lrrlrrl", rows)


def macros(cells: dict) -> list[tuple[str, str]]:
    out = []
    for n in order(cells):
        m, t = parts(n)
        value, name = (cutoff, "Tau") if cut(cells[n]) else (float, "Beta")
        for x in cells[n]["levels"]:
            k = MODEL[m][0] + TASK[t][0] + ALPHA[x["alpha"]]
            out.append((k + "Scope", SCOPE[x["guarantee"]]))
            if not x["train"]["usable"]:
                continue                                    # no budget: no number to quote
            r = x["train"]
            out += [(k + "Train" + name, f"{value(r['beta_hat']):.3f}"), (k + "TrainRisk", f"{r['risk_on_split0']:.3f}"),
                    (k + "TrainRiskLo", f"{r['ci'][0]:.3f}"), (k + "TrainRiskHi", f"{r['ci'][1]:.3f}")]
            if x["beta"] is not None:
                out.append((k + name, f"{value(x['beta']):.3f}"))
    have = [x for d in cells.values() for x in d["levels"] if x["train"]["usable"]]
    out += [("Checked", str(len(have))), ("Kept", str(sum(x["guarantee"] == CONDITIONAL for x in have))),
            ("Recalibrated", str(sum(x["guarantee"] == SPLIT1 for x in have))),
            ("KeptAbove", str(sum(map(over, have))))]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("transfer", nargs="+", help="the outputs of c3b_budget_transfer.py, one per model and task")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    got = [read(p) for p in a.transfer]
    cells = dict(got)
    if len(cells) != len(got):
        raise SystemExit("two files for one model and task")
    if len({(d.get("policy", "c3b"), d["adj"]) for d in cells.values()}) != 1:
        raise SystemExit("the files are of C3b at different neighbour costs or in different versions; the sweep runs one")
    adj = got[0][1]["adj"]
    head = (f"% Generated by scripts/g3_budget_table.py -- do not edit by hand.  Neighbour cost {adj:g}.\n"
            + "".join(f"% {Path(p).name} sha256 {sha256_file(p)}\n" for p in a.transfer)
            + "".join(f"% NOTE {n}: kept at alpha {x['alpha']:g} with a risk above it; the paper says so\n"
                      for n, d in cells.items() for x in d["levels"] if over(x))
            + "% NOTE the guarantee on the full test set is conditional on train and test problems being exchangeable\n"
            + "".join(f"% NOTE {n}: recalibrated at alpha {x['alpha']:g}; the guarantee on the report half is not exact, because "
                      "the documents that triggered the recalibration also set the budget (deviation 28)\n"
                      for n, d in cells.items() for x in d["levels"] if x["guarantee"] == SPLIT1)
            + "".join(f"% NOTE {n}: at alpha {x['alpha']:g} a fit-half budget is shown but not used: the rule recalibrates only "
                      "a train budget that failed, and train gave none\n" for n, d in cells.items() for x in d["levels"]
                      if not x["train"]["usable"] and x["recalibrated_on_split0"]["usable"])
            + "% NOTE the last risk column is measured on the documents that set its budget, so it is no check of it\n")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in (("g3_budgets.tex", table(cells)), ("macros_g3_budgets.tex", "".join(
            f"\\newcommand{{\\CThreeGThreeBudget{k}}}{{{v}}}\n" for k, v in macros(cells)))):
        (out / name).write_text(head + text, encoding="utf-8", newline="\n")
    print(head + f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
