#!/usr/bin/env python3
"""The full sweep for the paper: macros and tables from the output of ``g3_main_test.py``.  (deviation 33)

    python scripts/g3_paper_outputs.py artifacts/c3/g3_main_test.json --out-dir artifacts/c3/g3

Writes macros_g3.tex and bare tabulars:

    g3_main.tex            C3b against the threshold at 4 and 8 tokens per step: both accuracies, the differences,
                           their average with its interval, and the sentence the rule allows
    g3_baselines_<model>.tex   C3b minus every baseline at 2, 4 and 8, with intervals
    g3_settings_<task>.tex     every setting decoded: speed, time per forward pass, the share of passes spent after the end
                               of the answer, accuracy, failed problems
                               (KLASS's fixed knobs are left out, see below)
    g3_guaranteed.tex          C3b at its conformal budgets: speed, accuracy, the threshold at that speed, and whether
                               the risk of a step is guaranteed there
    g3_padding.tex         the share of passes after the end of the answer at exactly 4 and 8 (deviation 37): top-k, C3b,
                           the threshold, and C3b minus the threshold
    g3_published.tex       KLASS and the threshold at their authors' settings (deviation 38): speed, accuracy, and C3b and
                           the threshold at that speed

The main table has a second row per cell for the report half (split == 1); the others have a second file,
..._split1.tex.  Intervals are 95% on the full test set and 90% on the report half, as the rule reads them.
HumanEval has no halves.  Each tabular fits the text width of the ACL style (455 pt), as measured with the preamble
of paper/main.tex (the ``times`` package makes \\texttt the wide Courier) and the longest knob values of the grids.

The setting column leaves out KLASS's two fixed knobs, ``fallback`` and ``history``, only where they have the values
1 and 2; any other value of either is printed, so the table never hides a setting that differs.  The caption of the
settings tables has to name them: "KLASS: history 2, fallback 1".  The caption of g3_guaranteed.tex has to say what
its last column means: the share of wrong commits per step, averaged over states and problems, not the accuracy;
"conditional": if test problems are like train problems; "not exact": the budget was calibrated on the other half.
The caption of g3_published.tex has to say that the rows are not tested, and that the decoder is ours, with blocks of 32 and no
cache.  KLASS's authors use blocks of 64 on LLaDA and none on Dream, where a pass without a stable token commits a position
drawn at temperature 0.2.  0.9 is the threshold of Fast-dLLM, which has blocks of 32 on LLaDA, on Dream only with its cache,
and no script for MBPP.

Nothing is computed here: each number and each verdict is the main test's own.  Accuracies and differences
are fractions with 3 decimals, as in the rest of the paper.  A row at a baseline's end setting, because it cannot
reach the target, carries a double dagger and its speed; ``---`` is a speed at which the two cannot both be read.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import g3_main_test as G
from add_crc_budgets import CONDITIONAL, SPLIT1
from c3.provenance import sha256_file

MODEL = {"llada-8b-instruct": ("Llada", "LLaDA"), "dream-7b-instruct": ("Dream", "Dream")}
TASK = {"gsm8k": ("Gsm", "GSM8K"), "mbpp": ("Mbpp", "MBPP"), "humaneval": ("HumanEval", "HumanEval")}
DECODER = {"c3b": ("CThreeB", "C3b"), "threshold": ("Threshold", "Threshold"), "topk_conf": ("TopK", "Top-$k$"),
           "margin": ("Margin", "Margin"), "entropy_bounded": ("Entropy", "Entropy"), "klass": ("Klass", "KLASS"),
           "pc_sampler": ("PcSampler", "PC-Sampler"), "osdt": ("Osdt", "OSDT"), "c3a": ("CThreeA", "C3a")}
SPEED = {"2": "Two", "4": "Four", "8": "Eight"}
# Every sentence g3_main_test.py can give; an unknown one stops the script.
VERDICT = {G.BETTER: "C3b better", G.WORSE: "C3b worse", "no difference detected": "no difference detected",
           "gain not established on split == 1": "gain not shown on the report half",
           "no claim: not significant after Holm": "no claim (Holm)", "not tested: no main claim": "not tested",
           "no claim: the main test was not made": "no claim (test not made)"}
PART = {"full": ("ci", 95), "split1": ("ci90", 90)}        # the interval of each slice, and its level
HOLDS = {CONDITIONAL: "conditional", SPLIT1: "not exact", None: "no"}      # of a step's risk, see budget_rows
DASH, MARK = "---", "$^\\ddagger$"
ALPHA = {.01: "AlphaOne", .025: "AlphaTwoHalf", .05: "AlphaFive", .1: "AlphaTen"}      # percent, in letters
# A knob that every setting of a decoder holds fixed, at the value the caption names: printed only when it differs.
FIXED = {"klass": {"history": "2", "fallback": "1"}}


def num(x: float) -> str:
    s = f"{abs(x):.3f}"
    return f"$-{s}$" if x < 0 and float(s) else f"${s}$"


def est(e: dict | None, ci: str = "ci") -> str:
    return DASH if e is None else f"{num(e['value'])} {{\\scriptsize[{num(e[ci][0])}, {num(e[ci][1])}]}}"


def tabular(cols: str, rows: list[str]) -> str:
    return ("\\begingroup\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{" + cols + "}\n\\toprule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\\endgroup\n")


def parts(name: str) -> tuple[str, str]:
    m, t = name.split("/")
    return m, t


def order(names) -> list[str]:
    return sorted(names, key=lambda n: (list(TASK).index(parts(n)[1]), list(MODEL).index(parts(n)[0])))


def label(name: str) -> str:
    m, t = parts(name)
    return f"{MODEL[m][1]} {TASK[t][1]}"


def main_table(r: dict) -> str:
    rows = [" & & \\multicolumn{3}{c}{4 tokens per step} & \\multicolumn{3}{c}{8 tokens per step} & Average difference & \\\\",
            "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
            " & $N$ & C3b & Thr. & Diff. & C3b & Thr. & Diff. & [95\\%; report half 90\\%] & Result \\\\", "\\midrule"]

    def pair(name, full, half, verdict):
        """The row of the full set and that of the report half; the verdict runs over both."""
        said = textwrap.wrap(verdict, 20) + [""]
        return [" & ".join([name, *full, said[0]]) + " \\\\", " & ".join(["\\ \\ report half", *half, said[1]]) + " \\\\"]

    for n in order(f"{m}/{t}" for m, t in G.CELLS):
        if n not in r["detail"]:                # a table of three cells must not look like the design
            rows.append(f"{label(n)} & \\multicolumn{{8}}{{l}}{{not in the main test; the text gives the reason}} & no claim \\\\")
            continue
        c, lines = r["cells"].get(n), []
        for part, (ci, _) in PART.items():
            d = r["detail"][n][part]
            cells = [str(d["n"])]
            for t in G.MAIN_SPEEDS:
                x = d["c3b_minus"][G.MAIN][f"{t:g}"]
                cells += [num(x[k]["value"]) for k in ("c3b", "baseline", "difference")] if t in d["main_speeds_used"] else [DASH] * 3
            lines.append(cells + [est(c["difference" if part == "full" else "split1"], ci) if c else DASH])
        rows += pair(label(n), *lines, VERDICT[c["verdict"]] if c else "no claim")
    m, none = r["main"], [""] * 7
    rows += ["\\midrule", *pair("\\textbf{Mean of four}", none + [est(m)], none + [est(m["split1"], "ci90")], VERDICT[m["verdict"]])
             ] if m else ["\\midrule", *pair("\\textbf{Mean of four}", none + [DASH], none + [DASH],
                                             VERDICT["no claim: the main test was not made"])]
    return tabular("lrrrrrrrll", rows)


def baseline_table(r: dict, model: str, part: str) -> str:
    ci, level = PART[part]
    rows = [f"C3b $-$ [{level}\\%] & at 2 & at 4 & at 8 \\\\"]
    for n in order(x for x in r["detail"] if parts(x)[0] == model and part in r["detail"][x]):
        d = r["detail"][n][part]
        rows += ["\\midrule", f"\\multicolumn{{4}}{{l}}{{\\textbf{{{label(n)}}} ($N={d['n']}$)}} \\\\"]
        for p in G.BASELINES:
            line = [DECODER[p][1]]
            for s in SPEED:
                x = d["c3b_minus"].get(p, {}).get(s, {})
                line.append(DASH if "difference" not in x else est(x["difference"], ci)
                            + ("" if x["at_target"] else f"{MARK} (at {x['speed']:.1f})"))
            rows.append(" & ".join(line) + " \\\\")
    return tabular("llll", rows)


def knobs(config: str) -> str:
    """The setting column of a config key, ``policy[a=1,b=2]``: its knobs, without the fixed knobs of the decoder
    (FIXED) that sit at their fixed value.  The same knob at another value is printed."""
    policy, rest = config.split("[", 1)
    shown = []
    for knob in rest.rstrip("]").split(","):
        name, _, value = knob.partition("=")
        if FIXED.get(policy, {}).get(name) != value:
            shown.append(knob)
    return ", ".join(shown).replace("_", "\\_")


def settings_table(r: dict, task: str, part: str) -> str:
    ci, level = PART[part]
    rows = [f"Decoder & Setting & Tokens/step & ms/step & After end & Accuracy [{level}\\%] & Failed \\\\"]
    for n in order(x for x in r["detail"] if parts(x)[1] == task):
        d, more = r["detail"][n][part], r["detail"][n]["inputs"].get("extra")
        rows += ["\\midrule", f"\\multicolumn{{7}}{{l}}{{\\textbf{{{label(n)}}} ($N={d['n']}$)"
                 + ("; one setting added after its speeds were read (deviation 33)" if more else "") + "} \\\\"]
        for p in DECODER:
            for x in d["settings"].get(p, []):
                rows.append(f"{DECODER[p][1]} & \\texttt{{{knobs(x['config'])}}} & ${x['tokens_per_step']:.2f}$ & "
                            f"{DASH if x['ms_per_pass'] is None else format(x['ms_per_pass'], '.0f')} & ${x['after_end']:.2f}$ & "
                            f"{est(x['accuracy'], ci)} & "
                            f"{d['n_failed'][x['config']]} \\\\")
    return tabular("llrrrlr", rows)


def budget_rows(r: dict, part: str) -> str:
    """``---`` in every column: no budget exists at this level.  The last column is what the grid allows on this slice; it
    is about the risk of a step and not about the accuracies beside it, so the heading says so."""
    ci, level = PART[part]
    short = lambda key: re.sub(r"=([\d.]+)", lambda m: f"={float(m[1]):.3g}", knobs(key))    # budgets have 17 digits
    rows = [f"$\\alpha$ & Setting & Tok./step & After end & C3b [{level}\\%] & Thr. at this speed & Failed & Step risk $\\leq\\alpha$ \\\\"]
    for n in order(x for x in r["detail"] if part in r["detail"][x]):
        d = r["detail"][n][part]
        rows += ["\\midrule", f"\\multicolumn{{8}}{{l}}{{\\textbf{{{label(n)}}} ($N={d['n']}$)}} \\\\"]
        for x in d["at_budget"]:
            row = [f"${x['alpha']:g}$"]
            row += [f"\\texttt{{{short(x['config'])}}}", f"${x['tokens_per_step']:.2f}$", f"${x['after_end']:.2f}$", est(x["accuracy"], ci), est(x["threshold"], ci),
                    str(x["n_failed"]), HOLDS[x["guarantee"]]] if x["config"] else [DASH] * 7
            rows.append(" & ".join(row) + " \\\\")
    return tabular("llrrllrl", rows)


def published_table(r: dict, part: str) -> str:
    """``---``: that line does not reach the speed, or the row is a threshold itself."""
    ci, level = PART[part]
    rows = [f"Decoder & $\\tau$ & $\\epsilon$ & Tokens/step & After end & Accuracy [{level}\\%] & C3b at this speed & Thr. at this speed & Failed \\\\"]
    for n in order(x for x in r["detail"] if r["detail"][x].get(part, {}).get("published")):
        d = r["detail"][n][part]
        rows += ["\\midrule", f"\\multicolumn{{9}}{{l}}{{\\textbf{{{label(n)}}} ($N={d['n']}$)}} \\\\"]
        for x in d["published"]:
            p, rest = x["config"][:-1].split("[", 1)
            v = dict(k.split("=", 1) for k in rest.split(","))
            other = {k: y for k, y in v.items() if k not in ("tau", "eps_kl")}
            if other != FIXED.get(p, {}):
                raise SystemExit(f"{n}: the published table has no column for {other} of {x['config']}")
            rows.append(" & ".join([DECODER[p][1], v["tau"], v.get("eps_kl", DASH), f"${x['tokens_per_step']:.2f}$", f"${x['after_end']:.2f}$",
                                    est(x["accuracy"], ci), est(x["c3b"], ci), est(x["threshold"], ci), str(x["n_failed"])]) + " \\\\")
    return tabular("lllrrlllr", rows)


def padding_table(r: dict, part: str) -> str:
    """In percent.  Top-k commits k tokens in every pass, so its settings 4 and 8 are at these speeds themselves."""
    ci, level = PART[part]
    pct = lambda v: f"${100 * v:.1f}$".replace("$-0.0$", "$0.0$")
    rows = [" & \\multicolumn{4}{c}{4 tokens per step} & \\multicolumn{4}{c}{8 tokens per step} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
            " & " + " & ".join([f"Top-$k$ & C3b & Thr. & C3b $-$ thr. [{level}\\%]"] * 2) + " \\\\", "\\midrule"]
    for n in order(x for x in r["detail"] if part in r["detail"][x]):
        d, row = r["detail"][n][part], [label(n)]
        top = {f"{x['tokens_per_step']:.0f}": x["after_end"] for x in d["settings"].get("topk_conf", [])}
        for s in ("4", "8"):
            e = d["c3b_minus"].get(G.MAIN, {}).get(s, {}).get("after_end")
            row += [pct(top[s]) if s in top else DASH]
            row += [pct(e["c3b"]["value"]), pct(e["baseline"]["value"]), f"{pct(e['difference']['value'])} "
                    f"{{\\scriptsize[{pct(e['difference'][ci][0])}, {pct(e['difference'][ci][1])}]}}"] if e else [DASH] * 3
        rows.append(" & ".join(row) + " \\\\")
    return tabular("lrrrlrrrl", rows)


def macros(r: dict) -> list[tuple[str, str]]:
    out = []

    def add(name, e, ci="ci"):
        for suffix, v in (("", e["value"]), ("Lo", e[ci][0]), ("Hi", e[ci][1])):
            out.append((name + suffix, "\\ensuremath{" + num(v).strip("$") + "}"))

    m = r["main"]
    out.append(("MainVerdict", VERDICT[m["verdict"] if m else "no claim: the main test was not made"]))
    out.append(("Boot", f"{r['n_boot']:,}".replace(",", "{,}")))
    if m:
        add("MainDiff", m)
        add("MainReportDiff", m["split1"], "ci90")
    for n in order(r["detail"]):
        k = MODEL[parts(n)[0]][0] + TASK[parts(n)[1]][0]
        c = r["cells"].get(n)
        if c:
            out.append((k + "Verdict", VERDICT[c["verdict"]]))
            add(k + "Diff", c["difference"])
            add(k + "ReportDiff", c["split1"], "ci90")
            if "p_holm" in c:
                out.append((k + "PHolm", f"{c['p_holm']:.3f}" if c["p_holm"] >= .001 else "\\ensuremath{<}0.001"))
        for part, (ci, _) in PART.items():
            d = r["detail"][n].get(part)
            if d is None:
                continue
            k = MODEL[parts(n)[0]][0] + TASK[parts(n)[1]][0] + ("Report" if part == "split1" else "")
            out.append((k + "N", str(d["n"])))
            for x in d["at_budget"]:
                if x["config"]:
                    out.append((f"{k}At{ALPHA[x['alpha']]}Speed", f"{x['tokens_per_step']:.1f}"))
                    out.append((f"{k}At{ALPHA[x['alpha']]}AccCThreeB", f"{x['accuracy']['value']:.3f}"))
                    if x["threshold"]:
                        out.append((f"{k}At{ALPHA[x['alpha']]}AccThreshold", f"{x['threshold']['value']:.3f}"))
            for x in d["published"]:
                name = f"{k}Published{DECODER[x['config'].split('[', 1)[0]][0]}"
                out.append((name + "Speed", f"{x['tokens_per_step']:.1f}"))
                out += [(name + who, f"{e['value']:.3f}") for who, e in (
                    ("Acc", x["accuracy"]), ("AccCThreeB", x["c3b"]), ("AccThreshold", x["threshold"])) if e]
            for s, x in zip(("4", "8"), d["settings"].get("topk_conf", [])[1:3]):          # k = 4 and 8 are exact
                out.append((f"{k}AfterEndTopK{SPEED[s]}", f"{100 * x['after_end']:.0f}"))
            for s, x in d["c3b_minus"].get(G.MAIN, {}).items():                             # the others at 4 and 8, in percent
                if "after_end" in x:
                    e, name = x["after_end"], f"{k}AfterEnd"
                    out += [(f"{name}{who}{SPEED[s]}", f"{100 * e[q]['value']:.0f}") for who, q in (("CThreeB", "c3b"), ("Threshold", "baseline"))]
                    for end, v in (("", e["difference"]["value"]), ("Lo", e["difference"][ci][0]), ("Hi", e["difference"][ci][1])):
                        out.append((f"{name}Diff{SPEED[s]}{end}", "\\ensuremath{" + f"{100 * v:.1f}".replace("-0.0", "0.0") + "}"))
            for p, rows in d["c3b_minus"].items():
                for s, x in rows.items():
                    if "difference" not in x:
                        continue
                    end = "" if x["at_target"] else "End"       # not at the target: the name says so
                    add(f"{k}Diff{DECODER[p][0]}{SPEED[s]}{end}", x["difference"], ci)
                    if end:
                        out.append((f"{k}{DECODER[p][0]}{SPEED[s]}EndSpeed", f"{x['speed']:.1f}"))
                        # all three accuracies at that speed; the threshold may not reach it
                        for who, e in (("CThreeB", x["c3b"]), ("Baseline", x["baseline"]), ("Threshold", x["threshold"])):
                            if e:
                                out.append((f"{k}{DECODER[p][0]}{SPEED[s]}EndAcc{who}", f"{e['value']:.3f}"))
                    if p == G.MAIN:
                        out.append((f"{k}AccCThreeB{SPEED[s]}", f"{x['c3b']['value']:.3f}"))
                        out.append((f"{k}AccThreshold{SPEED[s]}", f"{x['baseline']['value']:.3f}"))
    return out


def notes(r: dict) -> list[str]:
    """What the text has to say beside the numbers (deviation 33)."""
    out = [f"{n}: missing from the main test: {why}" for n, why in r["without"].items()]
    for n, c in r["cells"].items():
        if c["signs_differ"]:
            out.append(f"{n}: the differences at 4 and at 8 have opposite signs; the paper says so")
        if len(c["speeds"]) < len(G.MAIN_SPEEDS):
            out.append(f"{n}: only {c['speeds']} tokens per step is used; the paper says so")
        if r["detail"][n]["inputs"].get("extra"):
            out.append(f"{n}: has the one more setting, set on test speeds; the paper says so")
        for s, x in r["detail"][n]["full"]["c3b_minus"].get(G.MAIN, {}).items():
            e = x.get("after_end", {}).get("difference")
            if e and not e["ci"][0] <= 0 <= e["ci"][1]:
                out.append(f"{n}: at {s} tokens per step C3b's share of passes after the end of the answer is {100 * e['value']:+.1f} points from the "
                           f"threshold's; the paper says that a part of the difference in accuracy can come from there (deviation 37)")
        if c["baselines_missing"]:
            out.append(f"{n}: no run of {', '.join(c['baselines_missing'])}; 'every baseline' cannot be written")
        elif c["beats_every_baseline"]:
            at = [f"{DECODER[p][1]} at {x['speed']:.1f}" for p, rows in r["detail"][n]["full"]["c3b_minus"].items()
                  for s, x in rows.items() if float(s) in G.MAIN_SPEEDS and not x["at_target"]]
            out.append(f"{n}: 'C3b beats every baseline' may be written" + (f", naming {'; '.join(at)}" if at else ""))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result", help="the output of g3_main_test.py")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    r = json.loads(Path(a.result).read_text(encoding="utf-8"))
    say = notes(r)
    head = (f"% Generated by scripts/g3_paper_outputs.py from {Path(a.result).name} -- do not edit by hand.\n"
            f"% sha256 {sha256_file(a.result)}\n" + "".join(f"% NOTE {x}\n" for x in say))
    files = {"g3_main.tex": main_table(r),
             "macros_g3.tex": "".join(f"\\newcommand{{\\CThreeGThree{k}}}{{{v}}}\n" for k, v in macros(r))}
    for part, end in (("full", ""), ("split1", "_split1")):
        have = [parts(n) for n in r["detail"] if part in r["detail"][n]]
        files |= {f"g3_baselines_{MODEL[m][0].lower()}{end}.tex": baseline_table(r, m, part) for m in MODEL if any(m == x for x, _ in have)}
        files |= {f"g3_settings_{t}{end}.tex": settings_table(r, t, part) for t in TASK if any(t == x for _, x in have)}
        files[f"g3_padding{end}.tex"] = padding_table(r, part)
        if any(r["detail"][n][part]["at_budget"] for n in r["detail"] if part in r["detail"][n]):
            files[f"g3_guaranteed{end}.tex"] = budget_rows(r, part)
        if any(r["detail"][n][part]["published"] for n in r["detail"] if part in r["detail"][n]):
            files[f"g3_published{end}.tex"] = published_table(r, part)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (out / name).write_text(head + text, encoding="utf-8", newline="\n")
    for x in say:
        print(f"[g3-paper] {x}")
    print(f"[g3-paper] {', '.join(files)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
