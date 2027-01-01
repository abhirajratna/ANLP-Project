#!/usr/bin/env python3
"""The full sweep for the paper: macros and tables from the output of ``g3_main_test.py``.  (deviation 33)

    python scripts/g3_paper_outputs.py artifacts/c3/g3_main_test.json --out-dir artifacts/c3/g3

Writes macros_g3.tex and bare tabulars:

    g3_main.tex            C3b against the threshold at 4 and 8 tokens per step, with both accuracies, their
                           average, the split == 1 slice, and the sentence the rule allows
    g3_baselines.tex       C3b minus every baseline at 2, 4 and 8, 95% intervals; HumanEval below
    g3_baselines_split1.tex   the same on split == 1, 90% intervals (what "beats every baseline" needs too)
    g3_settings_<task>.tex   every setting decoded: speed, accuracy, failed problems

Nothing is computed here: each number and each verdict is the main test's own.  Accuracies and differences
are fractions with 3 decimals, as in the rest of the paper.  A row at a baseline's end setting, because it cannot
reach the target, carries a double dagger and its speed; ``---`` is a speed at which the two cannot both be read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import g3_main_test as G
from c3.provenance import sha256_file

MODEL = {"llada-8b-instruct": ("Llada", "LLaDA"), "dream-7b-instruct": ("Dream", "Dream")}
TASK = {"gsm8k": ("Gsm", "GSM8K"), "mbpp": ("Mbpp", "MBPP"), "humaneval": ("HumanEval", "HumanEval")}
DECODER = {"c3b": ("CThreeB", "C3b"), "threshold": ("Threshold", "Threshold"), "topk_conf": ("TopK", "Top-$k$"),
           "margin": ("Margin", "Margin"), "entropy_bounded": ("Entropy", "Entropy"), "klass": ("Klass", "KLASS"),
           "pc_sampler": ("PcSampler", "PC-Sampler"), "osdt": ("Osdt", "OSDT"), "c3a": ("CThreeA", "C3a")}
SPEED = {"2": "Two", "4": "Four", "8": "Eight"}
# Every sentence g3_main_test.py can give; an unknown one stops the script.
VERDICT = {G.BETTER: "C3b better", G.WORSE: "C3b worse", "no difference detected": "no difference detected",
           "gain not established on split == 1": "gain not established on the unused half",
           "no claim: not significant after Holm": "no claim (Holm)", "not tested: no main claim": "not tested",
           "no claim: the main test was not made": "no claim (test not made)"}
DASH, MARK = "---", "$^\\ddagger$"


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
    rows = [" & & \\multicolumn{3}{c}{4 tokens per step} & \\multicolumn{3}{c}{8 tokens per step} & "
            "\\multicolumn{2}{c}{Average: C3b $-$ threshold} & \\\\",
            "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}",
            " & $N$ & C3b & Thr. & Difference & C3b & Thr. & Difference & All [95\\%] & Unused half [90\\%] & Result \\\\",
            "\\midrule"]
    for n in order(x for x in r["detail"] if parts(x)[1] in G.TESTED):
        full, c = r["detail"][n]["full"], r["cells"].get(n)
        cells = [label(n), str(full["n"])]
        for t in G.MAIN_SPEEDS:
            x = full["c3b_minus"][G.MAIN][f"{t:g}"]
            used = t in full["main_speeds_used"]
            cells += [num(x["c3b"]["value"]), num(x["baseline"]["value"]), est(x["difference"])] if used else [DASH] * 3
        cells += [est(c["difference"]), est(c["split1"], "ci90"), VERDICT[c["verdict"]]] if c else [DASH, DASH, "no claim"]
        rows.append(" & ".join(cells) + " \\\\")
    m = r["main"]
    rows += ["\\midrule", "\\textbf{Mean of the four} & & & & & & & & " + (
        f"{est(m)} & {est(m['split1'], 'ci90')} & {VERDICT[m['verdict']]}" if m else
        f"{DASH} & {DASH} & {VERDICT['no claim: the main test was not made']}") + " \\\\"]
    return tabular("lrrrlrrllll", rows)


def baseline_table(r: dict, part: str, ci: str) -> str:
    names = [n for n in order(r["detail"]) if part in r["detail"][n]]
    by_task = {t: [n for n in names if parts(n)[1] == t] for t in TASK}
    rows, width = [], max((len(v) for v in by_task.values()), default=0)
    for t, cells in by_task.items():
        if not cells:
            continue
        rows += ["\\midrule"] if rows else []
        pad = " &" * (3 * (width - len(cells)))
        rows.append(f"\\textbf{{{TASK[t][1]}}} & " + " & ".join(
            f"\\multicolumn{{3}}{{c}}{{{MODEL[parts(n)[0]][1]} ($N={r['detail'][n][part]['n']}$)}}" for n in cells) + pad + " \\\\")
        rows.append("C3b $-$ & " + " & ".join(f"at {s}" for _ in cells for s in SPEED) + pad + " \\\\")
        for p in G.BASELINES:
            line = [DECODER[p][1]]
            for n in cells:
                got = r["detail"][n][part]["c3b_minus"].get(p)
                for s in SPEED:
                    x = (got or {}).get(s) or {}
                    line.append(DASH if "difference" not in x else est(x["difference"], ci)
                                + ("" if x["at_target"] else f"{MARK} (at {x['speed']:.1f})"))
            rows.append(" & ".join(line) + pad + " \\\\")
    return tabular("l" + "lll" * width, rows)


def settings_table(r: dict, task: str) -> str:
    rows = ["Decoder & Setting & Tokens/step & Accuracy [95\\%] & Failed \\\\"]
    for n in order(x for x in r["detail"] if parts(x)[1] == task):
        full, more = r["detail"][n]["full"], r["detail"][n]["inputs"].get("extra")
        rows += ["\\midrule", f"\\multicolumn{{5}}{{l}}{{\\textbf{{{label(n)}}} ($N={full['n']}$)"
                 + ("; one setting added after its speeds were read (deviation 33)" if more else "") + "} \\\\"]
        for p in DECODER:
            for x in full["settings"].get(p, []):
                knobs = x["config"].split("[", 1)[1].rstrip("]").replace("_", "\\_").replace(",", ", ")
                rows.append(f"{DECODER[p][1]} & \\texttt{{{knobs}}} & ${x['tokens_per_step']:.2f}$ & {est(x['accuracy'])} & "
                            f"{full['n_failed'][x['config']]} \\\\")
    return tabular("llrlr", rows)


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
        add("MainUnusedDiff", m["split1"], "ci90")
    for n in order(r["detail"]):
        k = MODEL[parts(n)[0]][0] + TASK[parts(n)[1]][0]
        out.append((k + "N", str(r["detail"][n]["full"]["n"])))
        c = r["cells"].get(n)
        if c:
            out.append((k + "Verdict", VERDICT[c["verdict"]]))
            add(k + "Diff", c["difference"])
            add(k + "UnusedDiff", c["split1"], "ci90")
            if "p_holm" in c:
                out.append((k + "PHolm", f"{c['p_holm']:.3f}" if c["p_holm"] >= .001 else "\\ensuremath{<}0.001"))
        for p, rows in r["detail"][n]["full"]["c3b_minus"].items():
            for s, x in rows.items():
                if "difference" not in x:
                    continue
                end = "" if x["at_target"] else "End"       # not at the target: the name says so
                add(f"{k}Diff{DECODER[p][0]}{SPEED[s]}{end}", x["difference"])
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
    files = {"g3_main.tex": main_table(r), "g3_baselines.tex": baseline_table(r, "full", "ci"),
             "g3_baselines_split1.tex": baseline_table(r, "split1", "ci90"),
             **{f"g3_settings_{t}.tex": settings_table(r, t) for t in TASK if any(parts(n)[1] == t for n in r["detail"])},
             "macros_g3.tex": "".join(f"\\newcommand{{\\CThreeGThree{k}}}{{{v}}}\n" for k, v in macros(r))}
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
