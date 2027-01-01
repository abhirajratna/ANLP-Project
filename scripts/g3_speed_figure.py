#!/usr/bin/env python3
"""The full sweep as a figure: accuracy against tokens per step, from the output of ``g3_main_test.py``.

    python scripts/g3_speed_figure.py artifacts/c3/g3_main_test.json --out-dir artifacts/c3/g3

Writes g3_speed.{pdf,png} (full test sets, 95% intervals) and g3_speed_split1.{pdf,png} (the report half, 90%).
One panel per model and task; every setting decoded is a point, at the speed it ran at.  C3b and the threshold,
which the main test compares, are in colour; the other baselines are grey, and the tables name them.  Dotted lines
mark the speeds of the main test, 4 and 8.

The bars are each setting's own interval.  Two bars that overlap do not mean "no difference": the test compares the
decoders on the same problems, and its intervals are in g3_main.tex.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figures_t9 as F
import g3_main_test as G
from g3_paper_outputs import DECODER, MODEL, PART, TASK, label
from c3.provenance import sha256_file

WIDTH_IN = 6.3                                          # the text width of the ACL style
STYLE = {G.OURS: (F.COLOR["A"], F.MARKER["A"]), G.MAIN: (F.COLOR["B"], F.MARKER["B"])}


def points(d: dict, policy: str) -> list[tuple[float, dict]]:
    """(tokens per step, accuracy) of every setting of a decoder, from slow to fast."""
    return sorted(((x["tokens_per_step"], x["accuracy"]) for x in d["settings"].get(policy, [])), key=lambda p: p[0])


def figure(r: dict, part: str):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

    plt, (ci, level) = F._plt(), PART[part]
    tasks = [t for t in TASK if any(f"{m}/{t}" in r["detail"] and part in r["detail"][f"{m}/{t}"] for m in MODEL)]
    fig, axes = plt.subplots(len(MODEL), len(tasks), figsize=(WIDTH_IN, 3.5), squeeze=False, sharex=True,
                             layout="constrained")
    for row, m in zip(axes, MODEL):
        for ax, t in zip(row, tasks):
            F._style(ax)
            ax.set_xscale("log", base=2)
            ax.xaxis.set_major_locator(LogLocator(base=2))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_locator(NullLocator())
            d = r["detail"].get(f"{m}/{t}", {}).get(part)
            ax.set_title(label(f"{m}/{t}") + (f" ($N$ = {d['n']:,})" if d else ""), loc="left")
            if d is None:
                ax.text(.5, .5, "not run", transform=ax.transAxes, ha="center", color=F.INK2)
                continue
            for s in G.MAIN_SPEEDS:
                ax.axvline(s, color=F.MUTED, lw=.6, ls=":", zorder=1)
            for p in DECODER:
                pts = points(d, p)
                x, y = [q[0] for q in pts], [q[1]["value"] for q in pts]
                if p not in STYLE:
                    ax.plot(x, y, color=F.AXIS, marker=".", ms=3, lw=.8, zorder=2, label="other baselines")
                    continue
                color, marker = STYLE[p]
                err = [[max(0., q[1]["value"] - q[1][ci][0]) for q in pts], [max(0., q[1][ci][1] - q[1]["value"]) for q in pts]]
                ax.errorbar(x, y, yerr=err, color=color, marker=marker, ms=3.8, mec="white", mew=.5, lw=1.4,
                            elinewidth=.7, zorder=4 if p == G.OURS else 3, label=DECODER[p][1])
    for ax in axes[-1]:
        ax.set_xlabel("tokens per step (log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"accuracy, {level}% interval")
    named = {}
    for ax in axes.flat:
        for h, name in zip(*ax.get_legend_handles_labels()):
            named.setdefault(name, h)
    first = [n for n in (DECODER[G.OURS][1], DECODER[G.MAIN][1], "other baselines") if n in named]
    fig.legend([named[n] for n in first], first, loc="outside upper center", ncol=3, frameon=False)
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result", help="the output of g3_main_test.py")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    r, out = json.loads(Path(a.result).read_text(encoding="utf-8")), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for part, stem in (("full", "g3_speed"), ("split1", "g3_speed_split1")):
        paths = F._save(figure(r, part), out, stem, f"Accuracy against speed; {Path(a.result).name} sha256 {sha256_file(a.result)}")
        print(f"[g3-figure] {', '.join(p.name for p in paths)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
