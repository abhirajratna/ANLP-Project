#!/usr/bin/env python3
"""The 2x2 for the paper: figure, tables and macros, from its artifacts alone.

    python scripts/c1_factorial_outputs.py --factorial artifacts/c1/c1_factorial_llada_fp16_v2.json \
        --tail artifacts/c1/c1_factorial_llada_fp16_tail_v1.json \\
        --binned artifacts/c1/c1_binned_curse_llada_fp16_v1.json \\
        --fine artifacts/c1/c1_factorial_llada_fp16_finebands_v1.json \\
        --two-stage artifacts/c1/two_stage_error_llada_fp16_v1.json

Writes, under ``--out-tables`` and ``--out-figures``:

  c1_factorial.pdf, .png   (figure*) left: Delta(m) in each of the four cells, uniform and k = 4
                           decoder states, with the cell's ECE over uniformly masked positions;
                           right: E1 = Delta(32) - Delta(1) of the same cells split into its three
                           parts, stacked, with E1 and its 95% interval
  c1_factorial.tex         every cell and effect: E1 at matched mask rates, E1, and the three parts
  c1_factorial_curse.tex   Own and the whole winner's curse, without and with tail knots (deviation 25)
  c1_factorial_bands.tex   E1 at matched rates with three and with four bands, and in each of the four (deviation 27)
  macros_c1_factorial.tex  COneFac<Effect or Cell><Quantity><Uni|Dec>[Lo|Hi], COneFacBinned... (spline-free check)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from c1_paper_outputs import COMPONENTS, _table, ci_decimals, est_ci  # noqa: E402

UNI, DEC = "uniform", "decoder:topk_conf:k4"
GRID = (("base_fineweb", "Base, FineWeb"), ("base_gsm8k", "Base, GSM8K"),
        ("instruct_fineweb", "Instruct, FineWeb"), ("instruct_gsm8k", "Instruct, GSM8K"))
EFFECT_NAME = {
    "tuning_on_fineweb": "Tuning, on FineWeb", "tuning_on_gsm8k": "Tuning, on GSM8K",
    "text_in_base": "Text, in Base", "text_in_instruct": "Text, in Instruct",
    "tuning_main": "Tuning, main effect", "text_main": "Text, main effect", "interaction": "Interaction",
    "chat_vs_fewshot_prompt": "Chat minus few-shot prompt", "confounded": "Both at once (seven arms)"}
CELL_NAME = {**{c: n for c, n in GRID}, "instruct_gsm8k_chat": "Instruct, GSM8K, chat"}
QUANTITY = {"E1_matched": "Matched", "E1": "EOne", "delta_own": "Own", "field": "Field", "residual": "Third"}
CURSE = {"delta_own": "OwnTail", "curse": "CurseTail"}       # macros of the tail-knot run
PART_NAME = {"delta_own": "own miscalibration", "field": "field term", "residual": "residual selection"}
MS = (1, 2, 4, 8, 16, 32)


def camel(name: str) -> str:
    return "".join(w.title() for w in name.replace("gsm8k", "gsm").split("_"))


def _rows(res: dict, cells) -> list[str]:
    """Cells, a rule, effects; two rows each.  ``cells(group, key, mask)`` gives the columns."""
    body = []
    for group, names in (("cells", CELL_NAME), ("effects", EFFECT_NAME)):
        if body:
            body.append("\\midrule\n")
        for i, (key, name) in enumerate(names.items()):
            if i:
                body.append("\\addlinespace\n")
            for mask, short in ((UNI, "uniform"), (DEC, "dec. $k{=}4$")):
                body.append(" & ".join([name if mask == UNI else "", short, *cells(group, key, mask)]) + " \\\\\n")
    return body


def _tex(colspec: str, head: list[str], body: list[str]) -> str:
    return _table(colspec, head, body, "the artifact of scripts/c1_factorial.py").replace(
        "scripts/c1_paper_outputs.py", "scripts/c1_factorial_outputs.py", 1)


def table(res: dict) -> str:
    def cells(group, key, mask):
        e = res["by_mask_kind"][mask][group][key]
        return [est_ci(e[q], 3) for q in ("E1_matched", "E1", "delta_own", "field", "residual")]
    return _tex("lllllll", ["Cell or effect", "Masks", "E1, matched rates", "E1", "Own", "E2", "Third"],
                _rows(res, cells))


def curse_table(res: dict, tail: dict) -> str:
    def cells(group, key, mask):
        a, b = (r["by_mask_kind"][mask][group][key] for r in (res, tail))
        return [est_ci(r[q], 3) for q in ("delta_own", "curse") for r in (a, b)]
    return _tex("llllll", ["Cell or effect", "Masks", "Own", "Own, tail knots", "Curse", "Curse, tail knots"],
                _rows(res, cells))


def check_pair(res: dict, tail: dict) -> None:
    """The two runs must differ in the knots alone: same traces, same E1 and draws."""
    if (res["config"]["own_form"], tail["config"]["own_form"]) != ("spline", "spline_tail"):
        raise SystemExit("--factorial must be the main fit and --tail the tail-knot fit")
    if res["inputs"] != tail["inputs"]:
        raise SystemExit("the two runs read different traces")
    for mask in (UNI, DEC):
        for group in ("cells", "effects"):
            for key, q in res["by_mask_kind"][mask][group].items():
                if q["E1"] != tail["by_mask_kind"][mask][group][key]["E1"]:
                    raise SystemExit(f"E1 of {mask} {key} differs between the two runs")


def macros(res: dict, tail: dict) -> str:
    lines = ["% Generated by scripts/c1_factorial_outputs.py -- do not edit by hand."]

    def add(name, e):
        nd = ci_decimals(e, 3)
        for tail, v in (("", e["value"]), ("Lo", e["ci"][0]), ("Hi", e["ci"][1])):
            lines.append(f"\\newcommand{{\\COneFac{name}{tail}}}{{{v:.{nd}f}}}")
    for mask, tag in ((UNI, "Uni"), (DEC, "Dec")):
        r = res["by_mask_kind"][mask]
        for group in ("cells", "effects"):
            for key, qs in r[group].items():
                for q, word in {**QUANTITY, "curse": "Curse"}.items():
                    add(f"{camel(key)}{word}{tag}", qs[q])
                for q, word in CURSE.items():
                    add(f"{camel(key)}{word}{tag}", tail["by_mask_kind"][mask][group][key][q])
    for text, d in res["documents"].items():
        for half in ("fit", "report"):
            lines.append(f"\\newcommand{{\\COneFacDocs{camel(text)}{half.title()}}}{{{d['n_' + half]}}}")
    return "\n".join(lines) + "\n"


def binned_macros(b: dict) -> str:
    """The spline-free check: every cell's curse; Instruct on FineWeb-Edu at equal confidence."""
    lines = []
    for key, c in b["cells"].items():
        e = c["curse"]
        nd = ci_decimals(e, 3)
        for tail, v in (("", e["value"]), ("Lo", e["ci"][0]), ("Hi", e["ci"][1])):
            lines.append(f"\\newcommand{{\\COneFacBinned{camel(key)}Curse{tail}}}{{{v:.{nd}f}}}")
    bands = {tuple(r["conf"]): r for r in b["cells"]["instruct_fineweb"]["bands"]}
    mid = bands[(.5, .7)]                                    # bands from 0.3: below, the mean confidences differ
    used = [r for (lo, hi), r in bands.items() if lo >= .3 and hi <= .999]
    above = sum(r["winners32"]["acc"] > r["all"]["acc"] for r in used)
    for name, v in (("AccWinners", f"{100 * mid['winners32']['acc']:.0f}"), ("AccAll", f"{100 * mid['all']['acc']:.0f}"),
                    ("BandsAbove", above), ("Bands", len(used))):
        lines.append(f"\\newcommand{{\\COneFacBinned{name}}}{{{v}}}")
    return "\n".join(lines) + "\n"


def band_keys(fine: dict) -> list[tuple[str, float, float]]:
    return [(f"E1_rate_{lo}_{hi}", lo, hi) for lo, hi in fine["config"]["mask_rate_bands"]]


def check_fine(res: dict, fine: dict) -> None:
    """The four-band run must differ in the bands alone: same traces, same E1 and draws."""
    if fine["inputs"] != res["inputs"]:
        raise SystemExit("the four-band run read different traces")
    if [hi for _, _, hi in band_keys(fine)] != [.55, .75, .9, 1.0]:
        raise SystemExit("--fine must be a run with --fine-bands")
    for mask in (UNI, DEC):
        for group in ("cells", "effects"):
            for key, q in res["by_mask_kind"][mask][group].items():
                if q["E1"] != fine["by_mask_kind"][mask][group][key]["E1"]:
                    raise SystemExit(f"E1 of {mask} {key} differs between the two runs")


def bands_table(res: dict, fine: dict) -> str:
    keys = band_keys(fine)

    def cells(group, key, mask):
        f = fine["by_mask_kind"][mask][group][key]
        return [est_ci(e, 3) for e in (res["by_mask_kind"][mask][group][key]["E1_matched"], f["E1_matched"],
                                       *(f[k] for k, _, _ in keys))]
    return _tex("llllllll", ["Cell or effect", "Masks", "3 bands", "4 bands", *(f"$({lo:g},{hi:g}]$" for _, lo, hi in keys)],
                _rows(res, cells))


def verdict(e: dict) -> int:
    """1 or -1: the interval lies on that side of 0; 0: it holds 0."""
    return 1 if e["ci"][0] > 0 else -1 if e["ci"][1] < 0 else 0


def fine_macros(res: dict, fine: dict) -> str:
    """COneFacFine<Effect or Cell>{Matched,Low,LowMid,HighMid,Top}<Uni|Dec>[Lo|Hi]; COneFacFineAgree<Uni|Dec> of
    COneFacFineEffects effects have the same sign and side of 0 with three and four bands."""
    lines = []
    words = dict(zip((k for k, _, _ in band_keys(fine)), ("Low", "LowMid", "HighMid", "Top")))
    for mask, tag in ((UNI, "Uni"), (DEC, "Dec")):
        r = fine["by_mask_kind"][mask]
        for group in ("cells", "effects"):
            for key, qs in r[group].items():
                for q, word in {"E1_matched": "Matched", **words}.items():
                    e, nd = qs[q], ci_decimals(qs[q], 3)
                    for tail, v in (("", e["value"]), ("Lo", e["ci"][0]), ("Hi", e["ci"][1])):
                        lines.append(f"\\newcommand{{\\COneFacFine{camel(key)}{word}{tag}{tail}}}{{{v:.{nd}f}}}")
        three = res["by_mask_kind"][mask]["effects"]
        same = {k: verdict(e["E1_matched"]) == verdict(three[k]["E1_matched"])
                and (e["E1_matched"]["value"] > 0) == (three[k]["E1_matched"]["value"] > 0) for k, e in r["effects"].items()}
        print(f"[factorial-outputs] {mask}: three and four bands disagree on", [k for k, ok in same.items() if not ok] or "no effect")
        lines.append(f"\\newcommand{{\\COneFacFineAgree{tag}}}{{{sum(same.values())}}}")
    lines.append(f"\\newcommand{{\\COneFacFineEffects}}{{{len(EFFECT_NAME)}}}")
    return "\n".join(lines) + "\n"


def two_stage_macros(d: dict) -> str:
    """COneFacTwoStage...: one-step bootstrap draws against full refits, over every cell, mask kind and term."""
    terms = [t for c in d["cells"].values() for m in c.values() for t in m["terms"].values()]
    n = {m["n_exact"] for c in d["cells"].values() for m in c.values()}
    if len(d["cells"]) != 4 or len(n) != 1:
        raise SystemExit("--two-stage must hold four cells with one number of refits")
    sd = [t["sd_ratio"] for t in terms]
    vals = {"MaxErr": f"{100 * max(t['rms_over_width'] for t in terms):.1f}", "SdMin": f"{min(sd):.3f}",
            "SdMax": f"{max(sd):.3f}", "Refits": n.pop()}
    return "".join(f"\\newcommand{{\\COneFacTwoStage{k}}}{{{v}}}\n" for k, v in vals.items())


def figure(res: dict, out: Path) -> list[Path]:
    import figures_t9 as F
    plt = F._plt()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig = plt.figure(figsize=(6.9, 3.0), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.12, 1])
    axes = left.subplots(2, 2, sharex=True, sharey=True)
    style = {UNI: (F.COLOR["A"], "o", "uniform states"), DEC: (F.COLOR["B"], "s", "decoder states, $k{=}4$")}
    for ax, (cell, title) in zip(axes.flat, GRID):
        F._style(ax)
        for mask, (color, marker, _) in style.items():
            q = [res["by_mask_kind"][mask]["cells"][cell][f"delta_{m}"] for m in MS]
            ax.fill_between(MS, [e["ci"][0] for e in q], [e["ci"][1] for e in q], color=color, alpha=.18, linewidth=0)
            ax.plot(MS, [e["value"] for e in q], color=color, marker=marker, linewidth=1.2, markersize=3,
                    markeredgecolor="white", markeredgewidth=.4, zorder=3)
        ax.axhline(0, color=F.AXIS, linewidth=.6, zorder=0)
        ax.axhline(res["by_mask_kind"][UNI]["contributing"][cell]["ece"], color=F.MUTED, linewidth=.9,
                   linestyle=(0, (1, 1.5)), zorder=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(MS, [str(m) for m in MS])
        ax.minorticks_off()
        ax.set_title(title, fontsize=7)
    for ax in axes[1]:
        ax.set_xlabel("field size $m$", fontsize=7)
    left.supylabel("$\\Delta(m)$: confidence $-$ accuracy", fontsize=7)
    left.legend(handles=[*(Line2D([], [], color=c, marker=m, markersize=3, linewidth=1.2, label=n)
                           for c, m, n in style.values()),
                         Line2D([], [], color=F.MUTED, linewidth=.9, linestyle=(0, (1, 1.5)), label="ECE, uniform states")],
                loc="outside upper center", ncol=3, frameon=False, fontsize=6.5, columnspacing=1, handletextpad=.4)

    ax = right.subplots()
    F._style(ax, grid_y=False)
    ys, labels = [], []
    for i, (cell, title) in enumerate(GRID):
        for j, (mask, short) in enumerate(((UNI, "uniform"), (DEC, "decoder"))):
            y = -(i * 2.5 + j)
            ys.append(y)
            labels.append(f"{title}, {short}")
            c = res["by_mask_kind"][mask]["cells"][cell]
            ends = {True: 0.0, False: 0.0}              # positive parts to the right, negative to the left
            for key, _, color, _ in COMPONENTS:
                v = c[key]["value"]
                ax.barh(y, v, left=ends[v >= 0], height=.72, color=color, edgecolor="white", linewidth=.8, zorder=2)
                ends[v >= 0] += v
            e = c["E1"]
            ax.plot(e["ci"], [y, y], color=F.INK, linewidth=.9, zorder=4)
            ax.plot([e["value"]], [y], linestyle="none", marker="D", markersize=3.6, color=F.INK,
                    markeredgecolor="white", markeredgewidth=.5, zorder=5)
    ax.set_yticks(ys, labels, fontsize=6)
    ax.locator_params(axis="x", nbins=5)
    ax.axvline(0, color=F.AXIS, linewidth=.6, zorder=1)
    ax.set_xlabel("contribution to E1 $=\\Delta(32)-\\Delta(1)$", fontsize=7)
    right.legend(handles=[*(Patch(facecolor=c, label=PART_NAME[k]) for k, _, c, _ in COMPONENTS),
                          Line2D([], [], color=F.INK, marker="D", markersize=3.6, linewidth=.9, label="E1, 95% interval")],
                 loc="outside upper center", ncol=2, frameon=False, fontsize=6.5, columnspacing=1, handletextpad=.4)
    paths = F._save(fig, out, "c1_factorial", "C1: selection gap and its three parts in the model x text 2x2")
    plt.close(fig)
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--factorial", required=True)
    ap.add_argument("--tail", required=True)
    ap.add_argument("--binned", required=True)
    ap.add_argument("--fine", required=True)
    ap.add_argument("--two-stage", required=True)
    ap.add_argument("--out-tables", default="paper/tables/c1")
    ap.add_argument("--out-figures", default="paper/figures/c1")
    a = ap.parse_args(argv)
    res, tail, binned, fine = (json.loads(Path(p).read_text()) for p in (a.factorial, a.tail, a.binned, a.fine))
    check_pair(res, tail)
    if binned["inputs"] != res["inputs"]:
        raise SystemExit("the spline-free check read different traces")
    check_fine(res, fine)
    t, f = Path(a.out_tables), Path(a.out_figures)
    t.mkdir(parents=True, exist_ok=True)
    f.mkdir(parents=True, exist_ok=True)
    (t / "c1_factorial.tex").write_text(table(res), encoding="utf-8")
    (t / "c1_factorial_curse.tex").write_text(curse_table(res, tail), encoding="utf-8")
    (t / "macros_c1_factorial.tex").write_text(macros(res, tail) + binned_macros(binned) + fine_macros(res, fine)
                                             + two_stage_macros(json.loads(Path(a.two_stage).read_text())), encoding="utf-8")
    (t / "c1_factorial_bands.tex").write_text(bands_table(res, fine), encoding="utf-8")
    print("[factorial-outputs]", *(p.name for p in figure(res, f)), "c1_factorial.tex c1_factorial_curse.tex c1_factorial_bands.tex macros_c1_factorial.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
