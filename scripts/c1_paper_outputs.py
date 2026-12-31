#!/usr/bin/env python3
"""C1 for the paper: tables, figures and macros from the analysis' result files alone.

    python scripts/c1_paper_outputs.py                       # results/  ->  paper/{tables,figures}/c1/
    python scripts/c1_paper_outputs.py --results /tmp/results --main-arm DreamBase

Reads what ``prereg/analysis_commands.sh`` writes under ``--results`` (no traces, no GPU,
no model; the cluster has no matplotlib, the laptop does):

  c1/<Label>/results.json (+ macros.tex)       E1, E2, ECE, Eq. 2/3, per mask arm
  c1/<Label>_knots5|_knots13|_clean|_additive/ sensitivity variants of the same (additive: the
                                               additive context calibrator, E1/E2 only)
  c1/summary/c1_summary.json                   Holm across models x datasets, gamma_2..4 within
                                               arm, ``claimed``, ``holm_m``, ``holm_missing``
                                               (summarize_c1.py)
  e3/<Label>/results.json (+ macros.tex)       decoder vs matched-uniform / grid at equal confidence
  t8/<Label>/ablation.json (+ macros.tex)      position, token type, temperature (and precision)

and writes, under ``--out-tables`` (default paper/tables/c1) and ``--out-figures``
(default paper/figures/c1):

  c1_main.tex          main table, page width (\\input in a table*): per arm and mask arm, E1 and
                       E2 with 95% CI, the other two parts of E1 (Own, Third; the three sum to
                       E1), beta_z of Eq. 2 without (beta_z) and
                       with state FE (beta_z^FE), values only; the seven Holm arms
  c1_timesplit.tex     the same columns for the time-split arms (code archive)
  c1_main_col.tex      one column: E1 and E2 point estimates with the Holm / declared markers
  c1_e2_frozen.tex     E2 and uniform/decoder ECE as pre-registered beside the corrected values
                       (deviation 20); needs a root written by merge_c1_corrected.py
  c1_beta.tex          beta_z with 95% CIs, no FE and FE
  c1_gamma.tex         gamma_2..gamma_4 of Eq. 3 (with state FE) and the Holm p within the arm
  c1_shared.tex        the shared-error term E_m[pi(l,s) - a] at m = 1 and 32, and the within-state
                       ICC of the residuals a - pi(l,s)
  c1_sensitivity.tex   E1 / E2 under 5, 9, 13 knots, without contaminated documents, and E2 with
                       the additive context calibrator
  c1_curse.tex         Own and the whole winner's curse (E2 + Third) with 9 knots and, from ``--tail``,
                       with three more in the upper tail (deviations 23 and 24); the seven Holm arms
  c1_e3.tex            E3, type effect at equal confidence, matched-uniform and grid references
  c1_t8.tex            T8, E1 and E2 without / with position, token type, temperature controls
  c1_t8_precision.tex  T8 precision (fp16 vs 4-bit), when the run exists
  macros_c1.tex        ``\\input`` of every per-arm macros.tex (copied to macros/) plus the macros
                       the analysis does not write: Holm decisions, ``claimed`` flags and counts,
                       the family size and missing members (``\\COneHolmFootnote``), the E2
                       contrast (also under each sensitivity variant), declared flags, the
                       shared-error term and ICC, gamma_2..4 with their Holm p, the native gap
                       of committed tokens per |M_t| group
  c1_sources.json      every input with its sha256, and a c3/provenance.py stamp
  c1_overview          (figure*) Delta(m) of the 7 primary arms, uniform vs decoder k = 4, with the
                       uniform-state ECE; 8th panel: that ECE vs the native gap of committed tokens
  c1_mechanisms        (figure*) E1 per arm and kind of state split into own / field / shared-error
                       point estimates; the additive-calibrator field term as a sensitivity marker
  c1_delta_m_all, c1_field_m_all           Delta(m), field(m) vs m, one panel per arm
  c1_delta_m_<Label>, c1_reliability_<Label>, c1_e3_<Label>   for the main arm
                       (``.pdf`` and ``.png``, ACL widths)

Missing arms, mask arms, variants or summaries are shown as ``---`` (an em dash in LaTeX), never
a crash: results land arm by arm, and the 110M and 8B arms live under two Ada accounts.

Table markers (one superscript): ``*`` claimed: declared AND Holm-rejected in its family (the
``claimed`` field of the summary; in c1_gamma.tex: Holm-rejected within the arm); ``\\dagger``
declared (CI excludes 0 and the effect exceeds 2 x floor); ``\\ddagger`` the 95% CI of the number shown (beta_z,
or in T8 the paired with-minus-without difference) excludes 0; ``\\S`` the Eq. 2 fit did not
converge.  ``TS`` in an arm name is the time-split set.  The preamble needs ``booktabs``.  Every
table is a bare ``tabular`` inside a ``\\footnotesize`` group; the caption is the paper's.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from c3.provenance import collect as provenance, sha256_file  # noqa: E402

# --------------------------------------------------------------------------- arms
# Label order of prereg/analysis_commands.sh, with the name the paper prints.
MAIN_ARMS = {
    "LladaBase": "LLaDA Base",
    "DreamBase": "Dream Base",
    "LladaInstructGsm": "LLaDA-I GSM8K",
    "LladaInstructMbpp": "LLaDA-I MBPP",
    "DreamInstructGsm": "Dream-I GSM8K",
    "DreamInstructMbpp": "Dream-I MBPP",
    "Mdlm": "MDLM-110M",
}
TIMESPLIT_ARMS = {                      # TS = the time-split set (T4), guaranteed unseen
    "LladaBaseTimeSplit": "LLaDA Base TS",
    "DreamBaseTimeSplit": "Dream Base TS",
    "MdlmTimeSplit": "MDLM-110M TS",
}
KNOWN = {**MAIN_ARMS, **TIMESPLIT_ARMS}
# The two arms of the E1 / E2 Holm families (PRIMARY_ARMS of analysis_commands.sh).
PRIMARY_MASKS = ("uniform", "decoder:topk_conf:k4")
MASK_NAME = {"uniform": "uniform", "decoder:topk_conf:k4": "dec. $k{=}4$"}
E3_KS = (2, 4, 8)
VARIANTS = {"knots5": "KnotsFive", "knots13": "KnotsThirteen", "clean": "Clean",
            "additive": "Additive"}
GAMMAS = {"gamma_2": "Two", "gamma_3": "Three", "gamma_4": "Four"}
SHARED_MS = (1, 32)                     # field sizes of the shared-error table
DASH = "---"
FIG_ARMS_PER_ROW = 4

_WORDS = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen", 32: "ThirtyTwo",
          64: "SixtyFour", 128: "OneTwentyEight", 256: "TwoFiftySix"}
_KIND_TAGS = {"uniform": "Uni", "decoder": "Dec", "uniform_matched": "UniMatched"}


def arm_tag(arm: str) -> str:
    """Digit-free macro tag of a mask arm; the same rule as scripts/analyze_traces.py."""
    kind, *rest = arm.split(":")
    tag = _KIND_TAGS.get(kind, kind.title().replace("_", ""))
    for part in rest:
        if part[:1] == "k" and part[1:].isdigit():
            tag += "K" + _WORDS[int(part[1:])]
        else:
            tag += "".join(w.title() for w in part.split("_"))
    return tag


def display(label: str) -> str:
    return KNOWN.get(label) or tex_escape(label)


def tex_escape(s: str) -> str:
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"),
                 ("#", "\\#"), ("$", "\\$"), ("{", "\\{"), ("}", "\\}")):
        s = s.replace(a, b)
    return s


# --------------------------------------------------------------------------- loading
def _read(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        print(f"[c1-paper] unreadable {path}: {exc}", file=sys.stderr)
        return None


class Results:
    """Every result file under a results root; anything missing is simply None."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.sources: dict[str, Path] = {}      # relative name -> file actually read
        c1 = self.root / "c1"
        self.labels = [l for l in KNOWN if (c1 / l / "results.json").exists()]
        if c1.is_dir():                          # arms this script does not know, kept in the table
            extra = sorted(d.name for d in c1.iterdir()
                           if (d / "results.json").exists() and d.name != "summary"
                           and d.name not in KNOWN
                           and not any(d.name.endswith("_" + v) for v in VARIANTS))
            self.labels += extra
        self.c1 = {l: self._get(f"c1/{l}/results.json") for l in self.labels}
        self.variant = {(l, v): self._get(f"c1/{l}_{v}/results.json")
                        for l in self.labels for v in VARIANTS}
        self.summary = self._get("c1/summary/c1_summary.json")
        self.e3 = {l: self._get(f"e3/{l}/results.json") for l in KNOWN}
        self.t8 = {l: self._get(f"t8/{l}/ablation.json") for l in KNOWN}
        self.precision = self._get("t8/LladaBasePrecision/ablation.json")
        self.t8_labels = [l for l in KNOWN if self.t8.get(l)]
        self.e3_labels = [l for l in KNOWN if self.e3.get(l)]
        self.tail = {}                           # (label, mask) -> {"delta_own", "curse"}
        self._holm = {}
        for row in (self.summary or {}).get("rows", []):
            self._holm[(row["model"], row["arm"])] = row

    def load_tail(self, root: Path) -> None:
        """Own and the whole curse of the tail-knot run (deviation 24), and nothing else of it: its
        E2 is not to be read.  E1 takes no calibrator, so it must be the main run's."""
        for label in MAIN_ARMS:
            p = Path(root) / f"{label}_tail" / "results.json"
            res = _read(p) if p.exists() else None
            if not res:
                continue
            if res["config"]["own_form"] != "spline_tail":
                raise SystemExit(f"{p}: not a tail-knot run")
            self.sources[f"tail/{label}"] = p
            for mask in PRIMARY_MASKS:
                new, old = res["by_mask_kind"][mask], self.kind(label, mask)
                if old and abs(new["contrast"]["value"] - old["contrast"]["value"]) > 1e-9:
                    raise SystemExit(f"{p} {mask}: E1 differs from the main run")
                self.tail[label, mask] = {k: new["contrasts_two_stage"][k] for k in ("delta_own", "curse")}

    def _get(self, rel: str):
        p = self.root / rel
        if not p.exists():
            return None
        data = _read(p)
        if data is not None:
            self.sources[rel] = p
        return data

    def kind(self, label: str, mask: str, variant: str | None = None):
        res = self.variant.get((label, variant)) if variant else self.c1.get(label)
        return ((res or {}).get("by_mask_kind") or {}).get(mask)

    def holm(self, label: str, mask: str):
        return self._holm.get((label, mask))


# --------------------------------------------------------------------------- number cells
def _ok(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def num(x, nd: int = 3) -> str:
    """A signed number for math mode; ``---`` when missing; scientific when absurdly large
    (a quasi-separated Eq. 2 fit)."""
    if not _ok(x):
        return DASH
    if abs(x) >= 100:
        mant, exp = f"{x:.1e}".split("e")
        return f"${mant}{{\\times}}10^{{{int(exp)}}}$"
    s = f"{x:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return f"${s}$"


def _bare(x, nd=3) -> str:
    return num(x, nd).strip("$")


def est_ci(e, nd: int = 3, marks: str = "") -> str:
    """``$v$`` + marker superscript + ``{\\scriptsize[lo, hi]}`` from ``{value, ci}``; ``---``
    when absent.  ``marks`` is the output of :func:`sup`."""
    if not e or not _ok(e.get("value")):
        return DASH
    ci = e.get("ci") or [None, None]
    if not (_ok(ci[0]) and _ok(ci[1])):
        return num(e["value"], nd) + marks
    lo, hi = _bare(ci[0], nd), _bare(ci[1], nd)
    if "---" in (lo, hi):
        return num(e["value"], nd) + marks
    nd = ci_decimals(e, nd)
    lo, hi = _bare(ci[0], nd), _bare(ci[1], nd)
    return f"{num(e['value'], nd)}{marks} {{\\scriptsize[${lo}$, ${hi}$]}}"


def ci_decimals(e, nd: int = 3) -> int:
    """``nd``, raised (up to 5) where rounding misleads: an interval that excludes 0 printed with
    a 0.000 end, or a nonzero-width interval printed as [x, x]."""
    ci = e["ci"]
    while nd < 5:
        lo, hi = float(f"{ci[0]:.{nd}f}"), float(f"{ci[1]:.{nd}f}")   # floats: -0.000 == 0.000
        if not ((ci_excludes_zero(e) and 0.0 in (lo, hi)) or (lo == hi and ci[0] != ci[1])):
            break
        nd += 1
    return nd


def ci_excludes_zero(e) -> bool:
    ci = (e or {}).get("ci")
    return bool(ci and _ok(ci[0]) and _ok(ci[1]) and (ci[0] > 0 or ci[1] < 0))


def pval(p) -> str:
    if not _ok(p):
        return DASH
    return "$<0.001$" if p < 0.001 else f"${p:.3f}$"


def sup(*syms: str) -> str:
    """Markers as one superscript (``$^{*,\\dagger}$``); empty when there are none."""
    syms = [x for x in syms if x]
    return "$^{" + ",".join(syms) + "}$" if syms else ""


def claimed(c) -> bool:
    """Declared AND Holm-rejected (the ``claimed`` field of summarize_c1.py).  A summary of the
    older schema has no such field: it is rebuilt from its two parts, which is its definition."""
    if not c:
        return False
    if "claimed" in c:
        return bool(c["claimed"])
    return bool(c.get("holm_reject")) and bool(c.get("declared"))


def claimed_marker(h, key: str) -> str:
    return "*" if claimed((h or {}).get(key)) else ""


def declared_marker(c) -> str:
    return "\\dagger" if c and c.get("declared") else ""


def beta(r, key: str):
    """(estimate, markers) of beta_z from a mask arm's regression block, or (None, '')."""
    b = ((r or {}).get("regression") or {}).get(key, {})
    b = b.get("beta_z") if isinstance(b, dict) else None
    if not b or not _ok(b.get("value")):
        return None, ""
    ok = b.get("point_converged", True) and not (b.get("n_nonconverged_draws") or 0)
    return b, ("" if ok else "\\S")


# --------------------------------------------------------------------------- tables
HEADER = ("% Generated by scripts/c1_paper_outputs.py from {src} -- do not edit by hand.\n"
          "% Needs booktabs.  --- is an em dash: the arm or variant is not in the results.\n")
OPEN = "\\begingroup\\footnotesize\\setlength{\\tabcolsep}{2.5pt}\n"
CLOSE = "\\endgroup\n"


def _table(colspec: str, head: list[str], body: list[str], src: str):
    out = [HEADER.format(src=src), OPEN, f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n",
           " & ".join(head) + " \\\\\n\\midrule\n"]
    out += body
    out += ["\\bottomrule\n\\end{tabular}\n", CLOSE]
    return "".join(out)


def _arm_rows(R: Results, labels: list[str], cells, ncols: int, empty=None):
    """One group of rows per label: label in the first row, ``\\addlinespace`` between groups."""
    rows = []
    for gi, label in enumerate(labels):
        if gi:
            rows.append("\\addlinespace\n")
        for mi, mask in enumerate(PRIMARY_MASKS):
            cs = cells(label, mask)
            rows.append(" & ".join([display(label) if mi == 0 else "", MASK_NAME[mask], *cs])
                        + " \\\\\n")
    if not labels:
        rows.append(" & ".join([DASH, ""] + [DASH] * ncols) + " \\\\\n")
    return rows


def labels_for_main(R: Results) -> list[str]:
    """Every main arm, present or not (a missing one is a row of dashes), then the time-split
    and unknown arms that exist."""
    return list(MAIN_ARMS) + [l for l in R.labels if l not in MAIN_ARMS]


def point(e, nd: int, bad: str = "") -> str:
    """The value alone, with ``\\ddagger`` when its CI excludes 0 (and ``bad``: e.g. \\S)."""
    if not e or not _ok(e.get("value")):
        return DASH
    return num(e["value"], nd) + sup("\\ddagger" if ci_excludes_zero(e) else "", bad)


CLAIMED_NOTE = ("% * = claimed: declared (dagger) and rejected by Holm in its family; the family size and\n"
                "% any missing member are in \\COneHolmFootnote (macros_c1.tex).\n")


def part(r, key: str) -> str:
    """The (32) - (1) contrast of one term of the split, value only."""
    v = _contrast(r, key)
    return DASH if v is None else num(v, 3)


def main_table(R: Results, time_split: bool = False) -> str:
    """The Holm arms (``time_split=False``, the paper's Table 2) or the time-split arms only
    (``c1_timesplit``, code archive): the same columns either way."""
    def cells(label, mask):
        r, h = R.kind(label, mask), R.holm(label, mask)
        if r is None:
            return [DASH] * 6
        e1, e2 = r.get("contrast"), r.get("field_contrast")     # Own + E2 + Third = E1
        b0, m0 = beta(r, "eq2_nofe")
        b1, m1 = beta(r, "eq2_fe")
        return [est_ci(e1, 3, sup(claimed_marker(h, "contrast"), declared_marker(e1))),
                part(r, "delta_own"),
                est_ci(e2, 3, sup(claimed_marker(h, "field_contrast"), declared_marker(e2))),
                part(r, "residual"),
                point(b0, 2, m0), point(b1, 2, m1)]

    head = ["Arm", "Masks", "E1", "Own", "E2", "Third", "$\\beta_z$", "$\\beta_z^{\\mathrm{FE}}$"]
    labels = [l for l in labels_for_main(R) if l.endswith("TimeSplit") == time_split]
    body = _arm_rows(R, labels, cells, 6)
    return _table("lllrlrll", head, body,
                  "results/c1/<Label>/results.json, results/c1/summary/c1_summary.json") + CLAIMED_NOTE


def frozen_table(R: Results) -> str:
    """Deviation 20: the pre-registered E2 (calibrators held fixed) and ECE (states of >= 32 masked
    positions only) beside the corrected ones."""
    def cells(label, mask):
        r = R.kind(label, mask) or {}
        ece = lambda k: num((r.get(k) or {}).get("ece"), 3) if r.get(k) else DASH  # noqa: E731
        f, c = r.get("field_contrast_frozen"), r.get("field_contrast")
        return [est_ci(f, 3, sup(declared_marker(f))), est_ci(c, 3, sup(declared_marker(c))),
                ece("ece_frozen"), ece("ece")] if f else [DASH] * 4

    head = ["Arm", "Masks", "E2, frozen", "E2, corrected", "ECE, frozen", "ECE, corrected"]
    body = _arm_rows(R, labels_for_main(R), cells, 4)
    return _table("llllrr", head, body, "results/c1/<Label>/results.json (merge_c1_corrected.py)")


def main_col_table(R: Results) -> str:
    def cells(label, mask):
        r, h = R.kind(label, mask), R.holm(label, mask)
        if r is None:
            return [DASH, DASH]
        e1, e2 = r.get("contrast"), r.get("field_contrast")
        def pt(c, key):
            if not c or not _ok(c.get("value")):
                return DASH
            return num(c["value"], 3) + sup(claimed_marker(h, key), declared_marker(c))
        return [pt(e1, "contrast"), pt(e2, "field_contrast")]

    head = ["Arm", "Masks", "E1", "E2"]
    body = _arm_rows(R, labels_for_main(R), cells, 2)
    return _table("llll", head, body, "results/c1/<Label>/results.json and the Holm summary") + CLAIMED_NOTE


def with_regression(R: Results) -> list[str]:
    """The main arms, and any other arm for which Eq. 2-3 were fitted (the time-split runs skip them)."""
    return [l for l in labels_for_main(R)
            if l in MAIN_ARMS or any((R.kind(l, k) or {}).get("regression") for k in PRIMARY_MASKS)]


def beta_table(R: Results) -> str:
    """Eq. 2 beta_z, no FE and FE, with 95% CIs (the main table gives the values only)."""
    def cells(label, mask):
        r = R.kind(label, mask)
        if r is None:
            return [DASH, DASH]
        return [est_ci(b, 2, sup(m)) for b, m in (beta(r, "eq2_nofe"), beta(r, "eq2_fe"))]

    body = _arm_rows(R, with_regression(R), cells, 2)
    return _table("llll", ["Arm", "Masks", "$\\beta_z$, no FE", "$\\beta_z$, FE"], body,
                  "results/c1/<Label>/results.json (regression.eq2_nofe, eq2_fe)")


def gamma_cell(g, key: str) -> list[str]:
    """[estimate with the Holm marker, Holm p] of one gamma_k from the summary row."""
    c = (g or {}).get(key)
    if not c or not _ok(c.get("value")):
        return [DASH, DASH]
    return [num(c["value"], 2) + sup("*" if c.get("holm_reject") else ""), pval(c.get("p_holm"))]


def gamma_table(R: Results) -> str:
    """gamma_2..gamma_4 of Eq. 3 with state FE (rank 2, 3, 4 against rank 1), and the Holm p
    within the arm (three tests per row, summarize_c1.py)."""
    def cells(label, mask):
        h = R.holm(label, mask)
        out = []
        for key in GAMMAS:
            out += gamma_cell((h or {}).get("gamma"), key)
        return out

    head = ["Arm", "Masks"]
    for k in (2, 3, 4):
        head += [f"$\\gamma_{k}$", f"$p_{{\\mathrm{{Holm}}}}(\\gamma_{k})$"]
    body = _arm_rows(R, with_regression(R), cells, 6)
    return _table("llrrrrrr", head, body, "results/c1/summary/c1_summary.json (rows[].gamma)") + (
        "% Eq. 3 with state fixed effects: rank 2, 3, 4 of the retained top ranks against rank 1.  * = Holm-\n"
        "% rejected within the row (three tests).  An arm without a summary row is ---.\n")


def shared_table(R: Results) -> str:
    """The specification check of prop:select: the third term E_m[pi(l,s) - a] of the gap split
    (``decomposition[].residual``) at m = 1 and m = 32, and the ICC(1) of a - pi(l,s) within
    states (``icc_residuals``), which is descriptive: it neither implies nor excludes the third term."""
    def cells(label, mask):
        r = R.kind(label, mask)
        if r is None:
            return [DASH] * 3
        out = [est_ci(residual_at(r, m), 3) for m in SHARED_MS]
        icc = (r.get("icc_residuals") or {})
        out.append(est_ci({"value": icc.get("icc"), "ci": icc.get("ci")}, 3) if icc else DASH)
        return out

    head = ["Arm", "Masks"] + [f"$m{{=}}{m}$" for m in SHARED_MS] + ["ICC"]
    body = _arm_rows(R, labels_for_main(R), cells, 3)
    return _table("llccc", head, body, "results/c1/<Label>/results.json (decomposition, icc_residuals)") + (
        "% m = 1, 32: E_m[pi(l,s) - a], residual selection (zero under prop:select).  ICC: intra-class\n"
        "% correlation of the residuals a - pi(l,s) within states, 95% document-bootstrap CI.\n")


def residual_at(r, m: int):
    """``{value, ci}`` of the shared-error term at field size ``m``, or None."""
    for row in (r or {}).get("decomposition") or []:
        if row.get("m") == m and _ok(row.get("residual")):
            return {"value": row["residual"], "ci": row.get("residual_ci")}
    return None


def sensitivity_table(R: Results) -> str:
    def cells(label, mask):
        base = R.kind(label, mask)
        out = []

        def point(r, key):
            c = (r or {}).get(key)
            return num(c["value"], 3) + sup(declared_marker(c)) if c and _ok(c.get("value")) else DASH

        out.append(point(base, "contrast"))
        out.append(point(R.kind(label, mask, "clean"), "contrast"))
        out.append(point(R.kind(label, mask, "knots5"), "field_contrast"))
        out.append(point(base, "field_contrast"))
        out.append(point(R.kind(label, mask, "knots13"), "field_contrast"))
        out.append(point(R.kind(label, mask, "clean"), "field_contrast"))
        out.append(point(R.kind(label, mask, "additive"), "field_contrast"))
        return out

    head = ["Arm", "Masks", "E1", "E1 clean", "E2, 5 kn.", "E2, 9 kn.", "E2, 13 kn.", "E2 clean",
            "E2 add."]
    body = _arm_rows(R, labels_for_main(R), cells, 7)
    return _table("llccccccc", head, body,
                  "results/c1/<Label>, <Label>_knots5, <Label>_knots13, <Label>_clean, "
                  "<Label>_additive") + (
        "% E2 add. = E2 with the additive context calibrator (plan v2 T6(2)); the interacted one is\n"
        "% primary (the 9-knot column).  E1 takes no calibrator: the additive run's E1 is the primary's.\n"
        "% Markers: dagger = declared.\n")


def curse_table(R: Results) -> str:
    """Deviations 23 and 24, side by side whatever they show."""
    def cells(label, mask):
        r = R.kind(label, mask) or {}
        two, tail = r.get("contrasts_two_stage") or {}, R.tail.get((label, mask)) or {}
        return [num((r.get("contrast") or {}).get("value"), 3)] + [
            est_ci(src.get(key), 3) for src in (two, tail) for key in ("delta_own", "curse")]

    head = ["Arm", "Masks", "E1", "Own", "Curse", "Own, tail knots", "Curse, tail knots"]
    body = _arm_rows(R, list(MAIN_ARMS), cells, 5)
    return _table("llrllll", head, body, "results/c1/<Label>/results.json and the --tail runs")


def _e3_arms(R: Results) -> list[tuple[str, int]]:
    found = set()
    for res in R.e3.values():
        for key in (res or {}).get("comparisons", {}):
            stem = key.rsplit("_vs_", 1)[0]
            parts = stem.split(":")
            if len(parts) == 3 and parts[2][1:].isdigit():
                found.add((parts[1], int(parts[2][1:])))
    return sorted(found | {("topk_conf", k) for k in E3_KS})


def e3_table(R: Results) -> str:
    def side(res, key):
        c = ((res or {}).get("comparisons") or {}).get(key)
        if not c or "error" in c or "type_effect" not in c:
            return [DASH, DASH]
        te = c["type_effect"]
        return [est_ci(te, 3), pval((c.get("type_test") or {}).get("p"))]

    body = []
    labels = list(MAIN_ARMS) + [l for l in R.e3_labels if l not in MAIN_ARMS]
    for gi, label in enumerate(labels):
        if gi:
            body.append("\\addlinespace\n")
        res = R.e3.get(label)
        if res is None:               # no E3 for this arm yet: one row, not three
            body.append(" & ".join([display(label), DASH] + [DASH] * 4) + " \\\\\n")
            continue
        for ai, (pol, k) in enumerate(_e3_arms(R)):
            cells = side(res, f"decoder:{pol}:k{k}_vs_matched") + side(res, f"decoder:{pol}:k{k}_vs_grid")
            name = f"${k}$" if pol == "topk_conf" else f"{tex_escape(pol)}, ${k}$"
            body.append(" & ".join([display(label) if ai == 0 else "", name, *cells]) + " \\\\\n")
    head = ["Arm", "$k$", "Matched uniform", "$p$", "Uniform grid", "$p$"]
    return _table("lllrlr", head, body, "results/e3/<Label>/results.json") + (
        "% type effect = pi_ref(l) - pi_dec(l) averaged over decoder positions; > 0: at equal\n"
        "% confidence the decoder's tokens are right less often.  p: sup-t test of the whole curve.\n")


T8_CONTROLS = (("position", "E1_contrast", "E2_field_contrast"),
               ("token_type", "E1_contrast", "E2_field_contrast"),
               ("temperature_logodds", "E1_contrast", None))


def _t8_row(res, mask: str, effect: str | None, control: str):
    """(without, with, difference) of one T8 row, or Nones."""
    if effect is None:
        return None, None, None
    for r in (res or {}).get("rows", []):
        if r["arm"] == mask and r["control"] == control and r["effect"] == effect:
            return r["without"], r["with"], r["difference"]
    return None, None, None


def t8_table(R: Results) -> str:
    def cells(label, mask):
        res = R.t8.get(label)
        out = []
        for col in (1, 2):                    # 1: E1, 2: E2
            base = None
            vals = []
            for ctrl in T8_CONTROLS:
                wo, wi, diff = _t8_row(res, mask, ctrl[col], ctrl[0])
                if base is None and wo is not None:
                    base = wo
                vals.append((wi, diff))
            out.append(num(base["value"], 3) if base else DASH)
            for wi, diff in vals:
                out.append(num(wi["value"], 3) + sup("\\ddagger" if ci_excludes_zero(diff) else "")
                           if wi else DASH)
        return out

    head = ["Arm", "Masks", "E1", "+pos.", "+type", "+temp.", "E2", "+pos.", "+type", "+temp."]
    # no control runs on the time-split set: its rows would be all dashes
    body = _arm_rows(R, [l for l in labels_for_main(R) if not l.endswith("TimeSplit")], cells, 8)
    return _table("llrrrrrrrr", head, body, "results/t8/<Label>/ablation.json") + (
        "% E1 = Delta(32)-Delta(1), E2 = field(32)-field(1), without control and with it.  There is\n"
        "% no E2 row for temperature (it recalibrates Delta only).  Markers: \\ddagger = the paired\n"
        "% difference with-minus-without has a 95% CI excluding 0.\n")


def point_only(e) -> str:
    return num(e["value"], 3) if e and _ok(e.get("value")) else DASH


def precision_table(R: Results) -> str:
    # the two kinds of state of the Holm families only; ablation.json (code archive) has the rest
    rows = [r for r in (R.precision or {}).get("rows", [])
            if r["control"] == "precision" and r["arm"] in PRIMARY_MASKS]
    rows.sort(key=lambda r: PRIMARY_MASKS.index(r["arm"]))
    body = []
    for r in rows:
        eff = {"E1_contrast": "E1", "E2_field_contrast": "E2", "beta_z_noFE": "$\\beta_z$, no FE"}.get(
            r["effect"], tex_escape(r["effect"]))
        mask = MASK_NAME.get(r["arm"], tex_escape(r["arm"]))
        body.append(" & ".join([mask, eff, point_only(r["without"]), point_only(r["with"]),
                                est_ci(r["difference"], 3, sup("\\ddagger" if ci_excludes_zero(r["difference"]) else ""))]) + " \\\\\n")
    if not body:
        body = [" & ".join([DASH] * 5) + " \\\\\n"]
    head = ["Masks", "Effect", "fp16", "4-bit", "Difference"]
    return _table("llrrr", head, body, "results/t8/LladaBasePrecision/ablation.json")


# --------------------------------------------------------------------------- macros
class Macros:
    def __init__(self):
        self.lines: list[str] = []
        self.names: set[str] = set()

    def comment(self, text: str = "") -> None:
        self.lines.append(f"% {text}".rstrip())

    def add(self, name: str, body: str) -> None:
        if not (name.isascii() and name.isalpha()):
            raise ValueError(f"macro name {name!r} is not letters only")
        if name in self.names:
            raise ValueError(f"macro {name!r} defined twice")
        self.names.add(name)
        self.lines.append(f"\\newcommand{{\\{name}}}{{{body}}}")


def _yn(b) -> str:
    return "yes" if b else "no"


def _est_macros(m: Macros, name: str, e, nd: int = 3) -> None:
    """``name`` (value), ``name``Lo and ``name``Hi (the 95% CI) from ``{value, ci}``."""
    if not e or not _ok(e.get("value")):
        return
    ci = e.get("ci") or []
    if len(ci) == 2 and _ok(ci[0]) and _ok(ci[1]):
        nd = ci_decimals(e, nd)                 # value and interval keep one number of decimals
    m.add(name, f"{e['value']:.{nd}f}")
    if len(ci) == 2 and _ok(ci[0]) and _ok(ci[1]):
        m.add(name + "Lo", f"{ci[0]:.{nd}f}")
        m.add(name + "Hi", f"{ci[1]:.{nd}f}")


def sensitivity_macros(R: Results, m: Macros) -> None:
    """E2 under each sensitivity variant (the analysis writes E1 and the field(m) curve only), and
    the additive calibrator against the primary run, cell by cell."""
    p = "COne"
    m.comment("E2 contrast of the sensitivity runs (knots, clean, additive): "
              "COneFieldContrast<Label><Variant><Tag>[Lo|Hi], COneFieldDeclared...")
    cells = agree = 0
    runs = set()
    k_cells = k_agree = 0

    def same_as(fc, prim) -> bool:
        return (fc["value"] > 0) == (prim["value"] > 0) and \
            bool(fc.get("declared")) == bool(prim.get("declared"))

    for label in R.labels:
        for mask in PRIMARY_MASKS:
            tag = label + arm_tag(mask)
            prim = (R.kind(label, mask) or {}).get("field_contrast")
            knots = [(R.kind(label, mask, v) or {}).get("field_contrast") for v in ("knots5", "knots13")]
            if prim and _ok(prim.get("value")) and all(k and _ok(k.get("value")) for k in knots):
                k_cells += 1
                k_agree += all(same_as(k, prim) for k in knots)
            for v, word in VARIANTS.items():
                fc = (R.kind(label, mask, v) or {}).get("field_contrast")
                if not fc or not _ok(fc.get("value")):
                    continue
                vtag = f"{label}{word}{arm_tag(mask)}"
                _est_macros(m, f"{p}FieldContrast{vtag}", fc)
                if "declared" in fc:
                    m.add(f"{p}FieldDeclared{vtag}", _yn(fc["declared"]))
                if v != "additive":
                    continue
                runs.add(label)
                if not prim or not _ok(prim.get("value")):
                    continue
                same = same_as(fc, prim)
                cells += 1
                agree += same
                m.add(f"{p}FieldAdditiveShift{tag}", f"{fc['value'] - prim['value']:.3f}")
                m.add(f"{p}FieldAdditiveAgree{tag}", _yn(same))
    if k_cells:
        m.comment("5 and 13 knots vs the primary 9: cells with both runs, and the cells where E2 keeps "
                  "its sign and its declared flag at both")
        m.add(f"{p}KnotsCells", str(k_cells))
        m.add(f"{p}KnotsAgree", str(k_agree))
    if runs:
        m.comment("additive vs interacted calibrator: runs present, cells compared, and the cells where "
                  "E2 keeps its sign and its declared flag")
        m.add(f"{p}AdditiveRuns", str(len(runs)))
        m.add(f"{p}AdditiveCells", str(cells))
        m.add(f"{p}AdditiveAgree", str(agree))


def shared_error_macros(R: Results, m: Macros) -> None:
    """The third term of the gap split, E_m[pi(l,s) - a] (``decomposition[].residual``), and the
    within-state ICC of the residuals (``icc_residuals``): COne<Label>Residual<m><Tag>[Lo|Hi],
    COne<Label>ICC<Tag>[Lo|Hi]."""
    p = "COne"
    m.comment("residual selection E_m[pi(l,s) - a] (zero under prop:select) and the within-state ICC of "
              "residuals a - pi(l,s)")
    for label in R.labels:
        for mask in PRIMARY_MASKS:
            r = R.kind(label, mask)
            if r is None:
                continue
            tag = arm_tag(mask)
            for row in r.get("decomposition") or []:
                if row.get("m") not in _WORDS:
                    continue
                _est_macros(m, f"{p}{label}Residual{_WORDS[row['m']]}{tag}",
                            residual_at(r, row["m"]))
            icc = r.get("icc_residuals") or {}
            _est_macros(m, f"{p}{label}ICC{tag}", {"value": icc.get("icc"), "ci": icc.get("ci")})


def native_macros(R: Results, m: Macros) -> None:
    """The native gap c - a of the tokens the k = 4 decoder commits, per |M_t| group
    (``native.rows``; level = 2^floor(log2 |M_t|)): COne<Label>Native<level><Tag>[Lo|Hi] and
    COne<Label>NativeDocs<level><Tag>, for groups of at least NATIVE_MIN_DOCS documents."""
    p, mask = "COne", "decoder:topk_conf:k4"
    m.comment(f"native gap of committed tokens by |M_t| group (groups with >= {NATIVE_MIN_DOCS} documents)")
    for label in R.labels:
        r = R.kind(label, mask)
        for w in ((r or {}).get("native") or {}).get("rows") or []:
            level = w.get("level")
            if level not in _WORDS or _native_at(r, level) is None:
                continue
            name = f"{p}{label}Native{_WORDS[level]}{arm_tag(mask)}"
            _est_macros(m, name, {"value": w["delta"], "ci": [w.get("ci_low"), w.get("ci_high")]})
            m.add(f"{p}{label}NativeDocs{_WORDS[level]}{arm_tag(mask)}", str(int(w["n_docs"])))
    ratios = []
    for label in MAIN_ARMS:
        w = _native_at(R.kind(label, mask), 32)
        ece = ((R.kind(label, "uniform") or {}).get("ece") or {}).get("ece")
        if w and _ok(ece):
            ratios.append((w["delta"] / ece, w["ci_low"] > ece))
    if len(ratios) == len(MAIN_ARMS):           # a range over fewer arms would not say so
        m.comment("that gap at 32-63 masked over the arm's uniform-state ECE: range over the primary "
                  "arms, and the number of arms whose interval lies above the ECE")
        m.add(f"{p}NativeRatioMin", f"{min(r for r, _ in ratios):.1f}")
        m.add(f"{p}NativeRatioMax", f"{max(r for r, _ in ratios):.1f}")
        m.add(f"{p}NativeAboveECE", str(sum(above for _, above in ratios)))


INSTRUCT = tuple(l for l in MAIN_ARMS if "Instruct" in l)


def text_range_macros(R: Results, m: Macros) -> None:
    """The ranges and counts Sec. 4 and its appendix quote for E3, beta_z, the committed tokens and
    the controls.  Each is written only when every main arm has its numbers."""
    p, dec = "COne", PRIMARY_MASKS[1]
    up = lambda x, nd: f"{math.ceil(round(x * 10 ** nd, 6)) / 10 ** nd:.{nd}f}"  # noqa: E731  ("at most")
    groups = (("Base", [l for l in MAIN_ARMS if l not in INSTRUCT], 3), ("Instruct", list(INSTRUCT), 2))
    e3 = {}
    for l in MAIN_ARMS:
        comp = (R.e3.get(l) or {}).get("comparisons") or {}
        cs = [comp.get(f"decoder:topk_conf:k{k}_vs_matched") or {} for k in E3_KS]
        if all("type_effect" in c and "type_test" in c for c in cs):
            e3[l] = [(c["type_effect"], c["type_test"]["p"]) for c in cs]
    if len(e3) == len(MAIN_ARMS):
        m.comment("E3 against matched uniform states, k = 2, 4, 8: range of the type effect, largest sup-t p, "
                  "and cells whose interval lies above 0")
        for name, labels, nd in groups:
            v = [t["value"] for l in labels for t, _ in e3[l]]
            m.add(f"{p}EThree{name}Min", f"{min(v):.{nd}f}")
            m.add(f"{p}EThree{name}Max", f"{max(v):.{nd}f}")
        m.add(f"{p}EThreePMax", up(max(q for x in e3.values() for _, q in x), 3))
        m.add(f"{p}EThreeCells", str(sum(len(x) for x in e3.values())))
        m.add(f"{p}EThreeAbove", str(sum(t["ci"][0] > 0 for x in e3.values() for t, _ in x)))
    b = {(l, k): [beta(R.kind(l, k), eq)[0] for eq in ("eq2_nofe", "eq2_fe")]
         for l in MAIN_ARMS for k in PRIMARY_MASKS}
    if all(x and y for x, y in b.values()):
        m.comment("beta_z over the primary cells: excludes 0 without FE, is negative there, and of those the "
                  "interval with FE holds 0")
        out = [c for c, (x, _) in b.items() if ci_excludes_zero(x)]
        neg = [c for c in out if b[c][0]["value"] < 0]
        m.add(f"{p}BetaCells", str(len(b)))
        m.add(f"{p}BetaExcludes", str(len(out)))
        m.add(f"{p}BetaNegative", str(len(neg)))
        m.add(f"{p}BetaFieldPattern", str(sum(not ci_excludes_zero(b[c][1]) for c in neg)))
    nat = {l: w["delta"] for l in MAIN_ARMS if (w := _native_at(R.kind(l, dec), 32))}
    if len(nat) == len(MAIN_ARMS):
        m.comment("c - a of the tokens committed with 32-63 positions masked: range per group of arms")
        for name, labels, _ in groups:
            m.add(f"{p}Native{name}Min", f"{min(nat[l] for l in labels):.3f}")
            m.add(f"{p}Native{name}Max", f"{max(nat[l] for l in labels):.3f}")
    t8 = {(l, k, c): _t8_row(R.t8.get(l), k, e, c) for l in MAIN_ARMS for k in PRIMARY_MASKS for c, e, _ in T8_CONTROLS}
    if all(d for _, _, d in t8.values()):
        m.comment("largest change a control makes to E1: decoder states, all arms; uniform states, base and "
                  "110M; and decoder cells whose E1 keeps its sign with an interval off 0")
        m.add(f"{p}ControlDecMax", up(max(abs(d["value"]) for (_, k, _), (_, _, d) in t8.items() if k == dec), 3))
        m.add(f"{p}ControlUniBaseMax", up(max(abs(d["value"]) for (l, k, _), (_, _, d) in t8.items()
                                              if k != dec and l not in INSTRUCT), 3))
        kept = [ci_excludes_zero(w) and w["value"] * wo["value"] > 0 for (_, k, _), (wo, w, _) in t8.items() if k == dec]
        m.add(f"{p}ControlDecKept", str(sum(kept)))
        m.add(f"{p}ControlDecCells", str(len(kept)))


def own_share_macros(m: Macros, which: str, share: dict, curse: dict) -> None:
    """Own / E1 in k = 4 decoder states, percent, and the range of the curse there: per arm, over the
    instruct arms, and over the other three.  ``which`` is "" or "Tail" (the knots of deviation 24)."""
    p, tag = "COne", arm_tag(PRIMARY_MASKS[1])
    m.comment(f"{which or '9 knots'}: own miscalibration as a share of E1 in k = 4 decoder states, percent "
              "(over 100: the curse is negative)")
    for label, x in share.items():
        m.add(f"{p}OwnShare{which}{label}{tag}", f"{x:.0f}")
    base = [l for l in MAIN_ARMS if l not in INSTRUCT]
    for name, labels in (("Instruct", INSTRUCT), ("Base", base)):
        if all(l in share for l in labels):
            m.add(f"{p}OwnShare{which}{name}Min", f"{min(share[l] for l in labels):.0f}")
            m.add(f"{p}OwnShare{which}{name}Max", f"{max(share[l] for l in labels):.0f}")
        if all(curse.get(l) for l in labels):
            v = [curse[l]["value"] for l in labels]
            m.add(f"{p}Curse{which}{name}Min", f"{min(v):.3f}")
            m.add(f"{p}Curse{which}{name}Max", f"{max(v):.3f}")
            m.add(f"{p}Curse{which}{name}Above", str(sum(curse[l]["ci"][0] > 0 for l in labels)))


def split_range_macros(R: Results, m: Macros) -> None:
    """The ranges Sec. 4 quotes for the corrected split (deviation 20), over the primary cells.

    Needs every primary cell, the Holm summary and the two-stage contrasts of
    merge_c1_corrected.py; otherwise nothing is written, as a range over fewer cells would not
    say so.  Each set of cells is defined by a rule, never by name.
    """
    p = "COne"
    cells = {}
    for label in MAIN_ARMS:
        for mask in PRIMARY_MASKS:
            r = R.kind(label, mask) or {}
            third = (r.get("contrasts_two_stage") or {}).get("residual")
            holm = (R._holm.get((label, mask)) or {}).get("field_contrast")
            if not (third and holm and r.get("field_contrast") and r.get("icc_residuals")):
                return
            cells[label, mask] = {"e2": r["field_contrast"], "third": third, "claimed": claimed(holm),
                                  "icc": r["icc_residuals"]["icc"],
                                  "additive": (R.kind(label, mask, "additive") or {}).get("field_contrast")}
    m.comment("residual selection, contrast m = 32 minus 1, two-stage interval: COneThird<Label><Tag>[Lo|Hi]")
    for (label, mask), c in cells.items():
        _est_macros(m, f"{p}Third{label}{arm_tag(mask)}", c["third"])
    m.comment("the whole winner's curse, E2 + Third (deviation 23), where the rerun has it: COneCurse<Label><Tag>[Lo|Hi]")
    for (label, mask) in cells:
        curse = R.kind(label, mask)["contrasts_two_stage"].get("curse")
        if curse:
            _est_macros(m, f"{p}Curse{label}{arm_tag(mask)}", curse)
    dec = PRIMARY_MASKS[1]
    share, frozen = {}, {}
    for label in MAIN_ARMS:
        r = R.kind(label, dec)
        e1, own = r["contrast"]["value"], r["contrasts_two_stage"]["delta_own"]["value"]
        if e1 > 0:
            share[label] = 100 * own / e1
        old = {row["m"]: row["delta_own"] for row in r.get("decomposition_frozen") or []}
        if 1 in old and 32 in old:
            frozen[label] = e1 - (old[32] - old[1])
    own_share_macros(m, "", share, {l: R.kind(l, dec)["contrasts_two_stage"].get("curse") for l in MAIN_ARMS})
    tail = {l: R.tail[l, dec] for l in MAIN_ARMS if (l, dec) in R.tail}
    if len(tail) == len(MAIN_ARMS):
        for (label, mask), t in R.tail.items():
            _est_macros(m, f"{p}CurseTail{label}{arm_tag(mask)}", t["curse"])
        own_share_macros(m, "Tail", {l: 100 * t["delta_own"]["value"] / R.kind(l, dec)["contrast"]["value"]
                                     for l, t in tail.items()}, {l: t["curse"] for l, t in tail.items()})
    if all(l in frozen for l in INSTRUCT):
        now = {l: R.kind(l, dec)["contrast"]["value"] - R.kind(l, dec)["contrasts_two_stage"]["delta_own"]["value"]
               for l in INSTRUCT}
        m.comment("the curse of the pre-registered calibrators, instruct decoder cells: range, and cells above the corrected one")
        m.add(f"{p}CurseFrozenMin", f"{min(frozen[l] for l in INSTRUCT):.3f}")
        m.add(f"{p}CurseFrozenMax", f"{max(frozen[l] for l in INSTRUCT):.3f}")
        m.add(f"{p}CurseFrozenHigher", {4: "all"}.get(n := sum(frozen[l] > now[l] for l in INSTRUCT), str(n)))
    old = [R.kind(*c).get("field_contrast_frozen") for c in cells]
    if all(old):
        n = sum(bool(x["declared"]) for x in old)
        m.add(f"{p}ETwoFrozenDeclared", f"all {n}" if n == len(old) else str(n))
    inst = [c for (label, _), c in cells.items() if label in INSTRUCT]
    base = [c for (label, _), c in cells.items() if label not in INSTRUCT]
    f = lambda x: f"{x:.3f}"  # noqa: E731
    up = lambda x: f"{math.ceil(round(x * 1000, 6)) / 1000:.3f}"  # noqa: E731  (printed after "at most")
    m.comment("base = the two base models and the 110M model (6 cells), instruct = the other 8 cells")
    m.add(f"{p}ETwoBaseAbsMax", up(max(abs(c["e2"]["value"]) for c in base)))
    m.add(f"{p}ICCBaseMax", up(max(c["icc"] for c in base)))
    m.add(f"{p}ICCInstructMin", f(min(c["icc"] for c in inst)))
    m.add(f"{p}ICCInstructMax", f(max(c["icc"] for c in inst)))
    win = [c for c in inst if c["claimed"] and c["e2"]["value"] > 0]
    m.comment("instruct cells whose E2 is claimed and positive: count, range, range with the additive calibrator")
    m.add(f"{p}ETwoInstructClaimed", str(len(win)))
    if win:
        m.add(f"{p}ETwoInstructMin", f(min(c["e2"]["value"] for c in win)))
        m.add(f"{p}ETwoInstructMax", f(max(c["e2"]["value"] for c in win)))
        if all(c["additive"] for c in win):
            add = [c["additive"] for c in win]
            m.add(f"{p}ETwoInstructAdditiveMin", f(min(x["value"] for x in add)))
            m.add(f"{p}ETwoInstructAdditiveMax", f(max(x["value"] for x in add)))
            m.add(f"{p}ETwoInstructAdditiveAbove", str(sum(x["ci"][0] > 0 for x in add)))
    above = [c for c in inst if c["third"]["ci"][0] > 0]
    m.comment("instruct cells whose Third interval lies above 0: count, largest, and how many exceed |E2|")
    m.add(f"{p}ThirdInstructAbove", str(len(above)))
    if above:
        m.add(f"{p}ThirdInstructMax", f(max(c["third"]["value"] for c in above)))
        m.add(f"{p}ThirdOverETwo", str(sum(c["third"]["value"] > abs(c["e2"]["value"]) for c in above)))


INDEPENDENT = ROOT / "artifacts/c1/independent_estimator/summary_e2.csv"
INDEPENDENT_RUNS = {"c1-llada-base": "LladaBase", "c1-dream-base": "DreamBase"}


def independent_macros(R: Results, m: Macros, path: Path = INDEPENDENT) -> None:
    """E2 of the independent estimator in the four base cells, and its largest distance from ours."""
    if not path.exists():
        return
    got = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["m"] == "32" and row["dataset"] in INDEPENDENT_RUNS and row["kind"] in PRIMARY_MASKS:
                got[INDEPENDENT_RUNS[row["dataset"]], row["kind"]] = {
                    "value": float(row["field_contrast_est"]),
                    "ci": [float(row["field_contrast_lo"]), float(row["field_contrast_hi"])]}
    ours = {c: (R.kind(*c) or {}).get("field_contrast") for c in got}
    if len(got) != 4 or not all(ours.values()):
        return
    m.comment(f"independent estimator ({path.name}): its E2 in the four base cells, and max |its E2 - ours|")
    for (label, mask), e in got.items():
        _est_macros(m, f"COneIndependent{label}{arm_tag(mask)}", e)
    m.add("COneIndependentMaxDiff", f"{max(abs(e['value'] - ours[c]['value']) for c, e in got.items()):.4f}")
    R.sources["independent_estimator/summary_e2.csv"] = path


def holm_footnote_macros(R: Results, m: Macros) -> None:
    """The Holm family size and its missing members, for the footnote of the starred tables."""
    p = "COne"
    summ = R.summary or {}
    sizes = [(row.get(k) or {}).get("holm_m") for row in summ.get("rows", [])
             for k in ("contrast", "field_contrast")]
    sizes = [int(x) for x in sizes if _ok(x)]
    size = max(sizes) if sizes else (len(summ["holm_members"]) if summ.get("holm_members") else None)
    missing = summ.get("holm_missing")
    m.comment("footnote of the starred tables: family size per contrast (holm_m) and the family members "
              "without results, counted as p = 1 (holm_missing)")
    if size:
        m.add(f"{p}HolmM", str(size))
    if missing is not None:
        names = []
        for entry in missing:
            lab, _, arm = str(entry).partition(":")
            names.append(f"{display(lab)} ({MASK_NAME.get(arm, tex_escape(arm))})")
        m.add(f"{p}HolmMissingCount", str(len(names)))
        m.add(f"{p}HolmMissing", ", ".join(names) if names else "none")
    text = ("$^{*}$ Claimed: declared (interval excludes 0 and effect above twice the floor) and rejected "
            "by Holm" + (f" at $\\alpha={summ['alpha']:g}$" if _ok(summ.get("alpha")) else "")
            + " within its family"
            + (f" of ${size}$ cells per contrast" if size else "")
            + "; a cell without results counts as $p=1$"
            + (f". Missing: {', '.join(names) if names else 'none'}" if missing is not None else "") + ".")
    m.add(f"{p}HolmFootnote", text)


def gamma_macros(R: Results, m: Macros) -> None:
    """gamma_2..gamma_4 of Eq. 3 (with FE) of the primary rows, their Holm p within the row, and the
    count of rejections."""
    p = "COne"
    m.comment("gamma_2..4 of Eq. 3 with state FE; Holm within each row (three tests): "
              "COne<Label>Gamma<k><Tag>[Lo|Hi], COneHolmPGamma<k>.., COneHolmDecisionGamma<k>..")
    family = reject = rows_rej = 0
    for (label, arm), row in sorted(R._holm.items()):
        if (row.get("contrast") or {}).get("holm_family") not in ("E1", "E2"):
            continue                                  # exploratory arms are not in the count
        if not (label + arm_tag(arm)).isalpha():
            continue
        tag = arm_tag(arm)
        any_rej = False
        for key, word in GAMMAS.items():
            g = (row.get("gamma") or {}).get(key)
            if not g or not _ok(g.get("value")):
                continue
            if label in R.labels:                 # values only for arms whose own results are here
                _est_macros(m, f"{p}{label}Gamma{word}{tag}", g)
            if _ok(g.get("p_holm")):
                m.add(f"{p}HolmPGamma{word}{label}{tag}", f"{g['p_holm']:.4f}")
                m.add(f"{p}HolmDecisionGamma{word}{label}{tag}", _yn(g.get("holm_reject")))
                family += 1
                reject += bool(g.get("holm_reject"))
                any_rej = any_rej or bool(g.get("holm_reject"))
        rows_rej += any_rej
    if family:                                # no gamma results yet: leave the counts undefined (bold ?)
        m.add(f"{p}HolmGammaFamily", str(family))
        m.add(f"{p}HolmGammaReject", str(reject))
        m.add(f"{p}HolmGammaRows", str(rows_rej))


def summary_macros(R: Results, m: Macros) -> None:
    """The headline numbers the per-arm macros.tex files lack."""
    p = "COne"
    # E2 contrast and the declared flags: per (label, primary mask arm).
    m.comment("E2 contrast and declared flags (the per-arm macros.tex have field(m) but not these)")
    for label in R.labels:
        for mask in PRIMARY_MASKS:
            r = R.kind(label, mask)
            if r is None:
                continue
            tag = label + arm_tag(mask)
            fc = r.get("field_contrast") or {}
            if _ok(fc.get("value")):
                _est_macros(m, f"{p}FieldContrast{tag}", fc)
                m.add(f"{p}FieldDeclared{tag}", _yn(fc.get("declared")))
            if "declared" in (r.get("contrast") or {}):
                m.add(f"{p}ContrastDeclared{tag}", _yn(r["contrast"]["declared"]))
    sensitivity_macros(R, m)
    shared_error_macros(R, m)
    native_macros(R, m)
    split_range_macros(R, m)
    text_range_macros(R, m)
    independent_macros(R, m)
    if not R.summary:
        m.comment("no results/c1/summary/c1_summary.json yet: no Holm macros")
        return
    m.comment("Holm decisions from results/c1/summary (scripts/summarize_c1.py), per family")
    fams = {"contrast": "EOne", "field_contrast": "ETwo"}
    count = {k: {"family": 0, "reject": 0, "declared": 0, "both": 0} for k in fams}
    for (label, arm), row in sorted(R._holm.items()):
        tag = label + arm_tag(arm)
        for key, fam in fams.items():
            c = row.get(key) or {}
            if c.get("holm_family") not in ("E1", "E2"):
                continue
            n = count[key]
            n["family"] += 1
            n["reject"] += bool(c.get("holm_reject"))
            n["declared"] += bool(c.get("declared"))
            n["both"] += claimed(c)
            if _ok(c.get("p_holm")):
                m.add(f"{p}HolmP{fam}{tag}", f"{c['p_holm']:.4f}")
            m.add(f"{p}HolmDecision{fam}{tag}", _yn(c.get("holm_reject")))
            m.add(f"{p}Claimed{fam}{tag}", _yn(claimed(c)))
    m.comment("counts over the family members; 'Confirmed' = claimed = Holm-rejected and declared "
              "(CI excludes 0, effect > 2 x floor)")
    for key, fam in fams.items():
        n = count[key]
        m.add(f"{p}Holm{fam}Family", str(n["family"]))
        m.add(f"{p}Holm{fam}Reject", str(n["reject"]))
        m.add(f"{p}Declared{fam}", str(n["declared"]))
        m.add(f"{p}Confirmed{fam}", str(n["both"]))
    if _ok(R.summary.get("alpha")):
        m.add(f"{p}HolmAlpha", f"{R.summary['alpha']:g}")
    m.add(f"{p}ArmsPresent", str(sum(l in MAIN_ARMS for l in R.labels)))
    m.add(f"{p}ArmsExpected", str(len(MAIN_ARMS)))
    m.add(f"{p}TimeSplitPresent", str(sum(l in TIMESPLIT_ARMS for l in R.labels)))
    holm_footnote_macros(R, m)
    gamma_macros(R, m)


def macro_inputs(R: Results, out_tables: Path, tex_root: Path) -> list[tuple[str, str]]:
    """Copy each per-arm macros.tex next to the paper's tables; returns (what, \\input path)."""
    dest = out_tables / "macros"
    items = []
    todo = []
    for label in R.labels:
        todo.append((f"c1-{label}", R.root / "c1" / label / "macros.tex"))
        for v in VARIANTS:
            todo.append((f"c1-{label}-{v}", R.root / "c1" / f"{label}_{v}" / "macros.tex"))
    todo += [(f"e3-{l}", R.root / "e3" / l / "macros.tex") for l in R.e3_labels]
    todo += [(f"t8-{l}", R.root / "t8" / l / "macros.tex") for l in R.t8_labels]
    if R.precision:
        todo.append(("t8-LladaBasePrecision", R.root / "t8" / "LladaBasePrecision" / "macros.tex"))
    for name, src in todo:
        if not src.exists():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        dst = dest / f"{name}.tex"
        shutil.copyfile(src, dst)
        R.sources[f"macros/{name}"] = src
        items.append((name, Path(os.path.relpath(dst, tex_root)).with_suffix("").as_posix()))
    return items


def write_macros(R: Results, out_tables: Path, tex_root: Path) -> list[str]:
    items = macro_inputs(R, out_tables, tex_root)
    m = Macros()
    m.comment("Generated by scripts/c1_paper_outputs.py -- do not edit by hand.")
    m.comment("Prefix COne.  \\input this once; the per-arm files are copies of the analysis' own")
    m.comment("macros.tex (results/c1/<Label>/, e3/, t8/), written with --macro-prefix COne<Label>,")
    m.comment("EThree<Label>, TEight<Label>.  Paths are relative to the paper's directory.")
    missing = [l for l in MAIN_ARMS if l not in R.labels]
    m.comment("arms without results: " + (", ".join(missing) if missing else "none"))
    head = list(m.lines)
    inputs = [f"\\input{{{path}}}" for _, path in items]
    m.lines = []
    summary_macros(R, m)
    text = "\n".join(head + inputs + [""] + m.lines) + "\n"
    (out_tables / "macros_c1.tex").write_text(text, encoding="utf-8")
    return [name for name, _ in items]


# --------------------------------------------------------------------------- figures
def _levels(r, key="delta", x="level", y="delta", lo="ci_low", hi="ci_high"):
    rows = (r or {}).get(key) or []
    rows = [w for w in rows if _ok(w.get(y))]
    return ([w[x] for w in rows], [w[y] for w in rows],
            [w[lo] if _ok(w.get(lo)) else w[y] for w in rows],
            [w[hi] if _ok(w.get(hi)) else w[y] for w in rows])


def _field(r):
    rows = [w for w in (r or {}).get("decomposition") or [] if _ok(w.get("field"))]
    return ([w["m"] for w in rows], [w["field"] for w in rows],
            [w["field_ci"][0] for w in rows], [w["field_ci"][1] for w in rows])


def _curve(ax, xs, ys, lo, hi, color, marker, ls="-", label=None, band=True):
    if not xs:
        return
    if band:
        ax.fill_between(xs, lo, hi, color=color, alpha=0.18, linewidth=0, zorder=1)
    ax.plot(xs, ys, color=color, linewidth=1.2, linestyle=ls, marker=marker, markersize=3.0,
            markeredgecolor="white", markeredgewidth=0.4, zorder=3, label=label)


def _mask_style(F):
    return {"uniform": (F.COLOR["A"], "o", "uniform"),
            "decoder:topk_conf:k4": (F.COLOR["B"], "s", "decoder $k{=}4$")}


def _m_axis(ax, ms):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms, [str(int(v)) for v in ms])
    ax.minorticks_off()
    ax.axhline(0, color="#c3c2b7", linewidth=0.6, zorder=0)


def figure_by_arm(R: Results, F, plt, out: Path, stem: str, which: str) -> list[Path]:
    """Delta(m) or field(m) against m, one panel per arm present; uniform vs decoder k = 4."""
    labels = [l for l in R.labels if any(R.kind(l, k) for k in PRIMARY_MASKS)]
    if not labels:
        return []
    style = _mask_style(F)
    n = len(labels)
    cols = min(FIG_ARMS_PER_ROW, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6.9, 1.55 * rows + 0.45), squeeze=False,
                             sharex=True, layout="constrained")
    ms = [1, 2, 4, 8, 16, 32]
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.set_visible(False)
            continue
        F._style(ax)
        label = labels[i]
        for mask, (color, marker, name) in style.items():
            r = R.kind(label, mask)
            xs, ys, lo, hi = _levels(r) if which == "delta" else _field(r)
            _curve(ax, xs, ys, lo, hi, color, marker, label=name)
            ms = xs or ms
        _m_axis(ax, ms)
        ax.set_title(display(label), fontsize=7)
        if i % cols == 0:
            ax.set_ylabel("confidence $-$ accuracy" if which == "delta"
                          else "field term", fontsize=7)
        if i // cols == rows - 1 or i + cols >= n:
            ax.set_xlabel("field size $m$", fontsize=7)
    h, l = axes.flat[0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="outside upper center", ncol=2, frameon=False, handlelength=2.0)
    paths = F._save(fig, out, stem, f"C1 {'Delta(m)' if which == 'delta' else 'field(m)'} by arm")
    plt.close(fig)
    return paths


SHORT = {"LladaBase": "LLaDA-B", "DreamBase": "Dream-B", "LladaInstructGsm": "LLaDA-I GSM8K",
         "LladaInstructMbpp": "LLaDA-I MBPP", "DreamInstructGsm": "Dream-I GSM8K",
         "DreamInstructMbpp": "Dream-I MBPP", "Mdlm": "MDLM-110M"}
NATIVE_LEVELS = (32, 128)               # |M_t| groups of the native panel (32-63 and 128-255 masked)
NATIVE_MIN_DOCS = 10                    # a native group with fewer documents is left out


def _native_at(r, level):
    for w in ((r or {}).get("native") or {}).get("rows") or []:
        if w.get("level") == level and _ok(w.get("delta")) and (w.get("n_docs") or 0) >= NATIVE_MIN_DOCS:
            return w
    return None


def figure_overview(R: Results, F, plt, out: Path) -> list[Path]:
    """Fig. 1: Delta(m) per primary arm (uniform vs decoder k = 4, 95% bands) with the arm's ECE
    over uniform states as a dotted reference, and an eighth panel setting that ECE beside the
    native gap of the tokens the k = 4 decoder commits (descriptive)."""
    labels = [l for l in MAIN_ARMS if l in R.labels and any(R.kind(l, k) for k in PRIMARY_MASKS)]
    if not labels:
        return []
    style = _mask_style(F)
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 3.4), squeeze=False, layout="constrained")
    ms = [1, 2, 4, 8, 16, 32]
    for i, ax in enumerate(axes.flat[:7]):
        if i >= len(labels):
            ax.set_visible(False)
            continue
        F._style(ax)
        label = labels[i]
        for mask, (color, marker, name) in style.items():
            xs, ys, lo, hi = _levels(R.kind(label, mask))
            _curve(ax, xs, ys, lo, hi, color, marker, label=name)
            ms = xs or ms
        ece = ((R.kind(label, "uniform") or {}).get("ece") or {}).get("ece")
        if _ok(ece):
            ax.axhline(ece, color=F.MUTED, linewidth=0.9, linestyle=(0, (1, 1.5)), zorder=2,
                       label="ECE (unsigned), uniform states")
        _m_axis(ax, ms)
        ax.set_title(display(label), fontsize=7)
        if i % 4 == 0:
            ax.set_ylabel("confidence $-$ accuracy", fontsize=7)
        ax.set_xlabel("field size $m$", fontsize=7)
    ax = axes.flat[7]
    F._style(ax, grid_y=False)
    ys = list(range(len(labels)))[::-1]
    shapes = {32: ("s", "committed, $|M_t|$ 32$-$63", F.COLOR["B"], (0, ())),
              128: ("^", "committed, $|M_t|$ 128$-$255", "white", (0, (2, 1.2)))}
    for y, label in zip(ys, labels):
        ece = ((R.kind(label, "uniform") or {}).get("ece") or {}).get("ece")
        if _ok(ece):
            ax.plot([ece], [y], linestyle="none", marker="o", markersize=4, markerfacecolor="white",
                    markeredgecolor=F.MUTED, markeredgewidth=0.9, zorder=3)
        for level in NATIVE_LEVELS:
            w = _native_at(R.kind(label, "decoder:topk_conf:k4"), level)
            if w is None:
                continue
            lo, hi = w.get("ci_low"), w.get("ci_high")
            marker, _, face, dash = shapes[level]
            if _ok(lo) and _ok(hi):
                ax.plot([lo, hi], [y, y], color=F.COLOR["B"], linewidth=0.8, linestyle=dash, zorder=2)
            ax.plot([w["delta"]], [y], linestyle="none", marker=marker, markersize=4.4,
                    markerfacecolor=face, markeredgecolor=F.COLOR["B"], markeredgewidth=0.8, zorder=3)
    ax.set_yticks(ys, [SHORT.get(l, l) for l in labels], fontsize=6)
    ax.axvline(0, color="#c3c2b7", linewidth=0.6, zorder=0)
    ax.set_xlabel("$c-a$ (ECE: unsigned)", fontsize=7)
    ax.set_title("ECE vs committed tokens", fontsize=7)
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    h, l = axes.flat[0].get_legend_handles_labels()
    if "ECE (unsigned), uniform states" in l:
        i = l.index("ECE (unsigned), uniform states")
        h[i] = (h[i], Line2D([], [], linestyle="none", marker="o", markerfacecolor="white",
                             markeredgecolor=F.MUTED, markersize=4))
    for level in NATIVE_LEVELS:
        marker, _, face, dash = shapes[level]
        h.append(Line2D([], [], color=F.COLOR["B"], marker=marker, markersize=4.4, linewidth=0.8,
                        linestyle=dash, markerfacecolor=face, markeredgecolor=F.COLOR["B"]))
        l.append(shapes[level][1])
    fig.legend(h, l, loc="outside upper center", ncol=5, frameon=False, handlelength=2.0,
               columnspacing=1.0,
               fontsize=6.5, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)})
    paths = F._save(fig, out, "c1_overview", "C1 overview: Delta(m) per arm, ECE, native gap")
    plt.close(fig)
    return paths


COMPONENTS = (("delta_own", "own miscalibration", "#6250d6", "o"),
              ("field", "field term", "#1baf7a", "s"),
              ("residual", "residual selection", "#eda100", "^"))


def _contrast(r, key, m_hi=32, m_lo=1):
    rows = {w["m"]: w for w in (r or {}).get("decomposition") or []}
    a, b = rows.get(m_hi), rows.get(m_lo)
    if not a or not b or not (_ok(a.get(key)) and _ok(b.get(key))):
        return None
    return a[key] - b[key]


def figure_mechanisms(R: Results, F, plt, out: Path) -> list[Path]:
    """E1 = Delta(32) - Delta(1) split into own, field and shared-error contrasts (point values;
    the three sum to E1), per primary arm and kind of state; the field contrast under the
    additive calibrator (a sensitivity run) as an open square."""
    groups = (("Base and 110M models", ["LladaBase", "DreamBase", "Mdlm"]),
              ("Instruct models", ["LladaInstructGsm", "DreamInstructGsm",
                                   "LladaInstructMbpp", "DreamInstructMbpp"]))
    groups = [(t, [l for l in ls if l in R.labels]) for t, ls in groups]
    groups = [(t, ls) for t, ls in groups if ls]
    if not groups:
        return []
    fig, axes = plt.subplots(1, len(groups), figsize=(6.9, 2.35), squeeze=False,
                             layout="constrained",
                             gridspec_kw={"width_ratios": [len(ls) for _, ls in groups]})
    from matplotlib.lines import Line2D
    for ax, (title, labels) in zip(axes.flat, groups):
        F._style(ax, grid_y=False)
        rows = [(l, mk) for l in labels for mk in PRIMARY_MASKS]
        ys = list(range(len(rows)))[::-1]
        for y, (label, mask) in zip(ys, rows):
            r = R.kind(label, mask)
            e1 = ((r or {}).get("contrast") or {}).get("value")
            if _ok(e1):
                ax.barh(y, e1, height=0.62, color="#e4e3dd", edgecolor="none", zorder=1)
            for key, _, color, marker in COMPONENTS:
                v = _contrast(r, key)
                if v is not None:
                    ax.plot([v], [y], linestyle="none", marker=marker, markersize=4.2, color=color,
                            markeredgecolor="white", markeredgewidth=0.4, zorder=3)
            fa = (R.kind(label, mask, "additive") or {}).get("field_contrast") or {}
            if _ok(fa.get("value")):
                ax.plot([fa["value"]], [y], linestyle="none", marker="s", markersize=6.0,
                        markerfacecolor="none", markeredgecolor=COMPONENTS[1][2],
                        markeredgewidth=0.9, zorder=4)
        ax.set_yticks(ys, [f"{SHORT.get(l, l)}, {'uniform' if mk == 'uniform' else 'decoder'}"
                           for l, mk in rows], fontsize=6)
        ax.axvline(0, color="#c3c2b7", linewidth=0.6, zorder=0)
        ax.set_xlabel("contribution to E1 $=\\Delta(32)-\\Delta(1)$ (point estimates)", fontsize=7)
        ax.set_title(title, fontsize=7)
    h = [Line2D([], [], color="#e4e3dd", linewidth=5)]
    l = ["E1 (bar)"]
    for _, name, color, marker in COMPONENTS:
        h.append(Line2D([], [], linestyle="none", marker=marker, color=color, markersize=4.2))
        l.append(name)
    h.append(Line2D([], [], linestyle="none", marker="s", markerfacecolor="none",
                    markeredgecolor=COMPONENTS[1][2], markersize=6.0))
    l.append("field term, additive calibrator (sensitivity)")
    fig.legend(h, l, loc="outside upper center", ncol=5, frameon=False, fontsize=6.5,
               columnspacing=1.2)
    paths = F._save(fig, out, "c1_mechanisms", "C1 E1 split into own, field and residual selection")
    plt.close(fig)
    return paths


CURSE = "#d9562b"


def figure_split(R: Results, F, plt, out: Path) -> list[Path]:
    """Column width, the main-body figure: E1 in k = 4 decoder states as a bar, and its two parts, own
    miscalibration and the whole winner's curse (E2 + Third), with their two-stage 95% intervals; the
    parts with tail knots (deviation 24) as open markers, when --tail gives them."""
    mask = PRIMARY_MASKS[1]
    groups = [("Base and 110M", ["LladaBase", "DreamBase", "Mdlm"]),
              ("Instruct", ["LladaInstructGsm", "DreamInstructGsm", "LladaInstructMbpp", "DreamInstructMbpp"])]
    parts = {l: (R.kind(l, mask) or {}).get("contrasts_two_stage") or {} for l in MAIN_ARMS}
    if not all("curse" in p for p in parts.values()):
        return []                                    # the whole-curse rerun is not in this root
    from matplotlib.lines import Line2D
    own_c = COMPONENTS[0][2]
    style = (("delta_own", own_c, "o", 0.17), ("curse", CURSE, "s", -0.17))
    fig, axes = plt.subplots(1, 2, figsize=(F.COLUMN_IN, 1.62), layout="constrained")
    for ax, (title, labels) in zip(axes.flat, groups):
        F._style(ax, grid_y=False)
        ys = list(range(len(labels)))[::-1]
        for y, label in zip(ys, labels):
            ax.barh(y, R.kind(label, mask)["contrast"]["value"], height=0.78, color="#e4e3dd",
                    edgecolor="none", zorder=1)
            for key, color, marker, dy in style:
                e = parts[label][key]
                ax.plot(e["ci"], [y + dy] * 2, color=color, linewidth=1.0, zorder=2)
                ax.plot([e["value"]], [y + dy], linestyle="none", marker=marker, markersize=4.0, color=color,
                        markeredgecolor="white", markeredgewidth=0.4, zorder=4)
                t = R.tail.get((label, mask))
                if t:
                    ax.plot([t[key]["value"]], [y + dy], linestyle="none", marker=marker, markersize=5.6,
                            markerfacecolor="none", markeredgecolor=color, markeredgewidth=0.7, zorder=3)
        ax.set_yticks(ys, [SHORT.get(l, l) for l in labels], fontsize=6)
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.axvline(0, color="#8f8e86", linewidth=0.6, zorder=1.5)
        ax.locator_params(axis="x", nbins=4)
        ax.set_title(title, fontsize=7)
    fig.supxlabel("part of E1 $=\\Delta(32)-\\Delta(1)$", fontsize=7)
    h = [Line2D([], [], color="#e4e3dd", linewidth=5)] + [
        Line2D([], [], marker=marker, color=color, markersize=4.0, linewidth=1.0) for _, color, marker, _ in style]
    names = ["E1", "own miscalibration", "winner's curse"]
    if R.tail:
        h.append(Line2D([], [], linestyle="none", marker="s", markerfacecolor="none", markeredgecolor="#6b6a64",
                        markersize=5.0))
        names.append("tail knots")
    fig.legend(h, names, loc="outside upper center", ncol=len(h), frameon=False, fontsize=6, columnspacing=0.9,
               handlelength=1.4, handletextpad=0.4)
    paths = F._save(fig, out, "c1_split", "C1 E1 in decoder states: own miscalibration and winner's curse")
    plt.close(fig)
    return paths


def figure_main_arm(R: Results, F, plt, out: Path, label: str) -> list[Path]:
    """Column width: Delta(m) (solid, with 95% CI) and the field term of Prop. 2 (dashed)."""
    if not any(R.kind(label, k) for k in PRIMARY_MASKS):
        return []
    fig, ax = plt.subplots(figsize=(F.COLUMN_IN, 2.15), layout="constrained")
    F._style(ax)
    ms = [1, 2, 4, 8, 16, 32]
    for mask, (color, marker, name) in _mask_style(F).items():
        r = R.kind(label, mask)
        xs, ys, lo, hi = _levels(r)
        _curve(ax, xs, ys, lo, hi, color, marker, label=f"{name}, $\\Delta(m)$")
        fx, fy, *_ = _field(r)
        _curve(ax, fx, fy, None, None, color, None, ls=(0, (3, 1.5)), band=False,
               label=f"{name}, field term")
        ms = xs or ms
    _m_axis(ax, ms)
    ax.set_xlabel("field size $m$")
    ax.set_ylabel("confidence $-$ accuracy")
    ax.set_title(display(label))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2,
               frameon=False, handlelength=2.2, columnspacing=1.0, fontsize=6)
    ax.set_title("")
    paths = F._save(fig, out, f"c1_delta_m_{label}", f"C1 Delta(m), {label}")
    plt.close(fig)
    return paths


def figure_reliability(R: Results, F, plt, out: Path, label: str) -> list[Path]:
    """Equal-mass reliability bins over all masked positions (``ece.bins``): point values only."""
    have = {k: R.kind(label, k) for k in PRIMARY_MASKS if (R.kind(label, k) or {}).get("ece")}
    if not have:
        return []
    fig, ax = plt.subplots(figsize=(F.COLUMN_IN, 2.35), layout="constrained")
    F._style(ax, grid_y=False)
    ax.plot([0, 1], [0, 1], color=F.MUTED, linewidth=0.8, linestyle="--", zorder=0)
    for mask, r in have.items():
        color, marker, name = _mask_style(F)[mask]
        e = r["ece"]
        bins = [b for b in e.get("bins", []) if _ok(b.get("conf")) and _ok(b.get("acc"))]
        ci = "" if not (_ok(e.get("ci_low")) and _ok(e.get("ci_high"))) else \
            f" [{e['ci_low']:.3f}, {e['ci_high']:.3f}]"
        ax.plot([b["conf"] for b in bins], [b["acc"] for b in bins], color=color, marker=marker,
                markersize=3.0, markeredgecolor="white", markeredgewidth=0.4, linewidth=1.0,
                label=f"{name}: ECE {e['ece']:.3f}{ci}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("mean confidence in bin")
    ax.set_ylabel("accuracy in bin")
    ax.legend(frameon=False, loc="upper left", fontsize=6, handlelength=1.8)
    paths = F._save(fig, out, f"c1_reliability_{label}", f"C1 reliability, {label}")
    plt.close(fig)
    return paths


def figure_e3(R: Results, F, plt, out: Path, label: str, key="decoder:topk_conf:k4_vs_matched"):
    """E3: reliability of decoder vs matched-uniform states (with bin intervals) and the
    difference curve (pointwise and simultaneous bands)."""
    c = ((R.e3.get(label) or {}).get("comparisons") or {}).get(key)
    if not c or "error" in c or "reliability" not in c or "difference_curve" not in c:
        return []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 2.3), layout="constrained")
    for ax in (a1, a2):
        F._style(ax, grid_y=False)
    a1.plot([0, 1], [0, 1], color=F.MUTED, linewidth=0.8, linestyle="--", zorder=0)
    for name, color, marker, lab in (("reference", F.COLOR["A"], "o", "matched uniform"),
                                     ("decoder", F.COLOR["B"], "s", "decoder")):
        rel = c["reliability"].get(name) or {}
        bins = [b for b in rel.get("bins", []) if _ok(b.get("conf")) and _ok(b.get("acc"))]
        if not bins:
            continue
        err = [[b["acc"] - b["acc_ci"][0] for b in bins], [b["acc_ci"][1] - b["acc"] for b in bins]]
        wece = rel.get("weighted_ece")
        a1.errorbar([b["conf"] for b in bins], [b["acc"] for b in bins], yerr=err, color=color,
                    marker=marker, markersize=3.0, linewidth=0.9, elinewidth=0.6, capsize=1.2,
                    label=lab + (f" (wECE {wece:.3f})" if _ok(wece) else ""))
    a1.set_xlim(0, 1)
    a1.set_ylim(0, 1)
    a1.set_xlabel("confidence")
    a1.set_ylabel("accuracy")
    a1.legend(frameon=False, loc="upper left", fontsize=6)
    dc = c["difference_curve"]
    x, v = dc["conf"], dc["value"]
    ci = dc["ci"]
    a2.fill_between(x, [w[0] for w in ci], [w[1] for w in ci], color=F.COLOR["A"], alpha=0.2,
                    linewidth=0, label="pointwise 95%")
    band = (dc.get("simultaneous") or {}).get("band")
    if band:
        a2.plot(x, [w[0] for w in band], color=F.COLOR["A"], linewidth=0.7, linestyle=":",
                label="simultaneous 95%")
        a2.plot(x, [w[1] for w in band], color=F.COLOR["A"], linewidth=0.7, linestyle=":")
    a2.plot(x, v, color=F.COLOR["A"], linewidth=1.2)
    a2.axhline(0, color="#c3c2b7", linewidth=0.6)
    a2.set_xlabel("confidence")
    a2.set_ylabel("accuracy: matched $-$ decoder")
    te = c["type_effect"]
    a2.set_title(f"type effect {te['value']:+.3f} [{te['ci'][0]:+.3f}, {te['ci'][1]:+.3f}]",
                 fontsize=6.5)
    a2.legend(frameon=False, loc="best", fontsize=6)
    paths = F._save(fig, out, f"c1_e3_{label}", f"C1 E3, {label}")
    plt.close(fig)
    return paths


def make_figures(R: Results, out: Path, main_arm: str) -> list[Path]:
    try:
        import figures_t9 as F          # style of the T9 figures: palette, ACL width, _style, _save
        plt = F._plt()
    except ImportError as exc:
        print(f"[c1-paper] figures skipped: {exc}", file=sys.stderr)
        return []
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    paths += figure_overview(R, F, plt, out)
    paths += figure_mechanisms(R, F, plt, out)
    paths += figure_split(R, F, plt, out)
    paths += figure_by_arm(R, F, plt, out, "c1_delta_m_all", "delta")
    paths += figure_by_arm(R, F, plt, out, "c1_field_m_all", "field")
    for fn in (figure_main_arm, figure_reliability, figure_e3):
        paths += fn(R, F, plt, out, main_arm)
    return paths


# --------------------------------------------------------------------------- driver
def pick_main(R: Results, wanted: str | None) -> str:
    if wanted:
        return wanted
    return "LladaBase" if "LladaBase" in R.labels else (R.labels[0] if R.labels else "LladaBase")


def repo_path(p: Path) -> str:
    """Relative to the repository where possible: the manifest is committed."""
    p = Path(p)
    return p.relative_to(ROOT).as_posix() if p.is_absolute() and p.is_relative_to(ROOT) else p.as_posix()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="results root (c1/, e3/, t8/ below it)")
    ap.add_argument("--out-tables", default="paper/tables/c1")
    ap.add_argument("--out-figures", default="paper/figures/c1")
    ap.add_argument("--tex-root", default=None,
                    help="directory the paper's \\input paths are relative to "
                         "(default: two levels above --out-tables, i.e. paper/)")
    ap.add_argument("--main-arm", default=None,
                    help="label of the arm for the single-arm figures (default LladaBase)")
    ap.add_argument("--tail", help="directory of the tail-knot runs, <Label>_tail/results.json (deviation 24)")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)

    root = Path(a.results)
    if not root.is_dir():
        raise SystemExit(f"{root}: no such results directory")
    R = Results(root)
    if a.tail:
        R.load_tail(a.tail)
    tables = Path(a.out_tables)
    tables.mkdir(parents=True, exist_ok=True)
    tex_root = Path(a.tex_root) if a.tex_root else tables.parent.parent
    main_arm = pick_main(R, a.main_arm)

    written = []
    for name, fn in (("c1_main", main_table), ("c1_timesplit", lambda R: main_table(R, time_split=True)),
                     ("c1_e2_frozen", frozen_table), ("c1_main_col", main_col_table), ("c1_beta", beta_table),
                     ("c1_gamma", gamma_table), ("c1_shared", shared_table),
                     ("c1_sensitivity", sensitivity_table), ("c1_curse", curse_table), ("c1_e3", e3_table),
                     ("c1_t8", t8_table), ("c1_t8_precision", precision_table)):
        p = tables / f"{name}.tex"
        p.write_text(fn(R), encoding="utf-8")
        written.append(p)
    macro_files = write_macros(R, tables, tex_root)
    written.append(tables / "macros_c1.tex")
    if not a.no_figures:
        written += make_figures(R, Path(a.out_figures), main_arm)

    manifest = {"results_root": str(root), "main_arm": main_arm, "arms_present": R.labels,
                "arms_missing": [l for l in MAIN_ARMS if l not in R.labels],
                "summary_present": R.summary is not None, "macro_files": macro_files,
                "sources": {k: {"path": repo_path(p), "sha256": sha256_file(p)}
                            for k, p in sorted(R.sources.items())},
                "outputs": sorted(p.name for p in written),
                "provenance": provenance()}
    (tables / "c1_sources.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(f"[c1-paper] {len(R.labels)} arms ({', '.join(R.labels) or 'none'}); "
          f"{len(written)} files -> {tables}"
          + ("" if a.no_figures else f", {a.out_figures}"))
    miss = manifest["arms_missing"]
    if miss:
        print(f"[c1-paper] no results for: {', '.join(miss)} (their rows are {DASH})")
    no_add = [l for l in R.labels if l in MAIN_ARMS and R.variant.get((l, "additive")) is None]
    if no_add:
        print(f"[c1-paper] no additive-calibrator run (c1/<Label>_additive) for: {', '.join(no_add)} "
              f"(their E2 add. cells are {DASH})", file=sys.stderr)
    if R.summary is None:
        print(f"[c1-paper] no c1/summary/c1_summary.json: no Holm decisions, claimed stars, "
              f"gamma rows or footnote ({DASH})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
