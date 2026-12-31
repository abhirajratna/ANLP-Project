#!/usr/bin/env python3
"""G1: the fit-half benchmark, assembled from the frozen C3b calibrator fits.

    python scripts/c3_g1_benchmark.py \\
        --fit artifacts/c3/llada-8b-instruct_fp16_c3b-gsm8k.json \\
        --fit artifacts/c3/llada-8b-instruct_fp16_c3b-mbpp.json \\
        --audit artifacts/c3/g1_active_block_gsm8k.json \\
        --audit artifacts/c3/g1_active_block_mbpp.json \\
        --out artifacts/c3/g1_fithalf_benchmark_v2.json

``--audit`` takes the output of ``scripts/c3b_active_block_audit.py``.  The frozen budgets
hold their alpha on the rows they were calibrated on and not on the active block, the only
rows a block decoder ranks, so no budget here may be used for decoding (deviation 30).
g1_fithalf_benchmark.json, without the audit, called them usable; it is superseded.

Every number here comes from a ``--fit`` artifact's own ``dev_check``, which is computed
on the fit half alone (``split == 0``), re-split by ``hash_halves(., 1)`` into dev-fit
and dev-eval.  Nothing in this file has seen the report half, and nothing is typed in by
hand: the script reads the artifacts, records their sha256, and arranges what it finds.

Three rankers are compared on every task, on the same dev-eval rows:

    ell    the model's own confidence order, which is also C3a's: C3a takes the count
           from its calibrator and the order from ell, because a per-state calibrator
           gives every position of a step the same field features and so cannot reorder
           within one.
    c3a    ContextLogistic, per-state features.
    c3b    PositionLogistic, per-position features as well.

The headline is ``commit_acc.top1`` and not the AUC.  A within-state AUC averages over
every (agree, disagree) pair of a state; at the budgets these policies run, a step
commits between about 1.8 and 5.4 positions, so almost none of those pairs is a
comparison the decoder makes.  On MBPP the same change is 0.0022 of AUC and 3.54 points
of top-1.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from c3.provenance import collect as provenance, sha256_file

RANKERS = ("ell", "c3a", "c3b")


def task_of(rec: dict) -> str:
    return str(rec.get("traces", {}).get("dataset") or Path(rec["traces"]["path"]).stem)


def summarise(rec: dict) -> dict:
    chk = rec["dev_check"]
    acc, auc = chk["commit_accuracy"], chk["within_state_auc"]
    frozen = [{**c, "beta_hat": c.get("lambda")} for c in rec.get("crc", {}).get("levels", [])]
    out = {
        "n_fit_docs": rec["n_fit_docs"], "n_fit_positions": rec["n_fit_positions"],
        "n_fit_states": rec["n_fit_states"],
        "n_dev_eval_docs": chk["n_dev_eval_docs"],
        "features": {"position": rec["position_features"],
                     "structural": rec.get("structural_features", []),
                     "field": rec["field_features"], "used": rec["calibrator"]["features"]},
        "converged": chk["converged"], "constant_features": chk.get("constant_features", []),
        "rankers": {},
        "budget_realisation": chk["budget_realisation"],
        # A level holds on the trace rows when some grid budget cleared the bound, or --
        # for the floor fallback -- when every document clears alpha there, which is the
        # theorem's own side condition and is not implied by "achieved".  The others are
        # kept, separated, so the reason survives rather than the row quietly vanishing.
        # Neither kind is a decode-time budget: see `decode_budget`.
        # Two different conformal calibrations live in the artifact and they do not agree:
        # dev_check.crc is the inner development one (the fit half re-split again, so a
        # few dozen documents), while crc.levels is the frozen split-conformal budget the
        # decoder would actually use (the whole calibration half).  Reporting only the
        # first would quote a beta_hat nothing ships.  Both are kept, and `crc` is the
        # frozen one.
        "crc": {"holds_on_trace_rows": [c for c in frozen if c.get("usable")],
                "no_guarantee": [c for c in frozen if not c.get("usable")],
                "source": "crc.levels -- the frozen split-conformal budget",
                "n_calibration_docs": (frozen[0].get("n_units") if frozen else None)},
        "crc_dev": {"holds_on_trace_rows": [c for c in chk["crc"] if c.get("usable")],
                    "no_guarantee": [c for c in chk["crc"] if not c.get("usable")],
                    "source": "dev_check.crc -- development only, a smaller inner split"},
    }
    for r in RANKERS:
        if r not in acc:
            continue
        out["rankers"][r] = {
            "top1_commit_acc": acc[r]["top1"], "top2_commit_acc": acc[r]["top2"],
            "top4_commit_acc": acc[r]["top4"], "top8_commit_acc": acc[r]["top8"],
            "within_state_auc": auc[r]["macro"], "n_states": acc[r]["n_states"],
        }
        if r in chk["log_loss"]:
            out["rankers"][r]["log_loss"] = chk["log_loss"][r]
            out["rankers"][r]["ece"] = chk["ece"][r]["value"]
    # raw == ell as a probability, and its ranking is ell's; keep the loss under 'ell'.
    if "raw" in chk["log_loss"]:
        out["rankers"].setdefault("ell", {})["log_loss"] = chk["log_loss"]["raw"]
        out["rankers"]["ell"]["ece"] = chk["ece"]["raw"]["value"]
    return out


def deltas(task: dict) -> dict:
    """c3b against ell, which is what adopting C3b would actually change."""
    r = task["rankers"]
    if "c3b" not in r or "ell" not in r:
        return {}
    d = {k: r["c3b"][k] - r["ell"][k]
         for k in ("top1_commit_acc", "top4_commit_acc", "within_state_auc")
         if k in r["c3b"] and k in r["ell"]}
    err = 1.0 - r["ell"]["top1_commit_acc"]
    d["top1_commit_error_reduction"] = (
        (r["c3b"]["top1_commit_acc"] - r["ell"]["top1_commit_acc"]) / err if err > 0 else None)
    d["c3a_order_equals_ell"] = bool(
        abs(r.get("c3a", {}).get("top1_commit_acc", float("nan"))
            - r["ell"]["top1_commit_acc"]) < 1e-12) if "c3a" in r else None
    return d


def pp(x) -> str:
    """A top-1 delta as points, for a sentence."""
    return f"{100.0 * float(x):+.2f}"


def pp_ci(g: dict) -> str:
    """A top-1 gain with its 95% document-bootstrap interval, in points."""
    return f"{pp(g['value'])} [{pp(g['ci'][0])}, {pp(g['ci'][1])}]"


def add_audit(task: dict, audit: dict) -> None:
    """Attach the active-block audit of a task's own frozen budgets."""
    frozen = {c["alpha"]: c["beta_hat"]
              for c in task["crc"]["holds_on_trace_rows"] + task["crc"]["no_guarantee"]}
    got = {b["alpha"]: b["beta_hat"] for b in audit["budget"]}
    if frozen != got:
        raise SystemExit(f"the audit is of other budgets: {got}, this fit has {frozen}")
    task["decode_budget"] = {
        "usable": [], "why": "calibrated on rows a block decoder does not rank; the traces "
        "are not block-decoded, so the active-block refit is a diagnostic as well",
        "levels": audit["budget"]}
    task["top1_gain_over_ell"] = {k: v["top1_gain_over_ell"] for k, v in audit["dev"].items()}
    task["log_loss_gain_over_c3a"] = {k: v["log_loss_gain_over_c3a"]
                                      for k, v in audit["dev"].items()}
    task["budget_realisation_audit"] = {k: v["budget_realisation"]
                                        for k, v in audit["dev"].items()}
    task["first_step"] = audit["first_step"]


def findings(tasks: dict, no_struct: dict, active: dict) -> list:
    """Every statement built from the loaded artifacts.

    These used to be hand-typed strings, and one of them went stale the moment split
    conformal changed which alpha levels carry a guarantee: it still read that GSM8K
    reaches alpha = 0.01 while the record beside it marked that level NOT USABLE.
    CLAUDE.md asks for zero hand-typed numbers for exactly this reason, so the findings
    are now derived or they are not made.
    """
    out = []
    order = sorted(tasks)
    same = [t for t in order if tasks[t]["delta_vs_ell"].get("c3a_order_equals_ell")]
    if same:
        out.append(
            "C3a's ranking equals the model's own order exactly on "
            + ", ".join(f"{t} ({tasks[t]['rankers']['ell']['top1_commit_acc']:.4f})"
                        for t in same)
            + " -- identical top-1 commit accuracy, which is what C3b exists to change: a "
              "per-state calibrator gives every position of a step the same features and "
              "so cannot reorder within one.")
    if no_struct:
        got = [(t, no_struct[t]["delta_vs_ell"]["top1_commit_acc"]) for t in order
               if t in no_struct]
        out.append(
            "margin and entropy alone are worth "
            + ", ".join(f"{pp(d)} points of top-1 on {t}" for t, d in got)
            + ". Both are read off the same marginal as ell, and ell is exactly "
              "logit(p_top1), so they add little the order did not already have.")
        both = [(t, tasks[t]["delta_vs_ell"]["top1_commit_acc"]
                 - no_struct[t]["delta_vs_ell"]["top1_commit_acc"]) for t, _ in got]
        out.append(
            "The structural features (log_dist_unmasked, block_rel_pos) add "
            + ", ".join(f"{pp(d)} on {t}" for t, d in both)
            + " on top of that. The gap between the tasks is large; the larger figure is "
              "a code-task effect and must not be quoted as C3b's.")
    if active:
        out.append(
            "Restricted to the rows a sequential block decoder would actually score -- "
            "each state's lowest masked block, about 28% of trace rows -- the same fit "
            "gives "
            + ", ".join(f"{pp(active[t]['delta_vs_ell']['top1_commit_acc'])} on {t}"
                        for t in order if t in active)
            + ", against "
            + ", ".join(f"{pp(tasks[t]['delta_vs_ell']['top1_commit_acc'])} on {t}"
                        for t in order if t in active)
            + " over all rows. The headline gain is therefore substantially carried by "
              "rows no decoder ranks; see decode_consistency.")
        out.append(
            "The budget overshoot is itself largely an artefact of the same mismatch. At "
            "beta = 0.05 the realised/predicted ratio goes "
            + ", ".join(
                f"{tasks[t]['budget_realisation'][0]['ratio']:.2f} -> "
                f"{active[t]['budget_realisation'][0]['ratio']:.2f} on {t}"
                for t in order if t in active and tasks[t].get("budget_realisation")
                and active[t].get("budget_realisation"))
            + " when the fit is restricted, so the population, not the calibrator, is "
              "what the budget was missing. Gemini Carbon reports that adding spline "
              "tail knots at p98/p99/p998 does not move GSM8K's ratio; that check was "
              "run on another machine and is not reproduced by this artifact.")
    for t in order:
        g = tasks[t]["top1_gain_over_ell"]
        lo = g["active_block"]["ci"][0]
        out.append(
            f"Top-1 gain of C3b over ell on {t}, points with 95% intervals over documents: "
            f"{pp_ci(g['all_rows'])} on all rows, {pp_ci(g['active_block'])} on the active "
            f"block" + ("." if lo > 0 else ", where the interval includes 0: no gain is "
                        "established on the rows a decoder ranks."))
        broke = [b for b in tasks[t]["decode_budget"]["levels"]
                 if b["usable_as_calibrated"] and b["alpha_exceeded_on_active_block"]]
        if broke:
            out.append(
                f"On {t} the frozen budgets do not hold on the active block: "
                + ", ".join(f"alpha={b['alpha']:g} (beta_hat={b['beta_hat']:.4f}) has risk "
                            f"{b['risk_active_block']:.3f}" for b in broke)
                + ". None of them may be used for decoding.")
        f = tasks[t]["budget_realisation_audit"]["active_block"][0]
        out.append(
            f"On {t}, {f['forced_share']:.0%} of active-block steps at beta = {f['beta']:g} "
            f"are forced commits whose one position already costs more than beta, so beta "
            f"times steps does not bound the expected wrong commits.")
        bad = tasks[t]["crc"]["no_guarantee"]
        good = tasks[t]["crc"]["holds_on_trace_rows"]
        if bad:
            out.append(
                f"On {t}, conformal risk control carries no guarantee at alpha in "
                + ", ".join(f"{c['alpha']:g}" for c in bad)
                + " (at the floor budget, "
                + ", ".join(f"{c['floor_frac_above_alpha']:.0%}" for c in bad)
                + (" of documents respectively exceed alpha" if len(bad) > 1 else
                   " of documents exceed alpha")
                + ", so the theorem's pointwise side condition fails and 'achieved' "
                  "would have hidden it). Levels that hold on the trace rows, not for "
                  "decoding: "
                + (", ".join(f"alpha={c['alpha']:g} -> beta_hat={c['beta_hat']:.4f}"
                             for c in good) if good else "none."))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", action="append", required=True,
                    help="a frozen C3b calibrator artifact; repeat per task")
    ap.add_argument("--fit-no-structural", action="append", default=[],
                    help="the same fit with --structural-features empty, so the "
                         "structural contribution is derived rather than asserted")
    ap.add_argument("--fit-active-block", action="append", default=[],
                    help="the same fit with --active-block-only, which keeps only the "
                         "rows a sequential block decoder would score")
    ap.add_argument("--audit", action="append", required=True,
                    help="output of c3b_active_block_audit.py, one per --fit")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tasks, inputs = {}, []

    def load(path, want_active=None, want_struct=None):
        rec = json.loads(Path(path).read_text())
        if "dev_check" not in rec or "commit_accuracy" not in rec["dev_check"]:
            raise SystemExit(f"{path}: no dev_check.commit_accuracy; refit with the current "
                             f"scripts/fit_c3b_calibrator.py")
        if want_active is not None and bool(rec.get("active_block_only")) != want_active:
            raise SystemExit(f"{path}: active_block_only is "
                             f"{bool(rec.get('active_block_only'))}, expected {want_active}")
        if want_struct is False and rec.get("structural_features"):
            raise SystemExit(f"{path}: has structural features {rec['structural_features']}; "
                             f"--fit-no-structural wants the fit without them")
        if want_struct is True and not rec.get("structural_features"):
            raise SystemExit(f"{path}: has no structural features")
        name = task_of(rec)
        s = summarise(rec)
        s["delta_vs_ell"] = deltas(s)
        inputs.append({"path": path, "sha256": sha256_file(path), "task": name,
                       "active_block_only": bool(rec.get("active_block_only")),
                       "structural_features": rec.get("structural_features", []),
                       "traces": rec["traces"].get("path"),
                       "traces_sha256": rec["traces"].get("sha256"),
                       "split": rec["split"]["path"]})
        return name, s

    for path in a.fit:
        name, s = load(path, want_active=False, want_struct=True)
        if name in tasks:
            raise SystemExit(f"two fits for task {name!r}")
        tasks[name] = s
    no_struct, active = {}, {}
    for path in a.fit_no_structural:
        name, s = load(path, want_active=False, want_struct=False)
        no_struct[name] = s
    for path in a.fit_active_block:
        name, s = load(path, want_active=True)
        active[name] = s

    audits = {}
    for path in a.audit:
        aud = json.loads(Path(path).read_text())
        audits[aud["task"]] = aud
        inputs.append({"path": path, "sha256": sha256_file(path), "task": aud["task"],
                       "audit_of": aud["inputs"]["fit"]["sha256"]})
    if set(audits) != set(tasks):
        raise SystemExit(f"--audit covers {sorted(audits)}, --fit {sorted(tasks)}")
    for name in tasks:
        add_audit(tasks[name], audits[name])

    rec = {
        "what": "G1 fit-half benchmark: C3b (per-position ranker + step-risk budget + "
                "conformal calibration) against C3a and against the model's own order, "
                "on split == 0 only",
        "holdout": "fit half only (split == 0), re-split by hash_halves(., 1) into "
                   "dev-fit and dev-eval; the report half is untouched",
        "headline_metric": "top1_commit_acc -- the share of first-committed positions "
                           "that agree. The within-state AUC is reported too, and is the "
                           "wrong headline: it averages over every (agree, disagree) pair "
                           "of a state and a step commits ~2-5 positions.",
        "tasks": tasks,
        "ablations": {"no_structural": no_struct, "active_block_only": active},
        "decode_consistency": {
            "what": "c3.decode.loop.decode takes b = the first block with any masked "
                    "position, scores ONLY that block's masked positions, and drains it "
                    "before b+1 begins. The C1 traces were collected without blocks: a "
                    "state's rows are every masked position of the span and commits land "
                    "anywhere in it. So the rows the calibrator is fitted on are not the "
                    "rows it will be asked to rank.",
            "measured_by": "scripts/c3_decode_shift.py",
            "range_check": "log_n_masked at the first step of a 256-slot decode against "
                    "the fitted feature_ranges is in each task's first_step. A range "
                    "check does not see the shift in how the distances are distributed.",
            "remedy_here": "--active-block-only keeps each state's lowest masked block. "
                    "It does not reproduce block decoding -- earlier blocks are not "
                    "fully committed in a trace -- so it bounds the effect rather than "
                    "removing it. Block-decoded traces are the real fix and are G3 work.",
            "read_the_deltas_not_the_levels": "Absolute accuracy is NOT comparable "
                    "between the two fits and a drop is not a regression. Top-1 commit "
                    "accuracy is the accuracy of the single best-ranked position of a "
                    "state; restricting to one block shrinks the candidate pool from the "
                    "whole span to at most block_length positions, so the maximum is "
                    "taken over fewer candidates and falls for every ranker alike -- ell "
                    "included. Only c3b minus ell, measured within one fit, compares.",
        },
        "findings": findings(tasks, no_struct, active),
        "caveats": [
            "Every number is replayed on the teacher-forced states of the C1 traces, whose "
            "masks are scattered. A free-running decoder visits blockwise states it chooses "
            "itself, so these are fit-half development numbers, not decode results; the G3 "
            "sweep is what measures decoding.",
            "The conformal budget is a split-conformal construction: the frozen "
            "calibrator is fitted on the model half of the fit half and beta is "
            "calibrated on the disjoint calibration half, so a calibration document is "
            "scored by a calibrator that never saw it. What that does NOT cover is "
            "written down in c3/crc.py: the loss is replayed on teacher-forced states, "
            "and a free-running decoder picks its own trajectory.",
        ],
        "inputs": inputs,
        "provenance": provenance(),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, default=float), newline="")
    for name, t in tasks.items():
        d = t["delta_vs_ell"]
        print(f"[g1] {name}: top-1 commit {t['rankers']['ell']['top1_commit_acc']:.4f} -> "
              f"{t['rankers']['c3b']['top1_commit_acc']:.4f} "
              f"({d['top1_commit_acc']:+.4f}), AUC {d['within_state_auc']:+.4f}")
        for c in t["crc"]["no_guarantee"]:
            print(f"[g1] {name}: alpha={c['alpha']:g} carries NO guarantee "
                  f"({c['floor_frac_above_alpha']:.0%} of documents exceed alpha at the "
                  f"floor budget)")
    print(f"[g1] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
