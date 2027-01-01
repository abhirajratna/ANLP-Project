#!/usr/bin/env python3
"""Automated Gatekeeper & Holdout Integrity Verifier for the C3 Publishable-Paper Loop.

Used by all 4 Claude Code agents (via subagents / slash commands) AND by Antigravity
at every milestone checkpoint (G0 -> G5) before advancing phases or touching report-half data.

Stdlib only, so it runs in any clone before or after venv activation.

Commands:
    python3 tools/gate_check.py status
    python3 tools/gate_check.py check G0
    python3 tools/gate_check.py check G1 --run-pytest
    python3 tools/gate_check.py packet G1 --member parth
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GATES = ("G0", "G1", "G2", "G3", "G4", "G5")

GATE_TITLES = {
    "G0": "Repo Sync, Bus Reset, KLASS Bugfix & OSDT Baseline",
    "G1": "C3++ (Block-Aware C3b + Step-Risk Budget + CRC) Fit-Half Breakthrough",
    "G2": "C1 2x2 Confound-Breaker + 2-Stage Bootstrap + C2 Full-KL Proxy",
    "G3": "Frozen Full-Test Multi-Model Sweep (LLaDA-I & Dream-I; GSM8K 1319, MBPP 500, HumanEval 164)",
    "G4": "A* Venue Manuscript Rewrite, Teaser Figure & Self-Contained Appendix",
    "G5": "3x Gemini Pro + 4x Claude Adversarial Mock Reviews & Submission Freeze",
}


def _run(cmd: list[str], cwd: Path = ROOT, timeout: int = 180) -> tuple[int, str, str]:
    try:
        p = subprocess.run(
            cmd, cwd=cwd, capture_output=True, timeout=timeout,
            text=True, encoding="utf-8", errors="replace"
        )
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except FileNotFoundError:
        return 127, "", f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"timed out after {timeout}s: {' '.join(cmd)}"


def _python_for_pytest() -> str:
    candidates = [
        ROOT / ".venv" / "bin" / "python",
        Path(shutil.which("pytest") or "").parent / "python" if shutil.which("pytest") else None,
        Path(sys.executable),
    ]
    for c in candidates:
        if c and c.exists():
            rc, _, _ = _run([str(c), "-c", "import pytest"], timeout=10)
            if rc == 0:
                return str(c)
    return sys.executable


def _sha256_lf(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def check_git_branch() -> dict:
    rc, branch, err = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    if rc != 0:
        return {"ok": False, "name": "git_branch", "detail": err}
    protected = branch in ("main", "master")
    _, dirty, _ = _run(["git", "status", "--porcelain"])
    return {
        "ok": not protected,
        "name": "git_branch",
        "branch": branch,
        "dirty_files": len(dirty.splitlines()) if dirty else 0,
        "detail": (
            f"on feature branch '{branch}'"
            if not protected
            else f"VIOLATION: working directly on protected branch '{branch}'"
        ),
    }


def check_split_manifests() -> dict:
    """Ensure split manifests match prereg-v1 tag (if tag exists) so report half cannot leak."""
    manifests = [
        "artifacts/split_manifest.json",
        "artifacts/split_manifest_gsm8k.json",
        "artifacts/split_manifest_mbpp.json",
        "artifacts/split_manifest_timesplit.json",
    ]
    rc_tag, tag_out, _ = _run(["git", "tag", "-l", "prereg-v1"])
    has_tag = rc_tag == 0 and "prereg-v1" in tag_out.splitlines()
    checked = []
    mismatches = []
    for rel in manifests:
        p = ROOT / rel
        if not p.exists():
            mismatches.append(f"missing {rel}")
            continue
        cur = _sha256_lf(p)
        if has_tag:
            rc, out_bytes_hex, _ = _run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import hashlib, subprocess; "
                        f"b = subprocess.check_output(['git', 'show', 'prereg-v1:{rel}']); "
                        "print(hashlib.sha256(b.replace(b'\\r\\n', b'\\n')).hexdigest())"
                    ),
                ]
            )
            if rc == 0 and out_bytes_hex != cur:
                mismatches.append(f"{rel} differs from prereg-v1 ({cur[:10]} != {out_bytes_hex[:10]})")
        checked.append(rel)
    return {
        "ok": len(mismatches) == 0,
        "name": "holdout_split_integrity",
        "checked": len(checked),
        "prereg_tag_verified": has_tag,
        "detail": "all split manifests intact" if not mismatches else "; ".join(mismatches),
    }


SUITE_TIMEOUT = 1800


def check_pytest(run_tests: bool = False) -> dict:
    if not run_tests:
        return {
            "ok": True,
            "name": "pytest_suite",
            "skipped": True,
            "detail": "pass --run-pytest to execute full test suite",
        }
    py = _python_for_pytest()
    # Serially the suite takes more than 5 minutes; pytest-xdist, where installed, shares it out.
    rc, _, _ = _run([py, "-c", "import xdist"], timeout=30)
    parallel = ["-n", "auto"] if rc == 0 else []
    rc, out, err = _run([py, "-m", "pytest", "tests/", "-q", *parallel], timeout=SUITE_TIMEOUT)
    tail = "\n".join((out or err).splitlines()[-5:])
    return {
        "ok": rc == 0,
        "name": "pytest_suite",
        "python": py,
        "detail": tail or f"exit code {rc}",
    }


def registered_policies() -> set[str]:
    """The names in ``c3.decode.policies.POLICIES``, read without importing (stdlib only)."""
    tree = ast.parse((ROOT / "c3" / "decode" / "policies.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
                and any(getattr(t, "id", None) == "POLICIES" for t in node.targets)):
            return {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
    return set()


def check_test_file(name: str, rel: str, requires: str) -> dict:
    """A gate item that is done when a named test file exists and passes."""
    if not (ROOT / rel).exists():
        return {"ok": False, "name": name, "detail": f"missing {rel}: {requires}"}
    rc, out, err = _run([_python_for_pytest(), "-m", "pytest", rel, "-q"], timeout=120)
    tail = ((out or err).splitlines() or [f"exit code {rc}"])[-1]
    ok = rc == 0 and " passed" in tail and "skipped" not in tail
    return {"ok": ok, "name": name, "detail": f"{rel}: {tail}"}


def audit_paper_hygiene() -> dict:
    sec_dir = ROOT / "paper" / "sections"
    tex_files = sorted(sec_dir.glob("*.tex")) + [ROOT / "paper" / "main.tex"]
    code_archive_refs = []
    todo_markers = []
    c1_figures = 0
    unresolved_q = []

    for p in tex_files:
        if not p.exists():
            continue
        lines = p.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines, 1):
            stripped = line.lstrip()
            if stripped.startswith("%"):
                if "TODO(" in stripped:
                    todo_markers.append(f"{p.name}:{idx}")
                continue
            code_part = line.split("%")[0]
            if "code archive" in code_part.lower():
                code_archive_refs.append(f"{p.name}:{idx}")
            if r"\textbf{?}" in code_part and r"\providecommand" not in code_part:
                unresolved_q.append(f"{p.name}:{idx}")
            if p.name in ("01_intro.tex", "04_c1.tex") and r"\includegraphics" in code_part:
                c1_figures += 1

    return {
        "name": "paper_hygiene",
        "code_archive_punts": len(code_archive_refs),
        "code_archive_locations": code_archive_refs,
        "c1_main_figures": c1_figures,
        "open_todo_comments": len(todo_markers),
        "hardcoded_question_marks": unresolved_q,
    }


def audit_c3_code_state() -> dict:
    loop_py = (ROOT / "c3" / "decode" / "loop.py").read_text(encoding="utf-8")

    policies = registered_policies()
    # Check whether loop.py passes block-level features alongside region features
    has_block_state = "block_mask_rate" in loop_py or "eligible_ell" in loop_py or "block_state" in loop_py

    return {
        "has_c3b_policy": "c3b" in policies,
        "has_dynamic_threshold_baseline": "osdt" in policies,
        "has_block_local_state_features": has_block_state,
    }


def evaluate_gate(gate: str, run_tests: bool = False) -> dict:
    branch_chk = check_git_branch()
    split_chk = check_split_manifests()
    pytest_chk = check_pytest(run_tests=run_tests)
    paper = audit_paper_hygiene()
    c3_state = audit_c3_code_state()

    checks = [branch_chk, split_chk, pytest_chk]

    if gate == "G0":
        checks.append(check_test_file(
            "klass_baseline_fixed", "tests/test_klass_reference.py",
            "tests of KLASS against the official Eq. 6 (KL direction, history across blocks)"))
        osdt = check_test_file("dynamic_threshold_baseline", "tests/test_osdt_policy.py",
                               "tests of the OSDT dynamic-threshold policy")
        if not c3_state["has_dynamic_threshold_baseline"]:
            osdt.update(ok=False, detail="'osdt' is not registered in c3.decode.policies.POLICIES")
        checks.append(osdt)

    elif gate == "G1":
        checks.append({
            "ok": c3_state["has_c3b_policy"] and c3_state["has_block_local_state_features"],
            "name": "c3_plus_plus_implemented",
            "detail": (
                f"C3b={c3_state['has_c3b_policy']}, block_features={c3_state['has_block_local_state_features']}"
            ),
        })
        g1_art = ROOT / "artifacts" / "c3" / "g1_fithalf_benchmark.json"
        checks.append({
            "ok": g1_art.exists(),
            "name": "g1_fithalf_benchmark_artifact",
            "detail": (
                f"found {g1_art.relative_to(ROOT)}"
                if g1_art.exists()
                else "missing artifacts/c3/g1_fithalf_benchmark.json (fit-half dev benchmark required before report half)"
            ),
        })

    elif gate == "G2":
        confound_art = list((ROOT / "artifacts" / "c1").glob("*factorial*")) + list(
            (ROOT / "artifacts" / "c1").glob("*confound*")
        )
        kl_proxy_art = list((ROOT / "artifacts" / "c2").glob("*kl*"))
        checks.append({
            "ok": len(confound_art) > 0,
            "name": "c1_2x2_confound_breaker",
            "detail": (
                f"found {len(confound_art)} factorial artifact(s)"
                if confound_art
                else "missing 2x2 Base/Instruct x FineWeb/GSM8K confound-breaker artifact in artifacts/c1/"
            ),
        })
        checks.append({
            "ok": len(kl_proxy_art) > 0,
            "name": "c2_sequential_parallel_kl_proxy",
            "detail": (
                f"found {len(kl_proxy_art)} KL-proxy artifact(s)"
                if kl_proxy_art
                else "missing sequential-vs-parallel full-KL proxy artifact in artifacts/c2/"
            ),
        })

    elif gate == "G3":
        dream_t12 = list((ROOT / "artifacts" / "t12").glob("*dream*"))
        humaneval_t12 = list((ROOT / "artifacts" / "t12").glob("*humaneval*"))
        t12_tex = ROOT / "artifacts" / "t12" / "t12_matched_speed.tex"
        unmatched_dashes = 0
        if t12_tex.exists():
            for ln in t12_tex.read_text(encoding="utf-8").splitlines():
                if not ln.lstrip().startswith("%") and "---" in ln:
                    unmatched_dashes += 1
        checks.append({
            "ok": len(dream_t12) > 0 and len(humaneval_t12) > 0 and unmatched_dashes == 0,
            "name": "multi_model_full_t12_sweep",
            "detail": (
                f"dream_artifacts={len(dream_t12)}, humaneval_artifacts={len(humaneval_t12)}, "
                f"table_unmatched_rows={unmatched_dashes}"
            ),
        })

    elif gate in ("G4", "G5"):
        checks.append({
            "ok": paper["c1_main_figures"] >= 1,
            "name": "c1_teaser_or_main_figure",
            "detail": f"C1/Intro main-body figures count = {paper['c1_main_figures']} (need >= 1)",
        })
        checks.append({
            "ok": paper["code_archive_punts"] == 0,
            "name": "self_contained_appendix",
            "detail": (
                "0 'code archive' table punts in paper text"
                if paper["code_archive_punts"] == 0
                else f"{paper['code_archive_punts']} 'code archive' deferral(s): {', '.join(paper['code_archive_locations'])}"
            ),
        })
        if gate == "G5":
            reviews = []
            for rdir in (ROOT / "runs" / "reviews", ROOT / "artifacts" / "reviews"):
                if rdir.exists():
                    reviews.extend(rdir.glob("*.md"))
            checks.append({
                "ok": len(reviews) >= 3,
                "name": "adversarial_mock_reviews",
                "detail": f"found {len(reviews)} review file(s) in runs/reviews/ or artifacts/reviews/ (need >= 3 Gemini/Claude reviews)",
            })

    # A skipped test suite is not a pass: a gate needs --run-pytest to go green.
    overall = all(c["ok"] and not c.get("skipped") for c in checks)
    return {
        "gate": gate,
        "title": GATE_TITLES[gate],
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed": overall,
        "checks": checks,
        "paper_hygiene": paper,
        "c3_code_state": c3_state,
    }


def _badge(c: dict) -> str:
    return "SKIP" if c.get("skipped") else ("PASS" if c["ok"] else "FAIL")


def render_packet(report: dict, member: str) -> str:
    status = "READY FOR ANTIGRAVITY SIGN-OFF" if report["passed"] else "BLOCKED / IN PROGRESS"
    lines = [
        f"# Gate {report['gate']} Checkpoint Packet — {report['title']}",
        "",
        f"- **Prepared by:** `{member}`",
        f"- **Timestamp (UTC):** `{report['timestamp']}`",
        f"- **Automated Gate Verdict:** **{status}**",
        "",
        "## 1. Automated Verification Checks",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for c in report["checks"]:
        badge = _badge(c)
        detail = str(c.get("detail", "")).replace("\n", " ").replace("|", "\\|")
        lines.append(f"| `{c['name']}` | **{badge}** | {detail} |")

    ph = report["paper_hygiene"]
    cs = report["c3_code_state"]
    lines += [
        "",
        "## 2. Live Paper & C3 Code Audit Snapshot",
        "",
        f"- **C3b per-position policy present:** `{cs['has_c3b_policy']}`",
        f"- **Block-local state features present:** `{cs['has_block_local_state_features']}`",
        f"- **Dynamic threshold (OSDT) baseline present:** `{cs['has_dynamic_threshold_baseline']}`",
        f"- **C1/Intro main-body figures:** `{ph['c1_main_figures']}`",
        f"- **Remaining `'code archive'` table punts:** `{ph['code_archive_punts']}`",
        "",
        "## 3. Antigravity Review Prompt (Paste to Antigravity)",
        "",
        "```text",
        f"Antigravity: Gate {report['gate']} ({report['title']}) packet is ready from {member}.",
        f"Please run `python3 tools/gate_check.py check {report['gate']} --run-pytest`, inspect our branch diff and artifacts,",
        "verify holdout integrity and statistical validity, and either APPROVE advancing to the next gate or list exact fixes.",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    s_st = sub.add_parser("status", help="show scorecard across all gates G0..G5")
    s_st.add_argument("--json", action="store_true")

    s_ck = sub.add_parser("check", help="check a specific gate")
    s_ck.add_argument("gate", choices=GATES)
    s_ck.add_argument("--run-pytest", action="store_true")
    s_ck.add_argument("--json", action="store_true")

    s_pk = sub.add_parser("packet", help="write an Antigravity review packet markdown file")
    s_pk.add_argument("gate", choices=GATES)
    s_pk.add_argument("--member", default=os.environ.get("C3_MEMBER", "team"))
    s_pk.add_argument("--run-pytest", action="store_true")
    s_pk.add_argument("--out", type=Path)

    args = ap.parse_args()

    if args.cmd == "status":
        reports = [evaluate_gate(g, run_tests=False) for g in GATES]
        if args.json:
            print(json.dumps(reports, indent=2))
            return 0
        print("=== C3 Publishable-Paper v2 Gate Scorecard ===")
        for r in reports:
            failed = [c["name"] for c in r["checks"] if not c["ok"]]
            mark = "[OPEN]" if failed else "[PASS]" if r["passed"] else "[TESTS NOT RUN]"
            extra = f" (needs: {', '.join(failed)})" if failed else ""
            print(f"  {r['gate']} {mark} {r['title']}{extra}")
        ph = reports[0]["paper_hygiene"]
        print(
            f"\nPaper snapshot: C1 main figures={ph['c1_main_figures']}, "
            f"'code archive' punts={ph['code_archive_punts']}, open TODO comments={ph['open_todo_comments']}"
        )
        return 0

    if args.cmd == "check":
        rep = evaluate_gate(args.gate, run_tests=args.run_pytest)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            verdict = "PASS" if rep["passed"] else "OPEN / FAIL"
            print(f"Gate {rep['gate']} ({rep['title']}): {verdict}")
            for c in rep["checks"]:
                print(f"  - [{_badge(c)}] {c['name']}: {c['detail']}")
        return 0 if rep["passed"] else 1

    if args.cmd == "packet":
        rep = evaluate_gate(args.gate, run_tests=args.run_pytest)
        out = args.out or (ROOT / "artifacts" / "gates" / f"{args.gate}_{args.member}_packet.md")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_packet(rep, args.member), encoding="utf-8")
        disp = out.resolve().relative_to(ROOT) if out.resolve().is_relative_to(ROOT) else out
        print(f"wrote {disp} (passed={rep['passed']})")
        return 0

    return 1


if __name__ == "__main__":
    for _s in (sys.stdin, sys.stdout, sys.stderr):   # on Windows a pipe is cp1252, and messages are not
        if hasattr(_s, "reconfigure"):
            _s.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
