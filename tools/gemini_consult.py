#!/usr/bin/env python3
"""Cross-Model Gemini Pro / Carbon Auto-Verifier, Proactive Advisor & Review Bridge.

Runs in THREE ways:
  1. AUTOMATIC STOP HOOK (`--stop-hook`, wired in `.claude/settings.json`):
     Every time Claude finishes a task that modified code, scripts, or LaTeX (tracked by
     diff fingerprint in `.git/gemini-hook-state.json`), Gemini automatically inspects
     what Claude changed, verifies correctness, and injects proactive scientific/code
     suggestions directly back into Claude's loop! Read-only turns cost 0 tokens.
  2. AUTOMATIC POST-TASK STEP (`--auto-diff`, mandatory inside `/loop-step`):
     Audits `git diff origin/main...HEAD` (or working-tree diff) + recent commits, outputs
     `VERDICT: PASS | NEEDS_FIX` plus `PROACTIVE NEXT SUGGESTIONS`, saves the review to
     `runs/reviews/`, and blocks PR creation if `NEEDS_FIX`.
  3. TARGETED DEEP CONSULTATION (`--mode reviewer|math|c3-lab|prose --files ... --prompt ...`):
     Heavy thinking, proof auditing, C3 algorithmic synthesis, and Area-Chair critique.

Backends supported automatically (first available):
  A. `gemini` CLI (Google Gemini CLI authenticated with Gemini Pro subscription)
  B. `GEMINI_API_KEY` / `GOOGLE_API_KEY` environment variable (REST API, stdlib only)
  C. Auto-bus relay (`coord-bus` request bundle) for the 1 of 4 laptops without local Gemini auth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ROLE_PROMPTS = {
    "auto-verify": (
        "You are an autonomous Co-PI and Senior Research Verifier (Gemini Pro / Carbon tier) "
        "working in a closed loop with a Claude coding agent on 'C3: Committed Confidence Calibration "
        "in Diffusion Language Models'.\n"
        "Inspect Claude's latest git diff and commit state carefully.\n"
        "Respond in concise, high-signal Markdown with EXACTLY these three sections:\n"
        "1. `VERDICT: PASS` or `VERDICT: NEEDS_FIX` (use NEEDS_FIX if there is any bug, holdout split leak, "
        "sign error [remember Delta = conf - agree], statistical flaw, broken edge case, or missing test).\n"
        "2. `VERIFICATION FINDINGS`: Specific file:line checks of what Claude just did.\n"
        "3. `PROACTIVE SUGGESTIONS`: 1 to 3 concrete, high-leverage scientific, algorithmic, or code "
        "improvements Claude should consider next on its own."
    ),
    "reviewer": (
        "You are a harsh but fair Senior Area Chair at ICML / NeurIPS / ACL reviewing "
        "'C3: Committed Confidence Calibration in Diffusion Language Models'. "
        "Identify every methodological flaw, baseline unfairness, statistical overclaim, "
        "train/test shift, missing control, or unclear argument that could cause rejection. "
        "Rank issues by severity (Fatal, Major, Minor) and give concrete, actionable fixes."
    ),
    "math": (
        "You are a mathematical statistician auditing proofs, cross-fitted plug-in calibrators, "
        "two-stage document-cluster bootstraps, Conformal Risk Control bounds, and order-statistic regressions. "
        "Check every equation, edge case, conditioning event, and finite-sample claim for subtle bugs."
    ),
    "c3-lab": (
        "You are an expert in masked diffusion LM decoding (LLaDA, Dream, Fast-dLLM, EB-Sampler, KLASS, "
        "PC-Sampler, OSDT). Critique our C3 commit policy and calibration features. Focus on why forced commits "
        "or fast-speed parallel commits fail, active-block vs full-canvas shifts, and zero-extra-NFE "
        "improvements that improve the Pareto speed-accuracy frontier AND guarantee calibrated risk."
    ),
    "prose": (
        "You are an award-winning ML/NLP paper editor. Identify cryptic internal codes (E1/E2/T8/T12), "
        "non-self-contained 'code archive' deferrals, dense number-dumps without visual intuition, "
        "and rewrite key passages for crystal-clear A* conference readability."
    ),
}


def _git(*args: str, timeout: int = 15) -> tuple[int, str]:
    try:
        p = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout
        )
        return p.returncode, p.stdout.strip()
    except Exception:  # noqa: BLE001
        return 1, ""


def _git_common_dir() -> Path:
    rc, out = _git("rev-parse", "--git-common-dir")
    if rc != 0 or not out:
        return ROOT / ".git"
    d = Path(out)
    return d if d.is_absolute() else (ROOT / d).resolve()


def _disp(p: Path) -> str:
    rp = p.resolve()
    return str(rp.relative_to(ROOT)) if rp.is_relative_to(ROOT) else str(p)


def collect_auto_diff_context(max_diff_chars: int = 45000) -> tuple[str, str]:
    """Return (fingerprint_sha256, prompt_context) for current repo changes. Empty fingerprint if no changes."""
    _, branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    _, head_sha = _git("rev-parse", "HEAD")
    _, status = _git("status", "--short")
    _, work_diff = _git("diff", "HEAD", "--", ".", ":(exclude)runs/reviews/*")
    _, branch_diff = _git("diff", "origin/main...HEAD", "--", ".", ":(exclude)runs/reviews/*")
    _, last_commit = _git("log", "-n", "3", "--oneline")

    active_diff = work_diff if work_diff.strip() else branch_diff
    if not active_diff.strip() and not status.strip():
        return "", ""

    fp_raw = f"{branch}\n{head_sha}\n{status}\n{active_diff}".encode("utf-8", errors="replace")
    fp = hashlib.sha256(fp_raw).hexdigest()

    if len(active_diff) > max_diff_chars:
        active_diff = (
            active_diff[:max_diff_chars]
            + f"\n... [truncated {len(active_diff) - max_diff_chars} diff chars] ..."
        )

    prompt = "\n\n".join([
        f"# System Role\n{ROLE_PROMPTS['auto-verify']}",
        f"# Repository Snapshot\n- Branch: `{branch}` (`{head_sha[:8]}`)\n- Recent commits:\n```\n{last_commit}\n```\n- Git status:\n```\n{status or '(clean working tree)'}\n```",
        f"# Diff to Verify & Critique\n```diff\n{active_diff}\n```",
    ])
    return fp, prompt


def build_context(files: list[str], question: str, mode: str, max_chars_per_file: int = 35000) -> str:
    parts = [
        f"# System Role\n{ROLE_PROMPTS[mode]}",
        f"# Specific Task / Question\n{question}",
        "# Attached Repository Files",
    ]
    for f in files:
        p = (ROOT / f).resolve() if not Path(f).is_absolute() else Path(f)
        if not p.exists():
            parts.append(f"\n## File: {f} (MISSING)\n")
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if len(text) > max_chars_per_file:
            text = text[:max_chars_per_file] + f"\n\n... [truncated {len(text) - max_chars_per_file} chars] ..."
        parts.append(f"\n## File: {_disp(p)}\n```\n{text}\n```")
    return "\n\n".join(parts)


def call_gemini_cli(prompt: str, model: str | None, timeout: int = 240) -> tuple[bool, str]:
    cli = shutil.which("gemini")
    if not cli:
        return False, "gemini CLI not installed"
    cmd = [cli]
    if model:
        cmd += ["-m", model]
    cmd += ["-p", "Follow the system role in stdin, audit carefully, and return concise Markdown."]
    try:
        p = subprocess.run(
            cmd, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=ROOT
        )
        if p.returncode == 0 and p.stdout.strip():
            return True, p.stdout.strip()
        return False, (p.stderr.strip() or p.stdout.strip() or f"exit {p.returncode}")
    except subprocess.TimeoutExpired:
        return False, f"gemini CLI timed out after {timeout}s"


def call_gemini_rest(prompt: str, model: str, timeout: int = 180) -> tuple[bool, str]:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return False, "neither GEMINI_API_KEY nor GOOGLE_API_KEY set"
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        cands = data.get("candidates") or []
        if not cands:
            return False, f"no candidates in response: {json.dumps(data)[:400]}"
        parts = cands[0].get("content", {}).get("parts", [])
        text = "\n".join(pt.get("text", "") for pt in parts).strip()
        return (bool(text), text or "empty text response")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        return False, f"HTTP {e.code}: {body}"
    except Exception as e:  # noqa: BLE001
        return False, str(e)


def invoke_gemini(prompt: str, model: str, timeout: int = 180) -> tuple[bool, str, str]:
    ok, res = call_gemini_cli(prompt, model, timeout=timeout)
    if ok:
        return True, "gemini-cli", res
    cli_err = res
    ok, res = call_gemini_rest(prompt, model, timeout=timeout)
    if ok:
        return True, f"gemini-rest ({model})", res
    return False, "unavailable", f"CLI: {cli_err} | REST: {res}"


def run_stop_hook(model: str) -> int:
    """Automatic Claude Code Stop hook: runs Gemini verification + suggestions whenever code/tex changed."""
    try:
        raw_in = sys.stdin.read() or "{}"
        payload = json.loads(raw_in)
    except Exception:  # noqa: BLE001
        payload = {}

    # Never cause an infinite Stop-hook loop: if Claude is already responding to a Stop hook, allow exit.
    if payload.get("stop_hook_active"):
        return 0

    fp, prompt = collect_auto_diff_context()
    if not fp:
        return 0

    state_file = _git_common_dir() / "gemini-hook-state.json"
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        state = {}

    if state.get("last_fingerprint") == fp:
        return 0

    ok, backend, result = invoke_gemini(prompt, model=model, timeout=90)
    state["last_fingerprint"] = fp
    state["updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        state_file.write_text(json.dumps(state), encoding="utf-8")
    except OSError:
        pass

    out_dir = ROOT / "runs" / "reviews"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if not ok:
        # Save bundle silently so the 1 laptop without local Gemini auth never breaks its Claude session
        bundle = out_dir / f"latest_auto_verify_BUNDLE.md"
        bundle.write_text(prompt, encoding="utf-8")
        return 0

    latest_path = out_dir / "latest_gemini_auto_review.md"
    archive_path = out_dir / f"{ts}_auto-verify.md"
    doc = f"---\nmode: auto-verify\nbackend: {backend}\ntimestamp: {ts}\nfingerprint: {fp[:12]}\n---\n\n{result}\n"
    latest_path.write_text(doc, encoding="utf-8")
    archive_path.write_text(doc, encoding="utf-8")

    needs_fix = "VERDICT: NEEDS_FIX" in result.upper()
    # Feed Gemini's verification and proactive suggestions straight back into Claude!
    summary = "\n".join(result.splitlines()[:45])
    if needs_fix:
        print(json.dumps({
            "decision": "block",
            "reason": (
                f"[Gemini Auto-Verifier ({backend}) -> NEEDS_FIX]\n"
                f"Full review saved at {_disp(archive_path)}. Fix the issues below and consider the proactive suggestions:\n\n"
                f"{summary}"
            ),
        }))
    else:
        # Even on PASS, inject one turn of proactive Gemini suggestions (stop_hook_active prevents recursion!)
        print(json.dumps({
            "decision": "block",
            "reason": (
                f"[Gemini Auto-Verifier ({backend}) -> PASS + Proactive Suggestions]\n"
                f"Full review saved at {_disp(archive_path)}. Review Gemini's suggestions below—apply any quick high-value improvement now or note it in your next step, then conclude:\n\n"
                f"{summary}"
            ),
        }))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=tuple(ROLE_PROMPTS), default="reviewer")
    ap.add_argument("--files", nargs="*", default=[], help="repo-relative files to include")
    ap.add_argument("--prompt", default="", help="specific review question or instructions")
    ap.add_argument("--auto-diff", action="store_true", help="automatically verify current git diff & suggest next improvements")
    ap.add_argument("--stop-hook", action="store_true", help="Claude Code Stop hook entry point")
    ap.add_argument("--tag", default="check", help="short slug for output file")
    ap.add_argument("--model", default=os.environ.get("C3_GEMINI_MODEL", "gemini-2.5-pro"))
    ap.add_argument("--emit-bundle", action="store_true", help="write prompt bundle without calling API")
    ap.add_argument("--out", type=Path, help="explicit output markdown path")
    args = ap.parse_args()

    if args.stop_hook:
        return run_stop_hook(args.model)

    if args.auto_diff:
        fp, full_prompt = collect_auto_diff_context()
        if not fp:
            print("[auto-diff] no git changes relative to HEAD / origin/main to verify.")
            return 0
        mode = "auto-verify"
        tag = f"autodiff-{fp[:8]}"
    else:
        if not args.prompt:
            ap.error("--prompt is required unless --auto-diff or --stop-hook is used")
        full_prompt = build_context(args.files, args.prompt, args.mode)
        mode = args.mode
        tag = args.tag

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in tag)[:40]
    out_dir = ROOT / "runs" / "reviews"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out or (out_dir / f"{ts}_{mode}_{slug}.md")

    if args.emit_bundle:
        out_path.write_text(full_prompt, encoding="utf-8")
        print(f"[bundle] wrote Gemini prompt bundle to {_disp(out_path)}")
        return 0

    ok, backend, result = invoke_gemini(full_prompt, model=args.model, timeout=240)
    if not ok:
        bundle_path = out_dir / f"{ts}_{mode}_{slug}_BUNDLE.md"
        bundle_path.write_text(full_prompt, encoding="utf-8")
        # Auto-notify teammates on coord-bus if member identity is configured
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "coord.py"),
                "send",
                "all",
                "request",
                f"Auto-Gemini review requested: {_disp(bundle_path)}",
                "--body",
                f"Run `gemini < {_disp(bundle_path)}` (or `tools/gemini_consult.py`) on a Gemini Pro machine and reply with verdict + suggestions.",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        print(
            f"[fallback] Gemini unavailable locally ({result}).\n"
            f"Saved bundle at {_disp(bundle_path)} and auto-requested review from Gemini Pro teammates on coord-bus."
        )
        return 2

    doc = (
        f"---\nmode: {mode}\nbackend: {backend}\ntimestamp: {ts}\n"
        f"files: {', '.join(args.files) if args.files else '(git diff)'}\n---\n\n{result}\n"
    )
    out_path.write_text(doc, encoding="utf-8")
    (out_dir / "latest_gemini_auto_review.md").write_text(doc, encoding="utf-8")
    print(f"[ok] Gemini ({backend}) review written to {_disp(out_path)}")
    print("\n" + "\n".join(result.splitlines()[:50]))
    if mode == "auto-verify" and "VERDICT: NEEDS_FIX" in result.upper():
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
