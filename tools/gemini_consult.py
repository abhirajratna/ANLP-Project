#!/usr/bin/env python3
"""Cross-Model Gemini Pro Consultation & Adversarial Review Bridge.

3 of the 4 teammates have Gemini Pro subscriptions alongside Claude Pro.
This script lets any Claude Code session (or its `gemini-reviewer` subagent)
invoke Gemini Pro for:
  1. `reviewer`  — Harsh ICML / ACL / NeurIPS Area-Chair & Reviewer #2 critique
  2. `math`      — Line-by-line proof, estimator bias, and leakage verification
  3. `c3-lab`    — Algorithmic critique of C3 decoding policies & failure cases
  4. `prose`     — Clarity, self-containment, and narrative cohesion audit

Backends supported automatically (first available):
  A. `gemini` CLI (Google Gemini CLI authenticated with Gemini Pro subscription)
  B. `GEMINI_API_KEY` environment variable (Google AI Studio REST API, stdlib only)
  C. Offline prompt-bundle mode (`--emit-bundle` or automatic fallback) so a
     teammate without local CLI auth can run or send the exact bundle over `coord.py`
     to one of the 3 Gemini Pro holders.

Outputs are saved to `runs/reviews/<timestamp>_<mode>_<tag>.md`.
"""
from __future__ import annotations

import argparse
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
    "reviewer": (
        "You are a harsh but fair Senior Area Chair at ICML 2027 / ACL 2027 reviewing "
        "'C3: Committed Confidence Calibration in Diffusion Language Models'. "
        "Identify every methodological flaw, baseline unfairness, statistical overclaim, "
        "train/test shift, missing control, or unclear argument that could cause rejection. "
        "Rank issues by severity (Fatal, Major, Minor) and give concrete, actionable fixes."
    ),
    "math": (
        "You are a mathematical statistician auditing proofs, cross-fitted plug-in calibrators, "
        "document-cluster bootstraps, Conformal Risk Control bounds, and order-statistic regressions. "
        "Check every equation, edge case, conditioning event, and finite-sample claim for subtle bugs."
    ),
    "c3-lab": (
        "You are an expert in masked diffusion LM decoding (LLaDA, Dream, Fast-dLLM, EB-Sampler, KLASS, "
        "PC-Sampler). Critique our C3 commit policy and calibration features. Focus on why forced commits "
        "or fast-speed parallel commits fail, active-block vs full-canvas shifts, and zero-extra-NFE "
        "improvements that improve the Pareto speed-accuracy frontier AND guarantee calibrated risk."
    ),
    "prose": (
        "You are an award-winning ML/NLP paper editor. Identify cryptic internal codes (E1/E2/T8/T12), "
        "non-self-contained 'code archive' deferrals, dense number-dumps without visual intuition, "
        "and rewrite key passages for crystal-clear A* conference readability."
    ),
}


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
        rel = p.relative_to(ROOT) if p.is_relative_to(ROOT) else p
        parts.append(f"\n## File: {rel}\n```\n{text}\n```")
    return "\n\n".join(parts)


def call_gemini_cli(prompt: str, model: str | None) -> tuple[bool, str]:
    cli = shutil.which("gemini")
    if not cli:
        return False, "gemini CLI not installed"
    cmd = [cli]
    if model:
        cmd += ["-m", model]
    cmd += ["-p", "Review the attached prompt from stdin thoroughly and return structured Markdown."]
    try:
        p = subprocess.run(
            cmd, input=prompt, capture_output=True, text=True, timeout=300, cwd=ROOT
        )
        if p.returncode == 0 and p.stdout.strip():
            return True, p.stdout.strip()
        return False, (p.stderr.strip() or p.stdout.strip() or f"exit {p.returncode}")
    except subprocess.TimeoutExpired:
        return False, "gemini CLI timed out after 300s"


def call_gemini_rest(prompt: str, model: str) -> tuple[bool, str]:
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
        with urllib.request.urlopen(req, timeout=240) as resp:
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=tuple(ROLE_PROMPTS), default="reviewer")
    ap.add_argument("--files", nargs="*", default=[], help="repo-relative files to include")
    ap.add_argument("--prompt", required=True, help="specific review question or instructions")
    ap.add_argument("--tag", default="check", help="short slug for output file")
    ap.add_argument("--model", default=os.environ.get("C3_GEMINI_MODEL", "gemini-2.5-pro"))
    ap.add_argument("--emit-bundle", action="store_true", help="write prompt bundle without calling API")
    ap.add_argument("--out", type=Path, help="explicit output markdown path")
    args = ap.parse_args()

    full_prompt = build_context(args.files, args.prompt, args.mode)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in args.tag)[:40]
    out_dir = ROOT / "runs" / "reviews"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out or (out_dir / f"{ts}_{args.mode}_{slug}.md")

    def _disp(p: Path) -> str:
        rp = p.resolve()
        return str(rp.relative_to(ROOT)) if rp.is_relative_to(ROOT) else str(p)

    if args.emit_bundle:
        out_path.write_text(full_prompt, encoding="utf-8")
        print(f"[bundle] wrote Gemini prompt bundle to {_disp(out_path)}")
        return 0

    ok, result = call_gemini_cli(full_prompt, args.model)
    backend = "gemini-cli"
    if not ok:
        cli_err = result
        ok, result = call_gemini_rest(full_prompt, args.model)
        backend = f"gemini-rest ({args.model})"
        if not ok:
            bundle_path = out_dir / f"{ts}_{args.mode}_{slug}_BUNDLE.md"
            bundle_path.write_text(full_prompt, encoding="utf-8")
            print(
                f"[fallback] Gemini CLI ({cli_err}) and REST ({result}) unavailable on this machine.\n"
                f"Saved ready-to-run prompt bundle at {_disp(bundle_path)}.\n"
                "Tip: install Gemini CLI (`npm i -g @google/gemini-cli && gemini`) with one of the 3 "
                "Gemini Pro accounts, set GEMINI_API_KEY, or send a `coord.py send <teammate> request` "
                "pointing to the bundle."
            )
            return 2

    doc = (
        f"---\nmode: {args.mode}\nbackend: {backend}\ntimestamp: {ts}\n"
        f"files: {', '.join(args.files)}\n---\n\n{result}\n"
    )
    out_path.write_text(doc, encoding="utf-8")
    print(f"[ok] Gemini ({backend}) review written to {_disp(out_path)}")
    print("\n" + "\n".join(result.splitlines()[:40]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
