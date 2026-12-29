---
description: Execute one autonomous iteration with Sonnet/Opus model tiering and mandatory post-task Gemini verification + proactive suggestions.
argument-hint: [optional focus or gate G0..G5]
---

Execute one disciplined, end-to-end iteration of our **4-Claude + Closed-Loop Gemini Verifier + Antigravity Gatekeeper** workflow (`$ARGUMENTS`):

1. **Sync Bus & Handle Pending Gemini Requests (`bus-coordinator` — Sonnet):**
   - Run `python3 tools/coord.py inbox`, `python3 tools/coord.py board`, and `python3 tools/gate_check.py status`.
   - Handle any open `blocker` or `request` first. If a teammate's machine posted an `"Auto-Gemini review requested: runs/reviews/*_BUNDLE.md"` message and this machine has Gemini Pro active, run `gemini < <bundle_path>` (or `tools/gemini_consult.py`), reply with the verdict + suggestions, and `--close` the request!

2. **Claim & Plan with Strict Model Tiering (Save Opus/Carbon for Heavy Thinking!):**
   - Ensure you are on `<member>/<topic>` (NEVER `main`), claim shared paths/runs via `coord.py claim`, and set `coord.py status`.
   - **Menial / Routine Tasks** (boilerplate Python, CLI flags, unit tests, data loaders, SLURM staging, LaTeX macro/table plumbing): delegate to **`code-implementer` (`model: sonnet`)**, **`experiment-runner` (`model: sonnet`)**, or **`paper-writer` (`model: sonnet`)**.
   - **Complex / Heavy-Thinking Tasks** (designing C3++ ranking/risk equations, diagnosing empirical failures, proving 3-term decompositions, auditing statistical bias/leakage): delegate to **`c3-policy-lab` (`model: opus`)**, **`stat-verifier` (`model: opus`)**, and **`gemini-reviewer` (Gemini Pro / Carbon)**.

3. **Mandatory Closed-Loop Gemini Verification & Proactive Suggestions (EVERY Task!):**
   - After your implementation + `pytest` pass, ALWAYS run automatic Gemini verification before opening/updating a PR:
     ```bash
     python3 tools/gemini_consult.py --auto-diff
     ```
     *(Note: `.claude/settings.json` also runs a `Stop` hook so Gemini automatically verifies any modified files and injects suggestions at the end of a turn!)*
   - If Gemini outputs `VERDICT: NEEDS_FIX` (exit code 3), fix every valid bug/leak/math issue immediately via `code-implementer` / `stat-verifier` and re-verify!
   - Read Gemini's `PROACTIVE SUGGESTIONS`: immediately adopt high-value zero-risk improvements, or queue larger experiment ideas onto `coord.py` / your next iteration!

4. **Commit, Push PR, and Broadcast Handoff (`bus-coordinator` — Sonnet):**
   - Commit to `<member>/<topic>`, push to `origin`, open/update PR, post a reproducible `handoff` or `fyi` on `coord.py`, and release finished path claims.

5. **Gate Check (STOP for Antigravity on Gemini Carbon at Gates `G0`..`G5`!):**
   - Run `python3 tools/gate_check.py check <current_gate> --run-pytest`.
   - When the gate passes, run `/gate-packet <current_gate>` and **PAUSE** for **Antigravity (Gemini Carbon)** to inspect and sign off before advancing!
