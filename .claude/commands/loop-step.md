---
description: Execute one autonomous iteration of your assigned v2 publishable-paper workstream (compatible with `/loop 20m /loop-step`).
argument-hint: [optional focus or gate G0..G5]
---

Execute one disciplined, end-to-end autonomous iteration of our 4-Claude + 3-Gemini + Antigravity Gatekeeper loop. Optional focus argument: `$ARGUMENTS`.

Follow these steps strictly in order:

1. **Sync Bus & Gate Scorecard (delegate to `bus-coordinator`):**
   - Run `python3 tools/coord.py inbox`, `python3 tools/coord.py board`, and `python3 tools/gate_check.py status`.
   - Handle any open `blocker` or `request` addressed to you before starting new feature work. If an incoming message is a pending Gemini Pro bundle (`runs/reviews/*_BUNDLE.md`) and this machine has Gemini Pro configured, run it via `gemini-reviewer` and reply with the critique!

2. **Pick Next Highest-Leverage Task in Your Workstream (`loop/PROMPTS_4_CLAUDES.md`):**
   - Ensure you are on a `<member>/<topic>` branch synced with `origin/main` (NEVER on `main`).
   - Run `python3 tools/coord.py owner <target-files>` and `python3 tools/coord.py claim ...` before editing shared files or launching GPU runs.
   - Update `python3 tools/coord.py status "<gate>: working on <task>"`.

3. **Execute & Verify via Specialized Subagents:**
   - Spawn `c3-policy-lab`, `experiment-runner`, or `paper-writer` as appropriate to implement the improvement and its tests.
   - Spawn `stat-verifier` to confirm holdout split integrity (`split == 0` only during policy development!), sign convention (`Delta = conf - agree`), and `pytest tests/ -q` green.
   - For non-trivial algorithmic, statistical, or manuscript changes, spawn `gemini-reviewer` (`tools/gemini_consult.py`) to catch reviewer objections early and fix any valid issues before opening a PR.

4. **Commit, Push Feature Branch / PR, and Broadcast Handoff:**
   - Commit cleanly to `<member>/<topic>`, push to `origin`, and open/update the PR (`gh pr create` or `gh pr view`).
   - Post status + any cross-teammate handoff (`python3 tools/coord.py send <teammate|all> handoff ...`) with exact branch, commit SHA, and command to verify.
   - Release completed path claims.

5. **Check Gate Completion (STOP for Antigravity if Gate Reached!):**
   - Run `python3 tools/gate_check.py check <current_gate> --run-pytest`.
   - When your current milestone gate (`G0`, `G1`, `G2`, `G3`, `G4`, or `G5`) passes, run `/gate-packet <current_gate>` and **PAUSE before advancing to report-half runs or the next gate** so the user can have **Antigravity** audit and sign off!
