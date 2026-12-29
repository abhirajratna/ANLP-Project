---
description: Run an adversarial Gemini Pro review (Area Chair, Math Statistician, C3 Policy Critic, or Paper Editor) on specified files.
argument-hint: <reviewer|math|c3-lab|prose> <files and focus question>
---

Delegate to the `gemini-reviewer` subagent to stress-test our work with Gemini Pro (`$ARGUMENTS`):

1. Identify the mode (`reviewer`, `math`, `c3-lab`, or `prose`) and target files from `$ARGUMENTS` (if omitted, default to `reviewer` on the files changed in `git diff --name-only origin/main...HEAD`).
2. Run `python3 tools/gemini_consult.py --mode <mode> --tag <topic> --files <files...> --prompt "<question>"`.
3. If this machine lacks local Gemini Pro auth (exit code 2), dispatch the saved `runs/reviews/*_BUNDLE.md` path via `python3 tools/coord.py send all request "Gemini Pro critique requested"` so one of the 3 Gemini Pro teammates' agents runs it automatically on their next `/loop-step`.
4. Triage the returned critique into:
   - **Must-Fix Now (Fatal / Major valid points)**
   - **Rebuttal / Already Addressed (explain why)**
   - **Defer to Limitations**
