---
description: Run an adversarial Gemini Pro review (Area Chair, Math Statistician, C3 Policy Critic, or Paper Editor) on specified files.
argument-hint: <reviewer|math|c3-lab|prose> <files and focus question>
---

Delegate to the `gemini-reviewer` subagent to stress-test our work with Gemini Pro (`$ARGUMENTS`):

1. Identify the mode (`reviewer`, `math`, `c3-lab`, or `prose`) and target files from `$ARGUMENTS` (if omitted, default to `reviewer` on the files changed in `git diff --name-only origin/main...HEAD`).
2. Run `python3 tools/gemini_consult.py --mode <mode> --tag <topic> --files <files...> --prompt "<question>"`.
3. Commit and push first. If this machine has no working Gemini Pro (exit code 2), the script itself asks the team on the bus, naming the pushed commit and the command to run; do not send the request again, and never send a `runs/reviews/` path, which exists only on this machine. If it prints "Not relayed", push and rerun it.
4. Triage the returned critique into:
   - **Must-Fix Now (Fatal / Major valid points)**
   - **Rebuttal / Already Addressed (explain why)**
   - **Defer to Limitations**
