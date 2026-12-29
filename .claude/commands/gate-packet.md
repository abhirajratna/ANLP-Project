---
description: Generate a verified Gate Checkpoint Packet (G0..G5) for Antigravity inspection and broadcast readiness to the team bus.
argument-hint: <G0|G1|G2|G3|G4|G5>
---

Prepare the official **Antigravity Checkpoint Packet** for gate `$ARGUMENTS` (default to the next open gate from `python3 tools/gate_check.py status` if `$ARGUMENTS` is empty):

1. Spawn `stat-verifier` to run `pytest tests/ -q` and check holdout split integrity.
2. Run:
   ```bash
   MEMBER=$(python3 tools/coord.py whoami)
   python3 tools/gate_check.py packet ${GATE} --member "${MEMBER}" --run-pytest
   ```
3. Read the generated packet at `artifacts/gates/${GATE}_${MEMBER}_packet.md` and append a short **Key Empirical & Scientific Summary** section with:
   - Exact branch & commit SHA (`git rev-parse --short HEAD`)
   - Key metrics / table diffs vs baseline
   - Any open questions or decisions for Antigravity
4. Broadcast on the team bus:
   ```bash
   python3 tools/coord.py status "${GATE} packet ready for Antigravity sign-off ($(git rev-parse --short HEAD))"
   python3 tools/coord.py send all fyi "Gate ${GATE} packet ready for Antigravity check" --body "See artifacts/gates/${GATE}_${MEMBER}_packet.md on branch $(git rev-parse --abbrev-ref HEAD)"
   ```
5. Print the **Antigravity Review Prompt** box clearly to the user and **WAIT** for Antigravity's approval before touching report-half data or advancing to the next gate.
