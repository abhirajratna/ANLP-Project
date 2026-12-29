---
description: Sync with all 4 Claudes on coord-bus, clean stale claims, inspect open PRs, and show the live G0..G5 scorecard.
---

Use the `bus-coordinator` subagent to perform a full 4-Claude synchronization check:

1. Run:
   ```bash
   python3 tools/coord.py whoami
   python3 tools/coord.py board
   python3 tools/coord.py inbox
   python3 tools/coord.py workstreams --paths
   python3 tools/gate_check.py status
   gh pr list --limit 15
   ```
2. Summarize in a compact dashboard:
   - What each of the 4 teammates (`abhiraj`, `ayush`, `ojas`, `parth`) is currently running
   - Open messages / blockers requiring your immediate reply
   - Stale claims that should be released or taken over
   - Which gate (`G0`..`G5`) is active and what exact dependency blocks it
