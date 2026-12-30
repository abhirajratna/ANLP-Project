#!/usr/bin/env bash
# One-command onboarding for each of the 4 teammates into the Publishable-Paper v2 Loop.
# Usage: bash loop/BOOTSTRAP_TEAM.sh <abhiraj|ayush|ojas|parth>
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MEMBER="${1:-}"
if [[ -z "$MEMBER" ]]; then
  echo "Usage: bash loop/BOOTSTRAP_TEAM.sh <abhiraj|ayush|ojas|parth>"
  exit 1
fi

case "$MEMBER" in
  parth)   WS="c3-methods" ;;
  abhiraj) WS="c1-sweep" ;;
  ojas)    WS="c2-probe" ;;
  ayush)   WS="integration" ;;
  *)
    echo "Error: member must be one of: abhiraj, ayush, ojas, parth (got '$MEMBER')"
    exit 1
    ;;
esac

echo "=== [1/5] Setting coord-bus identity to '$MEMBER' ==="
python3 tools/coord.py whoami --set "$MEMBER"

echo "=== [2/5] Claiming v2 workstream '$WS' ==="
python3 tools/coord.py own "$WS" || echo "(workstream already owned; check 'python3 tools/coord.py workstreams')"

echo "=== [3/5] Releasing any stale expired claims held by '$MEMBER' ==="
while IFS= read -r line; do
  if [[ "$line" == *"[STALE]"* ]]; then
    RES="${line%% ->*}"
    python3 tools/coord.py release "$RES" || true
  fi
done < <(python3 tools/coord.py claims --mine)

echo "=== [4/5] Checking local Claude Pro & Gemini Pro CLI tools ==="
if command -v claude >/dev/null 2>&1; then
  echo "  [OK] claude CLI found: $(command -v claude)"
else
  echo "  [WARN] claude CLI not on PATH. Install Claude Code: npm install -g @anthropic-ai/claude-code"
fi

if command -v gemini >/dev/null 2>&1; then
  echo "  [OK] gemini CLI found: $(command -v gemini) (Gemini Pro reviews active)"
elif [[ -n "${GEMINI_API_KEY:-}" || -n "${GOOGLE_API_KEY:-}" ]]; then
  echo "  [OK] GEMINI_API_KEY detected (Gemini REST bridge active)"
else
  echo "  [INFO] No local 'gemini' CLI or GEMINI_API_KEY detected."
  echo "         If you are one of the 3 teammates with Gemini Pro, enable it in 30s:"
  echo "           npm install -g @google/gemini-cli && gemini   # sign in with Google Gemini Pro account"
  echo "         (Otherwise, tools/gemini_consult.py will auto-bundle prompts onto coord-bus for teammates!)"
fi

echo "=== [5/5] Live Gate Scorecard ==="
python3 tools/gate_check.py status

cat <<EOF

================================================================================
READY! Start your autonomous tiered Claude + Gemini loop:
  1. Open terminal in: $ROOT
  2. Start main Claude on Sonnet (saves Pro quota; Opus subagents & Gemini handle heavy thinking!):
       claude --model sonnet
  3. Paste the "${MEMBER^^}" kickoff prompt from: loop/PROMPTS_4_CLAUDES.md
  4. /loop-step asks Gemini to review each finished task. To also review at the end of every
     turn, start Claude with C3_GEMINI_HOOK=1 (off by default: it sends your diff to Google).
  5. For unattended continuous execution after initial branch setup, run inside Claude:
       /loop 20m /loop-step
  6. At every Gate milestone (G0..G5) or hard architectural fork, run /gate-packet and
     have Antigravity (Gemini Carbon) review & sign off!
================================================================================
EOF
