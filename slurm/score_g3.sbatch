#!/bin/bash
#SBATCH --job-name=c3-g3-score
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --cpus-per-task=12
#SBATCH --mem=36000M
#SBATCH --time=12:00:00
#SBATCH --output=/home2/%u/c3/logs/g3-score-%j.out
#
# Scores the whole G3 sweep and runs the main test (CPU only): bash slurm/submit_g3.sh score
# Every run must be in $PERSIST/t12 of this account.  Writes the verdicts beside the runs and
# artifacts/c3/g3_main_test.json, never over an existing one.  A stopped job can be submitted again.
set -euo pipefail
REPO_DIR="${C3_REPO:-/home2/$USER/c3}"
if ! type module >/dev/null 2>&1; then
    for f in /opt/Modules/*/init/bash /usr/share/Modules/init/bash /etc/profile.d/modules.sh; do
        [ -r "$f" ] && . "$f" && break
    done
fi
module load u22/python/3.12.4
source "$REPO_DIR/slurm/activate_env.sh"
export C3_GIT_COMMIT="$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
export TMPDIR="$C3_SCRATCH/g3-score.$SLURM_JOB_ID" PYTHONUTF8=1       # the models' programs run there
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
cd "$REPO_DIR"
echo "[score] node=$(hostname) commit=$C3_GIT_COMMIT"
"$C3_PY" scripts/g3_score.py --runs "$C3_PERSIST/t12" --tasks "$C3_PERSIST/corpus/tasks" \
    --workers "${SLURM_CPUS_PER_TASK:-4}" --out artifacts/c3/g3_main_test.json
echo "[score] done: artifacts/c3/g3_main_test.json -- commit it, then scripts/g3_paper_outputs.py"
