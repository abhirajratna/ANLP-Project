#!/bin/bash
#SBATCH --job-name=c3-c1fact
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --cpus-per-task=12
#SBATCH --mem=36000M
#SBATCH --time=06:00:00
#SBATCH --output=/home2/%u/c3/logs/c1fact-%j.out
#
# The model x text 2x2 of C1 (deviation 21).  CPU only.
#
#   cd <clean checkout> && C3_REPO=$PWD OUT=<new .json> sbatch slurm/c1_factorial.sbatch
#   OWN_FORM=spline_tail: the tail-knot check of deviation 25
#   FINE_BANDS=1: E1 with a mask-rate edge at 0.9 (deviation 27)
#   SCRIPT=scripts/c1_binned_curse.py: its spline-free check
#
# Pulls the five runs from /share1 through $C3_LOGIN_HOST, writes the zero-copy manifest of each
# collected c1x run (parts, sha256, rows; the merge refuses missing or duplicate documents) and
# pushes it back beside the parts, then runs scripts/c1_factorial.py.
set -euo pipefail
REPO_DIR="${C3_REPO:-$SLURM_SUBMIT_DIR}"
: "${OUT:?set OUT, the result file}"
[ ! -e "$OUT" ] || { echo "[fact] FATAL: $OUT exists"; exit 1; }
if ! type module >/dev/null 2>&1; then
    for f in /opt/Modules/*/init/bash /usr/share/Modules/init/bash /etc/profile.d/modules.sh; do
        [ -r "$f" ] && . "$f" && break
    done
fi
module load u22/python/3.12.4
source "$REPO_DIR/slurm/activate_env.sh"
cd "$REPO_DIR"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "[fact] FATAL: $REPO_DIR has uncommitted changes"; exit 1; }
export C3_GIT_COMMIT="$(git rev-parse HEAD)" OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
STAGE="$C3_SCRATCH/c1fact-$SLURM_JOB_ID"
REMOTE="$USER@$C3_LOGIN_HOST:/share1/$USER/traces"
echo "[fact] node=$(hostname) commit=$C3_GIT_COMMIT"
for RUN in c1-llada-base c1-llada-instruct-gsm8k c1x-llada-instruct-fineweb c1x-llada-base-gsm8k-fewshot c1x-llada-instruct-gsm8k-fewshot; do
    mkdir -p "$STAGE/$RUN"
    rsync -a --exclude '*.tmp' -e "ssh $C3_SSH_OPTS" "$REMOTE/$RUN/" "$STAGE/$RUN/"
    M="$STAGE/$RUN/$RUN.dataset.json"
    if [ ! -e "$M" ]; then
        "$C3_PY" scripts/merge_traces.py --stem "$STAGE/$RUN/$RUN" --out "$M"
        rsync -a --ignore-existing -e "ssh $C3_SSH_OPTS" "$M" "$REMOTE/$RUN/"
    fi
    "$C3_PY" -c 'import sys; from c3.traces.shards import dataset_files; print("[fact]", sys.argv[1], len(dataset_files(sys.argv[1], verify=True)), "parts, sha256 ok")' "$M"
done
"$C3_PY" "${SCRIPT:-scripts/c1_factorial.py}" --traces "$STAGE" --out "$OUT" ${OWN_FORM:+--own-form "$OWN_FORM"} ${FINE_BANDS:+--fine-bands}
rm -rf "${STAGE:?}"
echo "[fact] done $OUT"
