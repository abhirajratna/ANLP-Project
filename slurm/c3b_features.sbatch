#!/bin/bash
#SBATCH --job-name=c3-features
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --cpus-per-task=12
#SBATCH --mem=36000M
#SBATCH --time=06:00:00
#SBATCH --output=/home2/%u/c3/logs/features-%j.out
#
# Step 1 of deviation 32 for one model and train split (CPU only):
#
#   bash slurm/submit_g3.sh features
#   C3_TRACES_ROOT=/share1/abhiraj.ratna/traces bash slurm/submit_g3.sh features   # merged by someone else
#
# Pulls $C3_TRACES_ROOT/$C3_RUN (merged: it must hold $C3_RUN.dataset.json) to node-local SSD and runs
# scripts/c3b_feature_choice.py.  Writes artifacts/c3/g3_feature_choice_<model>_<task>.json, never over an
# existing one.
set -euo pipefail
REPO_DIR="${C3_REPO:-/home2/$USER/c3}"
BLOBS="${C3_BLOBS:-/share1/$USER}"
RUN="${C3_RUN:?set C3_RUN}" MODEL="${C3_MODEL:?set C3_MODEL}" TASK="${C3_TASK:?set C3_TASK}"
ROOT="${C3_TRACES_ROOT:-$BLOBS/traces}"
OUT="artifacts/c3/g3_feature_choice_${MODEL}_$TASK.json"

if ! type module >/dev/null 2>&1; then
    for f in /opt/Modules/*/init/bash /usr/share/Modules/init/bash /etc/profile.d/modules.sh; do
        [ -r "$f" ] && . "$f" && break
    done
fi
module load u22/python/3.12.4
source "$REPO_DIR/slurm/activate_env.sh"
export C3_GIT_COMMIT="$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
DIR="$C3_SCRATCH/features/$RUN"
mkdir -p "$DIR"
cd "$REPO_DIR"
[ ! -e "$OUT" ] || { echo "[features] FATAL: $OUT exists; results are append-only"; exit 1; }
echo "[features] node=$(hostname) run=$RUN commit=$C3_GIT_COMMIT"
rsync -a --exclude '*.tmp' -e "ssh $C3_SSH_OPTS" "$USER@$C3_LOGIN_HOST:$ROOT/$RUN/" "$DIR/" \
    || { echo "[features] FATAL: could not pull $ROOT/$RUN"; exit 1; }
[ -s "$DIR/$RUN.dataset.json" ] || { echo "[features] FATAL: $RUN is not merged"; exit 1; }
ARGS=()                                    # GSM8K was collected on a list; MBPP on the whole split
[ "$TASK" != gsm8k-train ] || ARGS=(--doc-ids artifacts/c3/g3_fit_docs_gsm8k-train.json)
"$C3_PY" scripts/c3b_feature_choice.py --traces "$DIR/$RUN.dataset.json" \
    --manifest "artifacts/split_manifest_$TASK.json" ${ARGS[@]+"${ARGS[@]}"} --out "$OUT"
echo "[features] done: $OUT -- commit it"
