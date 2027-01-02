#!/bin/bash
#SBATCH --job-name=c3-features
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --cpus-per-task=12
#SBATCH --mem=36000M
#SBATCH --time=06:00:00
#SBATCH --output=/home2/%u/c3/logs/features-%j.out
#
# Step 1 of deviation 32 for one model and train split, then the fits (CPU only):
#
#   bash slurm/submit_g3.sh features
#   bash slurm/submit_g3.sh fit              # when the features of step 1 are committed
#   bash slurm/submit_g3.sh transfer         # deviation 28: do the train budgets hold on split 0?
#   C3_TRACES_ROOT=/share1/abhiraj.ratna/traces bash slurm/submit_g3.sh features   # merged by someone else
#
# Pulls $C3_TRACES_ROOT/$C3_RUN (merged: it must hold $C3_RUN.dataset.json) to node-local SSD and runs
# scripts/c3b_feature_choice.py.  Writes artifacts/c3/g3_feature_choice_<model>_<task>.json.  C3_STEP=fit reads
# that file and writes the two calibrators of the sweep, artifacts/c3/g3_<model>_fp16_{c3a,c3b}-<task>.json.
# C3_STEP=transfer checks that C3b fit on the test traces $C3_RUN, split 0 only, and writes
# artifacts/c3/g3_budget_transfer_<model>_<test task>.json.  C3_STEP=adjbudget calibrates beta for C3b with the
# neighbour cost C3_ADJ (> 0); transfer with the same C3_ADJ checks those.  C3_STEP=safelabel (deviation 34) compares
# C3b's label with a stricter one and writes artifacts/c3/g3_safe_label_<model>_<task>.json.  C3_STEP=strictfit
# (deviation 35) fits C3b with that label: g3_<model>_fp16_c3bstrict-<task>.json.  C3_STEP=cutbudget calibrates the
# cutoffs of C3_VERSION=c3b_cut or c3b_cut_strict; transfer with the same C3_VERSION checks those.  Never over an existing file.
set -euo pipefail
REPO_DIR="${C3_REPO:-/home2/$USER/c3}"
BLOBS="${C3_BLOBS:-/share1/$USER}"
RUN="${C3_RUN:?set C3_RUN}" MODEL="${C3_MODEL:?set C3_MODEL}" TASK="${C3_TASK:?set C3_TASK}"
ROOT="${C3_TRACES_ROOT:-$BLOBS/traces}"
STEP="${C3_STEP:-features}" ADJ="${C3_ADJ:-}" SUF=""
[ -z "$ADJ" ] || SUF="_adj$ADJ"
VERSION="${C3_VERSION:-}"
case "$VERSION" in
'') ;;
c3b_cut|c3b_cut_strict) [ -z "$ADJ" ] || { echo "[features] FATAL: C3_ADJ with C3_VERSION=$VERSION"; exit 1; }; SUF="_${VERSION#c3b_}" ;;
*) echo "[features] FATAL: C3_VERSION=$VERSION (c3b_cut or c3b_cut_strict)"; exit 1 ;;
esac
CHOICE="artifacts/c3/g3_feature_choice_${MODEL}_$TASK.json"
C3A="artifacts/c3/g3_${MODEL}_fp16_c3a-$TASK.json" C3B="artifacts/c3/g3_${MODEL}_fp16_c3b-$TASK.json"
case "$STEP" in
features) OUTS=("$CHOICE") ;;
fit) OUTS=("$C3A" "$C3B") ;;
safelabel) OUTS=("artifacts/c3/g3_safe_label_${MODEL}_$TASK.json") ;;
cutbudget)
    : "${C3_VERSION:?set C3_VERSION}"
    FIT="$C3B" STRICT=""
    [ "$VERSION" = c3b_cut ] || STRICT="artifacts/c3/g3_${MODEL}_fp16_c3bstrict-$TASK.json"
    OUTS=("artifacts/c3/g3_${MODEL}_fp16_c3b-${TASK}_crc$SUF.json") ;;
strictfit) FIT="$C3B" OUTS=("artifacts/c3/g3_${MODEL}_fp16_c3bstrict-$TASK.json") ;;
transfer)
    FIT="artifacts/c3/g3_${MODEL}_fp16_c3b-$TASK-train.json" BUDGETS="${SUF:+artifacts/c3/g3_${MODEL}_fp16_c3b-$TASK-train_crc$SUF.json}"
    [ "$VERSION" != c3b_cut_strict ] || FIT="artifacts/c3/g3_${MODEL}_fp16_c3bstrict-$TASK-train.json"
    OUTS=("artifacts/c3/g3_budget_transfer_${MODEL}_$TASK$SUF.json") ;;
adjbudget)
    : "${C3_ADJ:?set C3_ADJ}"
    FIT="$C3B" OUTS=("artifacts/c3/g3_${MODEL}_fp16_c3b-${TASK}_crc$SUF.json") ;;
*) echo "[features] FATAL: C3_STEP=$STEP (features, fit, safelabel, strictfit, adjbudget, cutbudget or transfer)"; exit 1 ;;
esac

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
LEFT=0                                     # a rerun after a failure makes only what is missing
for f in "${OUTS[@]}"; do [ -e "$f" ] || LEFT=1; done
[ "$LEFT" = 1 ] || { echo "[features] FATAL: ${OUTS[*]} exists; results are append-only"; exit 1; }
[ -z "${FIT:-}" ] || [ -s "$FIT" ] || { echo "[features] FATAL: $FIT is missing: run fit first"; exit 1; }
[ -z "${STRICT:-}" ] || [ -s "$STRICT" ] || { echo "[features] FATAL: $STRICT is missing: run strictfit first"; exit 1; }
[ -z "${BUDGETS:-}" ] || [ -s "$BUDGETS" ] || { echo "[features] FATAL: $BUDGETS is missing: run adjbudget or cutbudget first"; exit 1; }
case "$STEP" in fit|safelabel|strictfit) false ;; esac || [ -s "$CHOICE" ] || { echo "[features] FATAL: $CHOICE is missing: run step 1 first"; exit 1; }
echo "[features] step=$STEP node=$(hostname) run=$RUN commit=$C3_GIT_COMMIT"
rsync -a --exclude '*.tmp' -e "ssh $C3_SSH_OPTS" "$USER@$C3_LOGIN_HOST:$ROOT/$RUN/" "$DIR/" \
    || { echo "[features] FATAL: could not pull $ROOT/$RUN"; exit 1; }
[ -s "$DIR/$RUN.dataset.json" ] || { echo "[features] FATAL: $RUN is not merged"; exit 1; }
if [ "$STEP" = transfer ]; then
    "$C3_PY" scripts/c3b_budget_transfer.py --fit "$FIT" --traces "$DIR/$RUN.dataset.json" \
        --manifest "artifacts/split_manifest_$TASK.json" ${BUDGETS:+--budgets "$BUDGETS"} --out "${OUTS[0]}"
    echo "[features] done: ${OUTS[0]} -- commit it"
    exit 0
fi
if [ "$STEP" = adjbudget ]; then
    "$C3_PY" scripts/c3b_adj_budget.py --fit "$FIT" --traces "$DIR/$RUN.dataset.json" \
        --manifest "artifacts/split_manifest_$TASK.json" --adj "$ADJ" --out "${OUTS[0]}"
    echo "[features] done: ${OUTS[0]} -- commit it"
    exit 0
fi
if [ "$STEP" = cutbudget ]; then
    "$C3_PY" scripts/c3b_cut_budget.py --c3b "$FIT" ${STRICT:+--strict "$STRICT"} --traces "$DIR/$RUN.dataset.json" \
        --manifest "artifacts/split_manifest_$TASK.json" --out "${OUTS[0]}"
    echo "[features] done: ${OUTS[0]} -- commit it"
    exit 0
fi
if [ "$STEP" = fit ]; then
    COMMON=(--traces "$DIR/$RUN.dataset.json" --manifest "artifacts/split_manifest_$TASK.json" --active-block-only)
    [ -e "$C3B" ] || "$C3_PY" scripts/fit_c3b_calibrator.py "${COMMON[@]}" --features "$CHOICE" --out "$C3B"
    [ -e "$C3A" ] || "$C3_PY" scripts/fit_c3a_calibrator.py "${COMMON[@]}" --out "$C3A"
    echo "[features] done: ${OUTS[*]} -- commit them"
    exit 0
fi
if [ "$STEP" = strictfit ]; then
    "$C3_PY" scripts/fit_c3b_strict.py --traces "$DIR/$RUN.dataset.json" --features "$CHOICE" \
        --manifest "artifacts/split_manifest_$TASK.json" --c3b "$FIT" --out "${OUTS[0]}"
    echo "[features] done: ${OUTS[0]} -- commit it"
    exit 0
fi
ARGS=()                                    # GSM8K was collected on a list; MBPP on the whole split
[ "$TASK" != gsm8k-train ] || ARGS=(--doc-ids artifacts/c3/g3_fit_docs_gsm8k-train.json)
if [ "$STEP" = safelabel ]; then
    "$C3_PY" scripts/c3b_safe_label.py --traces "$DIR/$RUN.dataset.json" --features "$CHOICE" \
        --manifest "artifacts/split_manifest_$TASK.json" ${ARGS[@]+"${ARGS[@]}"} --out "${OUTS[0]}"
    echo "[features] done: ${OUTS[0]} -- commit it"
    exit 0
fi
"$C3_PY" scripts/c3b_feature_choice.py --traces "$DIR/$RUN.dataset.json" \
    --manifest "artifacts/split_manifest_$TASK.json" ${ARGS[@]+"${ARGS[@]}"} --out "$CHOICE"
echo "[features] done: $CHOICE -- commit it"
