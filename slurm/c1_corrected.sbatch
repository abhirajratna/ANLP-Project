#!/bin/bash
#SBATCH --job-name=c3-c1corr
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --cpus-per-task=12
#SBATCH --mem=36000M
#SBATCH --time=12:00:00
#SBATCH --array=0-9%1
#SBATCH --output=/home2/%u/c3/logs/c1corr-%A_%a.out
#
# E1/E2 of every C1 arm for the two primary mask arms, twice (deviation 20):
#   frozen/     prereg-v1 settings on the code that no longer mutates the ECE/ICC mask
#   corrected/  spline own calibrator, calibrators fitted on |M| >= 32, two-stage intervals
# CPU only.  Reads /share1/$USER/traces through $C3_LOGIN_HOST (8B) and the public HF
# dataset ANLP-project/c3-traces (110M); every part is checked against its sha256.
#
#   cd <clean checkout> && C3_REPO=$PWD sbatch slurm/c1_corrected.sbatch
#   C3_VARIANTS=1 C3_REPO=$PWD sbatch --array=0-6%1 slurm/c1_corrected.sbatch   # knots, additive, clean
#   C3_MASK_RATE=1 C3_REPO=$PWD sbatch slurm/c1_corrected.sbatch                # E1 by mask rate
#   C3_CORRECTED_ONLY=1 OUT=<new root> C3_REPO=$PWD sbatch slurm/c1_corrected.sbatch  # corrected alone
#   C3_TAIL=1 OUT=<new root> C3_REPO=$PWD sbatch --array=0-6%2 slurm/c1_corrected.sbatch  # deviation 24
set -euo pipefail
REPO_DIR="${C3_REPO:-$SLURM_SUBMIT_DIR}"
if [ "${C3_CORRECTED_ONLY:-0}${C3_TAIL:-0}" != 00 ] && [ -z "${OUT:-}" ]; then
    echo "[corr] FATAL: C3_CORRECTED_ONLY and C3_TAIL need OUT=<new root>, or it would overwrite the main run"; exit 1
fi
OUT="${OUT:-/home2/$USER/c3-runs/c1-corrected}"
M=artifacts/split_manifest
P=artifacts/t2_pilot/floor_
ARMS=(
  "LladaInstructMbpp  c1-llada-instruct-mbpp-v2 ${M}_mbpp.json      ${P}llada_base_fp16.json"
  "DreamInstructMbpp  c1-dream-instruct-mbpp    ${M}_mbpp.json      ${P}dream-7b-base_fp16.json"
  "LladaInstructGsm   c1-llada-instruct-gsm8k   ${M}_gsm8k.json     ${P}llada_base_fp16.json"
  "DreamInstructGsm   c1-dream-instruct-gsm8k   ${M}_gsm8k.json     ${P}dream-7b-base_fp16.json"
  "LladaBase          c1-llada-base             ${M}.json           ${P}llada_base_fp16.json"
  "DreamBase          c1-dream-base             ${M}.json           ${P}dream-7b-base_fp16.json"
  "Mdlm               main-110m-v3              ${M}.json           ${P}local-110m-v3_fp32.json"
  "LladaBaseTimeSplit c1ts-llada-base           ${M}_timesplit.json ${P}llada_base_fp16.json"
  "DreamBaseTimeSplit c1ts-dream-base           ${M}_timesplit.json ${P}dream-7b-base_fp16.json"
  "MdlmTimeSplit      timesplit-110m-v3         ${M}_timesplit.json ${P}local-110m-v3_fp32.json"
)
read -r LABEL RUN MANIFEST FLOOR_JSON <<<"${ARMS[$SLURM_ARRAY_TASK_ID]}"

if ! type module >/dev/null 2>&1; then
    for f in /opt/Modules/*/init/bash /usr/share/Modules/init/bash /etc/profile.d/modules.sh; do
        [ -r "$f" ] && . "$f" && break
    done
fi
module load u22/python/3.12.4
source "$REPO_DIR/slurm/activate_env.sh"
cd "$REPO_DIR"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "[corr] FATAL: $REPO_DIR has uncommitted changes"; exit 1; }
export C3_GIT_COMMIT="$(git rev-parse HEAD)" OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
STAGE="$C3_SCRATCH/c1corr"
mkdir -p "$STAGE/$RUN" "$OUT"
echo "[corr] node=$(hostname) arm=$LABEL run=$RUN commit=$C3_GIT_COMMIT"

if [[ "$RUN" == *110m* ]]; then
    "$C3_PY" -c 'import sys; from huggingface_hub import snapshot_download
snapshot_download("ANLP-project/c3-traces", repo_type="dataset", local_dir=sys.argv[1], allow_patterns=sys.argv[2] + "/*")' "$STAGE" "$RUN"
else
    rsync -a --exclude '*.tmp' -e "ssh $C3_SSH_OPTS" "$USER@$C3_LOGIN_HOST:/share1/$USER/traces/$RUN/" "$STAGE/$RUN/"
fi
T="$STAGE/$RUN/$RUN.dataset.json"
"$C3_PY" -c 'import sys; from c3.traces.shards import dataset_files; print("[corr]", len(dataset_files(sys.argv[1], verify=True)), "parts, sha256 ok")' "$T"
FLOOR=$("$C3_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["plan_v2"]["floor_delta"])' "$FLOOR_JSON")

COMMON=(--traces "$T" --split half --manifest "$MANIFEST" --n-boot 10000 --floor "$FLOOR" --knots 9
        --mask-kinds uniform decoder:topk_conf:k4 --skip-regression --no-figures)
CORR=(--own-form spline --calibrator-population eval --cal-boot 1000)
run() { "$C3_PY" scripts/analyze_traces.py "${COMMON[@]}" --label "$LABEL" "$@"; }
if [ "${C3_MASK_RATE:-0}" = 1 ]; then     # E1 by mask rate, both halves (deviation 22)
    for half in fit report; do
        "$C3_PY" scripts/c1_mask_rate.py --traces "$T" --manifest "$MANIFEST" --half "$half" \
            --label "$LABEL" --out "$OUT/mask_rate/${LABEL}_$half.json"
    done
elif [ "${C3_VARIANTS:-0}" = 1 ]; then      # the sensitivity runs of the corrected E2 (arms 0-6)
    run "${CORR[@]}" --knots 5  --out "$OUT/corrected/${LABEL}_knots5"
    run "${CORR[@]}" --knots 13 --out "$OUT/corrected/${LABEL}_knots13"
    run "${CORR[@]}" --context-model additive --out "$OUT/corrected/${LABEL}_additive"
    case "$LABEL" in
        LladaBase) run "${CORR[@]}" --exclude-docs artifacts/contamination_llada-8b-base.json --out "$OUT/corrected/${LABEL}_clean" ;;
        DreamBase) run "${CORR[@]}" --exclude-docs artifacts/contamination_dream-7b-base.json --out "$OUT/corrected/${LABEL}_clean" ;;
    esac
elif [ "${C3_CORRECTED_ONLY:-0}" = 1 ]; then     # no frozen run: OUT must not be the default root
    run "${CORR[@]}" --out "$OUT/corrected/$LABEL"
elif [ "${C3_TAIL:-0}" = 1 ]; then      # Own and the whole curse with tail knots; its E2 is not used
    run "${CORR[@]}" --own-form spline_tail --out "$OUT/corrected/${LABEL}_tail"
else
    run --out "$OUT/frozen/$LABEL"
    run "${CORR[@]}" --out "$OUT/corrected/$LABEL"
fi
rm -rf "${STAGE:?}/$RUN"
echo "[corr] done $LABEL"
