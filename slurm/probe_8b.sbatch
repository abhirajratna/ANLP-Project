#!/bin/bash
#SBATCH --job-name=c3-probe8b
#SBATCH --partition=u22
#SBATCH --qos=medium
#SBATCH --gres=gpu:2
#SBATCH --constraint=2080ti
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=/home2/%u/c3/logs/probe8b-%j.out
#
# The T9 probe grid on an 8B model (scripts/run_probe.py), with C3_PROBE_SHOTS examples of the
# same schema and rho before each instance.
#
#     sbatch --export=ALL,C3_PROBE_SHOTS=8 slurm/probe_8b.sbatch
#
# Batch 4 for every number of shots: 8 examples make ~850-1,450 tokens a sequence, and fp16
# results move a little with the batch size, so the arms share one.  The longest 8-example
# sequences (~1,450 tokens) ran out of memory at 4 (job 158432): the token budget takes them 2 at
# a time and leaves the rest, and every 0-example sequence, at 4.
#
# Results go to artifacts/probe/results/ in the repo checkout (commit them).
set -euo pipefail
REPO_DIR="${C3_REPO:-/home2/$USER/c3}"
MODEL="${C3_PROBE_MODEL:-llada-8b-base}"
SHOTS="${C3_PROBE_SHOTS:?set C3_PROBE_SHOTS, e.g. 0 or 8}"
TAG="${C3_PROBE_TAG:-$MODEL-shot$SHOTS}"

if ! type module >/dev/null 2>&1; then
    for f in /opt/Modules/*/init/bash; do [ -r "$f" ] && . "$f" && break; done
fi
module load u22/python/3.12.4 u22/cuda/12.4
source "$REPO_DIR/slurm/activate_env.sh"
export HF_HOME="$C3_SCRATCH/hf"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export C3_GIT_COMMIT="$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
cd "$REPO_DIR"

OUT="artifacts/probe/results/grid_$TAG.json"
[ -e "$OUT" ] && { echo "[probe] FATAL: $OUT exists; results are append-only"; exit 1; }
echo "[probe] $TAG: $MODEL fp16, $SHOTS shots on $(hostname -s), commit $C3_GIT_COMMIT"
"$C3_PY" scripts/run_probe.py --model "$MODEL" --precision fp16 --device-map auto \
    --max-memory 0=10GiB,1=10GiB --shots "$SHOTS" --batch-size 4 --max-batch-tokens 3400 --tag "$TAG" ${C3_PROBE_ARGS:-}
echo "[probe] done: $OUT -- commit it"
