#!/bin/bash
# Every C1 table, figure and macro of the paper, from the committed result files alone.
#
#   bash scripts/regen_c1_paper.sh [scratch dir]      # default runs/c1_merged (git-ignored)
#
# published results + corrected rerun + whole-curse rerun -> merged root -> Holm summary
#   (+ the tail-knot runs of deviation 24, a sensitivity check beside them) -> paper/.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-runs/c1_merged}"
PY="${PY:-python3}"
[ ! -e "$OUT" ] || { echo "[regen] $OUT exists; remove it or name another directory" >&2; exit 1; }
"$PY" scripts/merge_c1_corrected.py --published artifacts/c1/published --rerun artifacts/c1/corrected \
    --curse artifacts/c1/corrected_curse/corrected --out "$OUT"
inputs=()       # the seven arms of the Holm families, in the order of prereg/analysis_commands.sh
for a in LladaBase DreamBase LladaInstructGsm LladaInstructMbpp DreamInstructGsm DreamInstructMbpp Mdlm; do
    inputs+=("$a=$OUT/c1/$a")
done
"$PY" scripts/summarize_c1.py --results "${inputs[@]}" --primary-arms uniform decoder:topk_conf:k4 \
    --out "$OUT/c1/summary"
"$PY" scripts/c1_paper_outputs.py --results "$OUT" --tail artifacts/c1/corrected_tail/corrected
# the model x text 2x2 (deviations 21, 25 and 27)
"$PY" scripts/c1_factorial_outputs.py --factorial artifacts/c1/c1_factorial_llada_fp16_v2.json \
    --tail artifacts/c1/c1_factorial_llada_fp16_tail_v1.json \
    --binned artifacts/c1/c1_binned_curse_llada_fp16_v1.json \
    --fine artifacts/c1/c1_factorial_llada_fp16_finebands_v1.json \
    --two-stage artifacts/c1/two_stage_error_llada_fp16_v1.json
# E1 by mask rate (deviations 22 and 27)
"$PY" scripts/c1_mask_rate_outputs.py --results artifacts/c1/mask_rate --shares artifacts/c1/mask_rate_share
