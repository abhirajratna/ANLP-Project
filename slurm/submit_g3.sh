#!/bin/bash
# The G3 fitting runs on Ada (deviation 28): OSDT schedules and block-decoded traces on the
# official train splits.  Submits and returns; run one stage, look at it, then the next.
#
#   bash slurm/submit_g3.sh osdt             # OSDT schedules; also writes the train task files
#   bash slurm/submit_g3.sh osdt5            # the next four problems' schedules (deviation 32)
#   bash slurm/submit_g3.sh pilot            # 20 documents per arm, to compare with decode()
#   bash slurm/submit_g3.sh collect          # LLaDA then Dream, GSM8K train (1,500) + MBPP train
#   bash slurm/submit_g3.sh test             # split == 0 of the test sets, for deviation 28's check
#   bash slurm/submit_g3.sh dev <tag> <grid> <C3b calibrator> [limit]   # LLaDA, development problems;
#                                            # two calibrators as 'plain.json;strict.json'
#   bash slurm/submit_g3.sh fit              # C3a, and C3b with those features (after features)
#   bash slurm/submit_g3.sh knobs            # speeds of every decoder's settings, 50 train problems (after fit, strictfit, osdt)
#   C3_MODELS=<m> C3_TASKS=<t> bash slurm/submit_g3.sh knobs prereg/g3_knobs_<name>.json   # more settings for that cell (deviation 37),
#                                            # for pick_knobs.py --extend
#   C3_MODELS=<m> C3_TASKS=<t> bash slurm/submit_g3.sh osdtspeeds   # speeds of the other four OSDT schedules (deviation 32 (b)), 4 jobs per cell
#   C3_ADJ=2 bash slurm/submit_g3.sh adjbudget   # budgets for the chosen neighbour cost, if it is above 0; then
#                                            # C3_ADJ=2 for transfer as well
#   C3_VERSION=c3b_cut bash slurm/submit_g3.sh cutbudget   # conformal cutoffs, if the choice is c3b_cut or c3b_cut_strict
#                                            # (deviation 35); then C3_VERSION for transfer as well
#   bash slurm/submit_g3.sh transfer         # do the conformal budgets hold on split 0? (after fit)
#   bash slurm/submit_g3.sh sweep            # the full test sets, once; every input committed, the grids as
#                                            # prereg/g3_grid_<model>_<test task>.json (last step: add_published.py).
#                                            # An account may have 20 jobs, so one model each: C3_MODELS=<m>.  Or some
#                                            # parts of one cell, C3_PARTS=0-3, and the others elsewhere, from the same
#                                            # commit with the same C3_SHARDS; then put the files of all in one directory
#   C3_TASKS=gsm8k bash slurm/submit_g3.sh extra <model> <grid>   # deviation 33's one more setting
#   bash slurm/submit_g3.sh score            # once, after every cell: speeds, then scores and the main test; CPU only
#   bash slurm/submit_g3.sh merge <run>
#   bash slurm/submit_g3.sh features         # which features C3b uses (after merge)
#   bash slurm/submit_g3.sh safelabel        # deviation 34: C3b's label against a stricter one (after features); CPU only
#   bash slurm/submit_g3.sh strictfit        # deviation 35: C3b fitted with the stricter label (after fit); CPU only
#   DRY_RUN=1 bash slurm/submit_g3.sh collect          # print the sbatch lines only
#   C3_MODELS=llada-8b-instruct C3_TASKS=mbpp bash slurm/submit_g3.sh test
#
# Every submission is appended to logs/g3_jobs.txt.  fp16 over two 2080 Ti, as in C1.
# Traces: teacher-forced, blocks of 32, k = 2, 4, 8, decoder states only.  Fit them with
#   scripts/fit_c3b_calibrator.py --active-block-only (refused without it).
set -euo pipefail
USER="${USER:-$(id -un)}"
cd "${C3_REPO:-/home2/$USER/c3}"
mkdir -p logs
# sbatch exports this environment, so a leftover setting would change a run silently.
unset C3_LIMIT C3_NUM_SHARDS C3_PRESET C3_REPEAT C3_DOCS C3_BATCH_SIZE C3_MODEL_PATH C3_MODEL_REMOTE \
    C3_CONFIGS C3_CALIBRATOR C3_OSDT_SCHEDULE C3_PROMPT C3_FEWSHOT C3_MERGE_ARGS C3_CORPUS \
    C3_EXTRA_ARGS
ADJ="${C3_ADJ:+,C3_ADJ=$C3_ADJ}${C3_VERSION:+,C3_VERSION=$C3_VERSION}"   # only adjbudget, cutbudget and transfer read them
LOG="${C3_JOBS_LOG:-logs/g3_jobs.txt}"
PERSIST="${C3_PERSIST:-/home2/$USER/c3-runs}"
T="$PERSIST/corpus/tasks"
MODELS="${C3_MODELS:-llada-8b-instruct dream-7b-instruct}"
TASKS="${C3_TASKS:-gsm8k mbpp}"
COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
FP16="C3_PRECISION=fp16,C3_DEVICE_MAP=auto,C3_MAX_MEMORY=0=9GiB;1=9GiB"
BLOCK="--block-length 32 --no-uniform --no-uniform-matched --on-nonfinite skip --max-doc-tokens 1024"

submit() {   # submit <run> <sbatch args...>
    local run=$1 id; shift
    set -- --account=research --exclude=gnode066,gnode069,gnode076 "$@"
    if [ -n "${DRY_RUN:-}" ]; then echo "DRY_RUN sbatch $*"; return 0; fi
    id=$(sbatch --parsable "$@")
    printf '%s\tjob=%s\trun=%s\tcommit=%s\tsbatch %s\n' "$(date -Is)" "$id" "$run" "$COMMIT" "$*" >> "$LOG"
    echo "[g3] $run -> job $id"
}

trace() {   # trace <run> <model> <task> [limit]
    local run=$1 model=$2 task=$3 limit=${4:-} extra="" file
    case "$task" in
        gsm8k-train) file="$T/$task.jsonl"; extra=" --doc-ids artifacts/c3/g3_fit_docs_gsm8k-train.json" ;;
        *-train) file="$T/$task.jsonl" ;;
        *) file="$T/${task}_test.jsonl"; extra=" --doc-ids artifacts/c3/g3_split0_docs_$task.json" ;;
    esac
    if [ -z "${DRY_RUN:-}" ] && [ ! -s "$file" ]; then
        echo "[g3] FATAL: $file is missing (the osdt stage writes the train files)"; exit 1
    fi
    submit "$run" --gres=gpu:2 --cpus-per-task=11 --mem=32000M --job-name="c3-$run" \
        --export="ALL,C3_RUN=$run,C3_MODEL=$model,C3_TASK=$task${limit:+,C3_LIMIT=$limit},$FP16,C3_EXTRA_ARGS=$BLOCK --merge-as none --task-jsonl $file$extra" \
        slurm/collect_traces.sbatch
}

need() {   # every file exists and is committed as it is: the sweep must be reproducible from its commit
    local f
    for f in "$@"; do
        [ -s "$f" ] || { echo "[g3] FATAL: $f is missing" >&2; exit 1; }
        git ls-files --error-unmatch "$f" >/dev/null 2>&1 && git diff --quiet HEAD -- "$f" \
            || { echo "[g3] FATAL: $f is not committed" >&2; exit 1; }
    done
}

all_or_none() {   # a dry run first: one missing file must not leave half of the jobs submitted
    [ -n "${DRY_RUN:-}" ] || DRY_RUN=1 bash slurm/submit_g3.sh "$@" > /dev/null
}

inputs() {   # inputs <model> <train task>: sets CALS and OSDT, the frozen inputs of knobs and sweep
    local c3a="artifacts/c3/g3_$1_fp16_c3a-$2.json" c3b="artifacts/c3/g3_$1_fp16_c3b-$2.json"
    local strict="artifacts/c3/g3_$1_fp16_c3bstrict-$2.json"     # in the sweep too: its grid names the knob run's files
    OSDT="artifacts/c3/g3_osdt_$1_$2.json" CALS="$c3a;$c3b;$strict"
    need "$c3a" "$c3b" "$strict" "$OSDT"
}

sweep() {   # sweep <model> <task> <grid> <tag>
    # GSM8K in 8 parts: one model is about 180 hours of decoding there, and a job is requeued after 48.
    local model=$1 task=$2 grid=$3 tag=$4 fit="$2-train" shards=4
    [ "$task" != gsm8k ] || shards=8
    shards="${C3_SHARDS:-$shards}"
    [ "$task" != humaneval ] || fit=mbpp-train            # it has no train split (deviation 28)
    inputs "$model" "$fit"; need "$grid"
    submit "$tag" --array="${C3_PARTS:-0-$((shards - 1))}" --job-name="c3-$tag" \
        --export="ALL,C3_MODEL=$model,C3_TASK=$task,C3_HALF=all,C3_TAG=$tag,C3_NUM_SHARDS=$shards,C3_CONFIGS=$grid,C3_CALIBRATOR=$CALS,C3_OSDT_SCHEDULE=$OSDT" \
        slurm/t12.sbatch
}

case "${1:-}" in
osdt|osdt5)
    n=1; [ "$1" = osdt5 ] && n=5
    for m in $MODELS; do for t in $TASKS; do t="$t-train";
        submit "g3-$1-$m-$t" --job-name="c3-osdt-$t" \
            --export="ALL,C3_MODEL=$m,C3_TASK=$t,C3_HALF=fit,C3_LIMIT=$n,C3_TAG=g3-$1-$m-$t,C3_PROFILE_OSDT=$PERSIST/t12/osdt_${m}_$t.json" \
            slurm/t12.sbatch
    done; done
    ;;
pilot)
    for m in $MODELS; do for t in $TASKS; do t="$t-train"; trace "g3pilot-$m-$t" "$m" "$t" 20; done; done
    ;;
collect)
    for m in $MODELS; do for t in $TASKS; do t="$t-train"; trace "g3-$m-$t" "$m" "$t"; done; done
    ;;
test)
    for m in $MODELS; do for t in $TASKS; do trace "g3test-$m-$t-split0" "$m" "$t"; done; done
    ;;
dev)    # deviation 32, step 2: first prereg/g3_dev_speed.json with limit 50, then scripts/c3b_dev.py
    TAG="${2:?usage: submit_g3.sh dev <tag> <grid> <calibrator> [limit]}"
    GRID="${3:?grid}" CAL="${4:?calibrator}" LIMIT="${5:-}" SHARDS=2
    IFS=';' read -ra FILES <<< "$GRID;$CAL"
    for f in "${FILES[@]}"; do [ -s "$f" ] || { echo "[g3] FATAL: $f is missing"; exit 1; }; done
    [ -z "$LIMIT" ] || SHARDS=1
    submit "$TAG" --array="0-$((SHARDS - 1))" --job-name="c3-$TAG" \
        --export="ALL,C3_MODEL=llada-8b-instruct,C3_TASK=gsm8k-train,C3_HALF=fit,C3_TAG=$TAG,C3_NUM_SHARDS=$SHARDS,C3_CONFIGS=$GRID,C3_CALIBRATOR=$CAL${LIMIT:+,C3_LIMIT=$LIMIT},C3_EXTRA_ARGS=--doc-ids artifacts/c3/g3_dev_docs_gsm8k-train.json" \
        slurm/t12.sbatch
    ;;
features|fit|safelabel|strictfit|adjbudget|cutbudget)   # deviation 32, step 1, then the fits it decides, and budgets for a neighbour cost, on the merged train traces; CPU only
    for m in $MODELS; do for t in $TASKS; do t="$t-train"; run="g3-$m-$t"
        submit "$1:$run" --job-name="c3-$1-$m-$t" \
            --export="ALL,C3_STEP=$1,C3_RUN=$run,C3_MODEL=$m,C3_TASK=$t$ADJ" slurm/c3b_features.sbatch
    done; done
    ;;
transfer)   # LLaDA's split-0 test traces are C1's block-decoded runs, Dream's are the test stage's
    for m in $MODELS; do for t in $TASKS; do
        case "$m-$t" in
            llada-8b-instruct-gsm8k) run=c1b-llada-instruct-gsm8k ;;
            llada-8b-instruct-mbpp) run=c1b-llada-instruct-mbpp-fit ;;
            *) run="g3test-$m-$t-split0" ;;
        esac
        submit "transfer:$m-$t" --job-name="c3-transfer-$m-$t" \
            --export="ALL,C3_STEP=transfer,C3_RUN=$run,C3_MODEL=$m,C3_TASK=$t$ADJ" slurm/c3b_features.sbatch
    done; done
    ;;
knobs)
    all_or_none "$@"
    GRID="${2:-prereg/g3_knobs.json}" MORE=""; need "$GRID"
    [ "$GRID" = prereg/g3_knobs.json ] || { MORE="$(basename "$GRID" .json)"; MORE="-${MORE#g3_knobs_}"; }
    for m in $MODELS; do for t in $TASKS; do t="$t-train"; inputs "$m" "$t"; extra=""
        [ "$t" != gsm8k-train ] || extra=",C3_EXTRA_ARGS=--doc-ids artifacts/c3/g3_dev_docs_gsm8k-train.json"
        submit "g3knobs-$m-$t$MORE" --job-name="c3-knobs-$m-$t$MORE" \
            --export="ALL,C3_MODEL=$m,C3_TASK=$t,C3_HALF=fit,C3_LIMIT=50,C3_TAG=g3knobs-$m-$t$MORE,C3_CONFIGS=$GRID,C3_CALIBRATOR=$CALS,C3_OSDT_SCHEDULE=$OSDT$extra" \
            slurm/t12.sbatch
    done; done
    ;;
osdtspeeds)   # the tag is not g3knobs-: these speeds set no knob
    all_or_none osdtspeeds
    GRID=prereg/g3_knobs_osdt.json; need "$GRID"
    for m in $MODELS; do for t in $TASKS; do t="$t-train"; extra=""
        [ "$t" != gsm8k-train ] || extra=",C3_EXTRA_ARGS=--doc-ids artifacts/c3/g3_dev_docs_gsm8k-train.json"
        for n in 2 3 4 5; do
            OSDT="artifacts/c3/g3_osdt_${m}_${t}_p$n.json"; need "$OSDT"
            submit "g3osdt-$m-$t-p$n" --job-name="c3-osdt-$m-$t-p$n" \
                --export="ALL,C3_MODEL=$m,C3_TASK=$t,C3_HALF=fit,C3_LIMIT=50,C3_TAG=g3osdt-$m-$t-p$n,C3_CONFIGS=$GRID,C3_OSDT_SCHEDULE=$OSDT$extra" \
                slurm/t12.sbatch
        done
    done; done
    ;;
sweep)      # deviations 28, 33 and 38; grids from pick_knobs.py, add_crc_budgets.py and, one per test task, add_published.py
    all_or_none sweep
    TASKS="${C3_TASKS:-gsm8k mbpp humaneval}"
    if [ -n "${C3_PARTS:-}" ]; then case "$MODELS $TASKS" in
        *" "*" "*) echo "[g3] FATAL: C3_PARTS is for one cell: set C3_MODELS and C3_TASKS" >&2; exit 1 ;;
    esac; fi
    for m in $MODELS; do for t in $TASKS; do
        grid="prereg/g3_grid_${m}_$t.json"; need "$grid"
        grep -q '"published": {' "$grid" || { echo "[g3] FATAL: $grid lacks the published settings (add_published.py)" >&2; exit 1; }
        sweep "$m" "$t" "$grid" "g3-sweep-$m-$t"
    done; done
    ;;
extra)      # only if g3_main_test.py --speeds shows a miss; the grid is its --extra-grid
    m="${2:?usage: C3_TASKS=<task> submit_g3.sh extra <model> <grid>}" GRID="${3:?grid}"
    case "$TASKS" in *" "*) echo "[g3] FATAL: set C3_TASKS to the one task of $GRID"; exit 1 ;; esac
    sweep "$m" "$TASKS" "$GRID" "g3-extra-$m-$TASKS"
    ;;
score)      # scripts/g3_score.py reads every speed before it scores anything; a missing cell: run it by hand, --without
    for m in llada-8b-instruct dream-7b-instruct; do for t in gsm8k mbpp humaneval; do need "prereg/g3_grid_${m}_$t.json"; done; done
    submit "g3-score" slurm/score_g3.sbatch
    ;;
merge)
    RUN="${2:?usage: submit_g3.sh merge <run>}"
    submit "merge:$RUN" --job-name="c3-merge-$RUN" --export="ALL,C3_RUN=$RUN,C3_GPUS=2" \
        slurm/merge_validate.sbatch
    ;;
*)
    sed -n '2,38p' "$0"
    exit 2
    ;;
esac
