#!/bin/bash
#SBATCH --job-name=bt-natural-maps
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --output=results/runs/%x-%A_%a.out
set -euo pipefail
: "${STUDY_ROOT:?}" "${STUDY_REV:?}"
test "$(git rev-parse HEAD)" = "$STUDY_REV"
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stage=$1
workers=$(python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["revision"]==sys.argv[2] and r["workers"] in (4,8);print(r["workers"])' "$STUDY_ROOT/pilot/worker-benchmark.json" "$STUDY_REV")
export workers stage
case "$stage" in
pilot) export first=201 maps=8 nights=30 trials=5 lanes=2 ;;
full) export first=301 maps=30 nights=100 trials=10 lanes=4 ;;
*) exit 2 ;;
esac
srun --cpu-bind=cores --kill-on-bad-exit=1 bash -eu -c '
    if [[ "$stage" == pilot ]]; then lane=$SLURM_PROCID; else lane=$SLURM_ARRAY_TASK_ID; fi
    for ((seed=first+lane;seed<first+maps;seed+=lanes)); do
        python3 analysis/run_natural.py map "$STUDY_ROOT/$stage" "$seed" "$nights" --workers "$workers" --trials "$trials"
    done
'
if [[ "$stage" == pilot ]]; then
    srun --ntasks=1 --cpus-per-task=2 python3 analysis/check_natural.py study "$STUDY_ROOT/pilot" \
        --first-seed 201 --maps 8 --expected-nights 30 --expected-trials 5 --expected-revision "$STUDY_REV" --out "$STUDY_ROOT/pilot-summary"
fi
