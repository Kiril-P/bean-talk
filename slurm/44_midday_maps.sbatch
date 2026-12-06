#!/bin/bash
#SBATCH --job-name=bt-midday-study
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=20G
#SBATCH --time=1-12:00:00
#SBATCH --output=results/runs/%x-%j.out
set -euo pipefail
: "${STUDY_ROOT:?}" "${STUDY_REV:?}"
test "$(git rev-parse HEAD)" = "$STUDY_REV"
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun --kill-on-bad-exit=1 --cpu-bind=cores bash -eu -c '
    for ((seed=501+SLURM_PROCID; seed<=530; seed+=SLURM_NTASKS)); do
        python3 analysis/run_midday.py --binary build/natural_study --out "$STUDY_ROOT/full" \
            --map "$seed" --nights 300 --workers 1 --trials 10
    done
'
srun --ntasks=1 --cpus-per-task=1 python3 analysis/check_midday.py study "$STUDY_ROOT/full" \
    --first-seed 501 --maps 30 --expected-nights 300 --expected-trials 10 \
    --expected-revision "$STUDY_REV" --out "$STUDY_ROOT/summary"
