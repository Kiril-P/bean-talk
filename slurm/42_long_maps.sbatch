#!/bin/bash
#SBATCH --job-name=bt-long-pair
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=1-12:00:00
#SBATCH --output=results/runs/%x-%A_%a.out
set -euo pipefail
: "${STUDY_ROOT:?}" "${STUDY_REV:?}"
test "$(git rev-parse HEAD)" = "$STUDY_REV"
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for ((seed=401+SLURM_ARRAY_TASK_ID; seed<=430; seed+=4)); do
    srun python3 analysis/run_long.py --binary build/natural_study --out "$STUDY_ROOT/full" \
        --map "$seed" --nights 300 --workers 1 --trials 10
done
