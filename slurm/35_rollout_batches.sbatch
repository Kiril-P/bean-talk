#!/bin/bash
#SBATCH --job-name=bt-rollout-batches
#SBATCH --nodes=1
#SBATCH --ntasks=5
#SBATCH --cpus-per-task=2
#SBATCH --time=00:25:00
#SBATCH --partition=cpu
#SBATCH --array=1-2
#SBATCH --output=results/runs/%x-%A_%a.out
#
# Compare one or five fresh days of experience at the same update cadence.
# Each allocation runs five independent map seeds in a single Slurm step.
set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1

first=$(( 5 * (SLURM_ARRAY_TASK_ID - 1) + 1 ))
last=$(( first + 4 ))
echo "host $(hostname), job ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID, commit $(git rev-parse HEAD), seeds $first-$last"
srun --ntasks=5 --cpus-per-task=2 --cpu-bind=cores bash -c '
    set -eu
    seed=$(( $1 + SLURM_PROCID ))
    stem="results/runs/rollout-batches-${SLURM_ARRAY_JOB_ID}-s$seed"
    exec build/first_night --compare-batches "$seed" > "$stem.csv" 2> "$stem.out"
' bash "$first"
