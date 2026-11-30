#!/bin/bash
#SBATCH --job-name=bt-first-night
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --partition=cpu
#SBATCH --array=1-10
#SBATCH --output=results/runs/%x-%A_%a.out
#
# Fixed-population comparison before and after one normal PPO night. Each task
# uses one map seed with 20 paired evaluation seeds, no predators or messages.
# Build with slurm/03_build_and_test.sbatch before submitting this array.

set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1

seed=$SLURM_ARRAY_TASK_ID
echo "host $(hostname), job ${SLURM_ARRAY_JOB_ID}_$seed, commit $(git rev-parse --short HEAD)"
if [ "$seed" -eq 1 ]; then
    srun build/first_night --positive-control
fi
srun build/first_night "$seed" > "results/runs/first-night-${SLURM_ARRAY_JOB_ID}-s$seed.csv"
