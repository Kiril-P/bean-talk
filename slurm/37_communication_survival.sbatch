#!/bin/bash
#SBATCH --job-name=bt-comm-survival
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=30
#SBATCH --cpus-per-task=1
#SBATCH --array=0-2
#SBATCH --time=01:30:00
#SBATCH --output=results/runs/%x-%A_%a.out
set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1
export STUDY_OUTPUT="results/runs/survival-${SLURM_ARRAY_JOB_ID}"
mkdir -p "$STUDY_OUTPUT"
# Thirty fresh maps, three channel conditions, training and reproduction throughout.
srun --kill-on-bad-exit=1 bash -eu -c '
    channels=(none silence scramble)
    seed=$((101 + (SLURM_ARRAY_TASK_ID * SLURM_NTASKS + SLURM_PROCID) / 3))
    channel=${channels[SLURM_PROCID % 3]}
    build/bean_talk --config data/default.ini --out "$STUDY_OUTPUT" \
            --set "run.seed=$seed" --set "run.name=channel-$channel" --set run.days=100 \
            --set balance.trees_per_predator=12 --set "comm.ablation=$channel" \
            --set output.comm_log_every=0
'
