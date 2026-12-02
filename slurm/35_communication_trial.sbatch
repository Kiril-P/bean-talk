#!/bin/bash
#SBATCH --job-name=bt-comm-trial
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --array=0-1
#SBATCH --time=01:00:00
#SBATCH --output=results/runs/%x-%A_%a.out
set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1
export STUDY_OUTPUT="results/runs/communication-${SLURM_ARRAY_JOB_ID}"
mkdir -p "$STUDY_OUTPUT"
# Accept optional config overrides as separate sbatch script arguments, e.g.
# sbatch slurm/35_communication_trial.sbatch ppo.learning_rate=0.003 ppo.discount=0
git rev-parse HEAD > "$STUDY_OUTPUT/revision-$SLURM_ARRAY_TASK_ID.txt"
printf '%s\n' "$@" > "$STUDY_OUTPUT/overrides-$SLURM_ARRAY_TASK_ID.txt"
srun --kill-on-bad-exit=1 bash -eu -c '
    seed=$((1 + SLURM_ARRAY_TASK_ID * SLURM_NTASKS + SLURM_PROCID))
    build/communication_trial "$seed" 10 30 "$@" > "$STUDY_OUTPUT/map-$seed.csv" 2> "$STUDY_OUTPUT/map-$seed.log"
' study-rank "$@"
