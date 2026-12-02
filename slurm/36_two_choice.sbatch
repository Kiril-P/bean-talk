#!/bin/bash
#SBATCH --job-name=bt-two-choice
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=results/runs/%x-%j.out
set -e
source /cvmfs/software.eessi.io/versions/2023.06/init/bash
module load PyTorch/2.1.2-foss-2023a
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
srun --kill-on-bad-exit=1 bash -eu -c '
    args=()
    if [[ "$SLURM_PROCID" == 1 ]]; then args=(--learning-rate 0.003 --discount 0); fi
    python3 analysis/communication_control.py "results/runs/two-choice-$SLURM_JOB_ID-$SLURM_PROCID" "${args[@]}"
'
