#!/bin/bash
#SBATCH --job-name=bt-determinism
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --time=01:30:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# T2/T3 and the many-maps check alone (tests/t2_determinism.sh) on the binary that
# slurm/04_build_mpi.sbatch left in build-mpi/. From the repo root:
#   sbatch slurm/05_determinism.sbatch
set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default
echo "host $(hostname), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
bash tests/t2_determinism.sh build-mpi/bean_talk
