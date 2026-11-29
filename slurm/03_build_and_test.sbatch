#!/bin/bash
#SBATCH --job-name=bt-build-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# Build bean_talk with LibTorch and OpenMP on a compute node and run every test (T1, T4,
# T5, T6, T7, ...) there, so the tests pass on the CPUs the runs use.
# Needs LibTorch in ~/libtorch (see slurm/01_libtorch_probe.sbatch). From the repo root:
#   mkdir -p results/runs && sbatch slurm/03_build_and_test.sbatch
# The binary is left in build/ for the run scripts (1x, 2x, 3x).

set -eu
source env/modules.sh
LIBTORCH="${LIBTORCH:-$HOME/libtorch}"
export ATEN_CPU_CAPABILITY=default  # required by the trainer (test T5)

echo "host $(hostname), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBT_TORCH=ON -DBT_OPENMP=ON \
      -DCMAKE_PREFIX_PATH="$LIBTORCH"
cmake --build build -j "${SLURM_CPUS_PER_TASK:-8}"
srun ctest --test-dir build --output-on-failure -j 4
