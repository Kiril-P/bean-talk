#!/bin/bash
#SBATCH --job-name=bt-build-mpi
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --time=00:45:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# Build bean_talk with LibTorch, OpenMP and MPI on a compute node (with -march=native), run
# every ctest, then the determinism test across ranks and threads (tests/t2_determinism.sh:
# T2a/c/d, T3 and the many-maps layer). The binary is left in build-mpi/ for the HPC jobs
# (slurm/5x). From the repo root:
#   sbatch slurm/04_build_mpi.sbatch

set -eu
source env/modules.sh
LIBTORCH="${LIBTORCH:-$HOME/libtorch}"
export ATEN_CPU_CAPABILITY=default  # required by the trainer (test T5)

echo "host $(hostname), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
cmake -S . -B build-mpi -DCMAKE_BUILD_TYPE=Release -DBT_TORCH=ON -DBT_OPENMP=ON -DBT_MPI=ON \
      -DBT_NATIVE=ON -DCMAKE_PREFIX_PATH="$LIBTORCH"
cmake --build build-mpi -j 16
ctest --test-dir build-mpi --output-on-failure -j 8
bash tests/t2_determinism.sh build-mpi/bean_talk
