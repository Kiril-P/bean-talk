#!/bin/bash
#SBATCH --job-name=bt-libtorch-probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# Milestone M0: does LibTorch build and run on a SciTech compute node, and does a bean's
# gradient stay bit-identical alone vs in a chunk (test T5)? See tests/libtorch_probe/.
#
# Before submitting, unpack the CPU, cxx11-ABI LibTorch in your home directory once, on the
# login node (download only, nothing heavy):
#   cd ~ && wget https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.5.1%2Bcpu.zip
#   unzip libtorch-cxx11-abi-shared-with-deps-2.5.1+cpu.zip      # -> ~/libtorch
# Then, from the repo root:
#   mkdir -p results/runs && sbatch slurm/01_libtorch_probe.sbatch
# Another location: sbatch --export=ALL,LIBTORCH=/path/to/libtorch slurm/01_libtorch_probe.sbatch
# Record the version, URL and job id in env/README.md.

set -eu
source env/modules.sh
LIBTORCH="${LIBTORCH:-$HOME/libtorch}"
build="results/runs/libtorch-probe-build-${SLURM_JOB_ID:-local}"

echo "host $(hostname), job ${SLURM_JOB_ID:-local}, libtorch at $LIBTORCH"
cmake -S tests/libtorch_probe -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$LIBTORCH"
cmake --build "$build" -j "${SLURM_CPUS_PER_TASK:-4}"
OMP_NUM_THREADS=1 srun "$build/libtorch_probe"
