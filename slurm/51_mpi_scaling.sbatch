#!/bin/bash
#SBATCH --job-name=bt-mpi-scaling
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# MPI by bean (docs/IMPLEMENTATION.md section 20.4), hybrid with OpenMP: strong scaling on
# one fixed world, 16 .. 128 cores over 2 nodes (128 cores is our per-user limit on
# SciTech). World scale 64 (512 x 512 map, 2,090 trees, 3,135 starting beans, up to 10,450,
# 348 predators, 205 ticks a day), grid sensing, training on. Each run is the starting
# instinct (instinct.steps = 10 for every starting bean) and 2 days with their nights.
#   ranks x threads:  1x16, 2x16, 4x16 (1 node), 8x16 (2 nodes), and 1x64 vs 4x16 on one
#   node (threads against ranks at the same core count).
# Every run must end with the same weights hash. From the repo root:
#   sbatch slurm/51_mpi_scaling.sbatch
set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_PROC_BIND=close OMP_PLACES=cores
echo "hosts $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' '), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
ARGS=(--config data/default.ini --set world.scale=64 --set parallel.sensing=grid
      --set run.days=2 --set instinct.steps=10 --set output.comm_log_every=0
      --set run.allow_unbalanced=true)
run() {  # name ranks threads nodes
    echo "run $1: $2 ranks x $3 threads on $4 node(s)"
    OMP_NUM_THREADS=$3 srun --nodes="$4" --ntasks="$2" --cpus-per-task="$3" \
        build-mpi/bean_talk "${ARGS[@]}" --set run.name="$1"
}
run mpi-r1-t16 1 16 1
run mpi-r2-t16 2 16 1
run mpi-r4-t16 4 16 1
run mpi-r8-t16 8 16 2
run mpi-r1-t64 1 64 1
