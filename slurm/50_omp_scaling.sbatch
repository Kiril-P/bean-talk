#!/bin/bash
#SBATCH --job-name=bt-omp-scaling
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=02:00:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# OpenMP strong scaling (docs/IMPLEMENTATION.md section 20.3): one rank, one fixed world,
# 1 .. 64 threads. World scale 16 (256 x 256 map, 522 trees, 783 starting beans, 87
# predators, 103 ticks a day), grid sensing, training on. Each run is the starting instinct
# (instinct.steps = 40 imitation steps for every starting bean: the same chunked training
# as the nights) and 2 days with their nights. Phase times are in each run's timings.csv
# and the instinct's in run.json. One extra run at 64 threads with naive sensing measures
# the cell-grid optimisation. Every run must end with the same weights hash.
# Needs build-mpi/ from slurm/04_build_mpi.sbatch. From the repo root:
#   sbatch slurm/50_omp_scaling.sbatch
set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_PROC_BIND=close OMP_PLACES=cores
echo "host $(hostname), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
ARGS=(--config data/default.ini --set world.scale=16 --set parallel.sensing=grid
      --set run.days=2 --set instinct.steps=40 --set output.comm_log_every=0
      --set run.allow_unbalanced=true)
for t in 1 2 4 8 16 32 64; do
    echo "threads $t"
    OMP_NUM_THREADS=$t srun -n 1 -c 64 build-mpi/bean_talk "${ARGS[@]}" --set run.name=omp-t$t
done
echo "threads 64, naive sensing"
OMP_NUM_THREADS=64 srun -n 1 -c 64 build-mpi/bean_talk "${ARGS[@]}" \
    --set parallel.sensing=naive --set run.name=omp-t64-naive
