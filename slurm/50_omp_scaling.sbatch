#!/bin/bash
#SBATCH --job-name=bt-omp-scaling
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=01:30:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# OpenMP strong scaling (docs/IMPLEMENTATION.md section 20.3): one rank, 1 .. 64 threads
# (64 CPUs = 32 cores x 2 hardware threads, our share of a node). Two fixed workloads:
#   train  world scale 16 (783 starting beans, 103 ticks a day): the starting instinct,
#          20 imitation steps for every bean. It is the same chunked LibTorch training as
#          the nights (97% of a normal run), and it needs no fed beans.
#   day    world scale 256 (12,538 beans, 1,393 predators, 410 ticks): one day of sensing,
#          forward passes, moves, catches and predators (instinct off, so nothing trains).
# Plus one day at scale 256 on 64 threads with naive sensing: the cell-grid optimisation.
# Every thread count must give the same weights hash. Needs build-mpi/ (slurm/04).
#   sbatch slurm/50_omp_scaling.sbatch
set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default
echo "host $(hostname), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
COMMON=(--config data/default.ini --set parallel.sensing=grid --set run.days=1
        --set output.comm_log_every=0 --set run.allow_unbalanced=true)
TRAIN=(--set world.scale=16 --set instinct.steps=20)
DAY=(--set world.scale=256 --set instinct.days=0)
for t in 1 2 4 8 16 32 64; do
    echo "train, threads $t"
    OMP_NUM_THREADS=$t srun -n 1 -c 64 build-mpi/bean_talk "${COMMON[@]}" "${TRAIN[@]}" \
        --set run.name=omp-train-t$t
done
for t in 1 2 4 8 16 32 64; do
    echo "day, threads $t"
    OMP_NUM_THREADS=$t srun -n 1 -c 64 build-mpi/bean_talk "${COMMON[@]}" "${DAY[@]}" \
        --set run.name=omp-day-t$t
done
echo "day, threads 64, naive sensing"
OMP_NUM_THREADS=64 srun -n 1 -c 64 build-mpi/bean_talk "${COMMON[@]}" "${DAY[@]}" \
    --set parallel.sensing=naive --set run.name=omp-day-t64-naive
