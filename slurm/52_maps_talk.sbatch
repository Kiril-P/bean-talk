#!/bin/bash
#SBATCH --job-name=bt-maps-talk
#SBATCH --nodes=1
#SBATCH --ntasks=30
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# The research question at scale with the many-maps layer: one MPI job runs 30 maps at once
# (parallel.maps = 30, map g uses seed 1 + g), each map one rank with 4 OpenMP threads.
# Talking colonies, then the same 30 maps with comm.beans_talk = false (experiment A,
# data/exp/a_no_comm.ini). 100 days, 3 predators (balance.trees_per_predator = 12: with the
# default 6 every colony dies within about 10 days), training on, comm.csv every tick for
# analysis/comm.py. Compare with analysis/paired.py (map = pair).
# Needs build-mpi/ from slurm/04_build_mpi.sbatch. From the repo root:
#   sbatch slurm/52_maps_talk.sbatch
set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores
echo "host $(hostname), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
ARGS=(--set run.days=100 --set balance.trees_per_predator=12 --set output.comm_log_every=1
      --set parallel.maps=30 --set parallel.sensing=grid)
srun build-mpi/bean_talk --config data/default.ini "${ARGS[@]}" --set run.name=maps-talk
srun build-mpi/bean_talk --config data/default.ini --config data/exp/a_no_comm.ini "${ARGS[@]}" \
    --set run.name=maps-notalk
