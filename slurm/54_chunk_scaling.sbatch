#!/bin/bash
#SBATCH --job-name=bt-chunk-scaling
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=00:45:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# The training-chunk optimisation: slurm/50's training sweep (scale 16, 783 beans, the
# instinct with 20 imitation steps) again with ppo.train_chunk = 8 instead of 32. A bean's
# result doesn't depend on its chunk (test T5), so the weights hash must match job 50's.
# With 32 beans a chunk there are only 25 chunks for up to 64 threads; with 8 there are 98.
# Then chunk sizes 1 .. 64 at 32 threads (the sensitivity of training to the chunk).
#   sbatch slurm/54_chunk_scaling.sbatch
set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default
echo "host $(hostname), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
ARGS=(--config data/default.ini --set parallel.sensing=grid --set run.days=1
      --set output.comm_log_every=0 --set run.allow_unbalanced=true
      --set world.scale=16 --set instinct.steps=20)
for t in 1 2 4 8 16 32 64; do
    echo "train, chunk 8, threads $t"
    OMP_NUM_THREADS=$t srun -n 1 -c 64 build-mpi/bean_talk "${ARGS[@]}" --set ppo.train_chunk=8 \
        --set run.name=chunk8-train-t$t
done
for ch in 1 4 16 64; do
    echo "train, chunk $ch, threads 32"
    OMP_NUM_THREADS=32 srun -n 1 -c 64 build-mpi/bean_talk "${ARGS[@]}" --set ppo.train_chunk=$ch \
        --set run.name=chunk$ch-train-t32
done
