#!/bin/bash
#SBATCH --job-name=bt-weak-scaling
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --mem-per-cpu=2G
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# Weak scaling (docs/IMPLEMENTATION.md section 20.3): world.scale grows with the CPUs, so the
# beans per CPU stay the same (beans, trees and predators all grow with the scale). Ticks per
# day grow with the side of the map (about sqrt(scale)), so analysis/scaling.py --weak
# reports CPU-seconds per bean-tick (day) and per bean-tick-step (instinct).
#   CPUs = scale:  1 (1x1), 4 (1x4), 16 (1x16), 64 (4x16, 1 node), 100 (5x20, 2 nodes)
# (world.scale must be a square number, so the 2-node point is 100 rather than 128.)
# Instinct of 10 imitation steps and one day, grid sensing, ppo.train_chunk = 8. 2 GB per CPU:
# a rank's memory doesn't shrink with the rank count (dense logs over max_beans; job 42587
# ran out of memory at 900 MB per CPU), hence 5 ranks of 20 CPUs at scale 100. Needs build-mpi/ (slurm/04).
#   sbatch slurm/53_weak_scaling.sbatch
set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default
echo "hosts $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' '), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
ARGS=(--config data/default.ini --set parallel.sensing=grid --set run.days=1
      --set instinct.steps=10 --set output.comm_log_every=0 --set run.allow_unbalanced=true
      --set ppo.train_chunk=8)
run() {  # scale ranks threads nodes
    echo "run weak-s$1: scale $1, $2 ranks x $3 threads on $4 node(s)"
    OMP_NUM_THREADS=$3 srun --nodes="$4" --ntasks="$2" --cpus-per-task="$3" \
        build-mpi/bean_talk "${ARGS[@]}" --set world.scale="$1" --set run.name="weak-s$1"
}
run 1 1 1 1
run 4 1 4 1
run 16 1 16 1
run 64 4 16 1
run 100 5 20 2
