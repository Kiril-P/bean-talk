#!/bin/bash
#SBATCH --job-name=bt-talk-teamwork
#SBATCH --nodes=1
#SBATCH --ntasks=30
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# Does talking help a colony survive predators, and does it once the reward is mostly the
# colony's? A 2x2 design, 120 maps per cell, with the many-maps layer (as 52_maps_talk):
#   talk     x  reward.teamwork_weight 0.5 (default)
#   no talk  x  reward.teamwork_weight 0.5
#   talk     x  reward.teamwork_weight 0.9 (an experiment value, IMPLEMENTATION.md section 21)
#   no talk  x  reward.teamwork_weight 0.9
# Each srun step is 30 maps (parallel.maps = 30, map g uses seed run.seed + g), one rank of
# 4 OpenMP threads each, 120 CPUs on one node. Four seed batches (1-30, 31-60, 61-90, 91-120)
# per cell, interleaved so a partial job still has balanced cells. Same world as 52:
# 100 days, 3 predators (balance.trees_per_predator = 12), training on, grid sensing,
# comm.csv every tick. Compare with analysis/paired.py (map = pair, same seed in both arms).
# Needs build-mpi/ from slurm/04_build_mpi.sbatch. From the repo root:
#   sbatch slurm/56_talk_teamwork.sbatch
set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=4
echo "host $(hostname), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
ARGS=(--set run.days=100 --set balance.trees_per_predator=12 --set output.comm_log_every=1
      --set parallel.maps=30 --set parallel.sensing=grid)
for seed in 1 31 61 91; do
    for w in 05 09; do
        W=(--set reward.teamwork_weight=0.${w#0})
        echo "== seeds ${seed}-$((seed + 29)), teamwork 0.${w#0}, $(date +%T)"
        srun build-mpi/bean_talk --config data/default.ini "${ARGS[@]}" "${W[@]}" \
            --set run.seed=$seed --set run.name=tw${w}-talk
        srun build-mpi/bean_talk --config data/default.ini --config data/exp/a_no_comm.ini \
            "${ARGS[@]}" "${W[@]}" --set run.seed=$seed --set run.name=tw${w}-notalk
    done
done
echo "done $(date +%T)"
