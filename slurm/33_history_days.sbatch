#!/bin/bash
#SBATCH --job-name=bt-history
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:30:00
#SBATCH --partition=cpu
#SBATCH --array=0-11
#SBATCH --output=results/runs/%x-%A_%a.out
#
# Does PPO learn when each bean trains on its own last N days instead of today only
# (ppo.history_days, IMPLEMENTATION.md section 18, a test switch; default 1)? And does
# talking then help? 100 days, 1 core per run, 2 seeds per setting. The frozen controls
# (ppo.epochs = 0) are already in results/learning-29nov (learn-nopred-frozen, crit-frozen):
# history_days doesn't change them.
#   nopred-h5          no predators, 5 days
#   nopred-h10         no predators, 10 days
#   nopred-lr1e-4      no predators, today only, ppo.learning_rate = 0.0001 (smaller steps)
#   pred3-h5           3 predators (balance.trees_per_predator = 12), 5 days
#   pred3-h5-notalk    the same with comm.beans_talk = false (data/exp/a_no_comm.ini)
#   pred3-h5-food      the same as pred3-h5 with ranking.method = food
# Learning: beats frozen. Communication: pred3-h5 beats pred3-h5-notalk.
# Summarise with:  python3 analysis/learning.py results/runs/hist-*
# Needs the binary from slurm/03_build_and_test.sbatch. From the repo root:
#   sbatch slurm/33_history_days.sbatch

set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1

i=${SLURM_ARRAY_TASK_ID:-0}
seed=$(( i % 2 + 1 ))
v=$(( i / 2 ))

base=(--config data/default.ini)
nopred=(--set predators.start_count=0 --set run.allow_unbalanced=true)
pred=(--set balance.trees_per_predator=12)
case $v in
  0) name=nopred-h5;       args=("${base[@]}" "${nopred[@]}" --set ppo.history_days=5) ;;
  1) name=nopred-h10;      args=("${base[@]}" "${nopred[@]}" --set ppo.history_days=10) ;;
  2) name=nopred-lr1e-4;   args=("${base[@]}" "${nopred[@]}" --set ppo.learning_rate=0.0001) ;;
  3) name=pred3-h5;        args=("${base[@]}" "${pred[@]}" --set ppo.history_days=5) ;;
  4) name=pred3-h5-notalk; args=("${base[@]}" --config data/exp/a_no_comm.ini "${pred[@]}"
                                 --set ppo.history_days=5) ;;
  5) name=pred3-h5-food;   args=("${base[@]}" "${pred[@]}" --set ppo.history_days=5
                                 --set ranking.method=food) ;;
esac

echo "host $(hostname), job ${SLURM_ARRAY_JOB_ID:-local}_$i, commit $(git rev-parse --short HEAD)"
echo "run hist-$name seed $seed"
srun build/bean_talk "${args[@]}" --set run.days=100 --set run.seed=$seed --set run.name=hist-$name
