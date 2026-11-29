#!/bin/bash
#SBATCH --job-name=bt-critic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:45:00
#SBATCH --partition=cpu
#SBATCH --array=0-11
#SBATCH --output=results/runs/%x-%A_%a.out
#
# Does training the critic in the instinct (instinct.train_value, section 11.1) make PPO
# learn, and does talking then help? 100 days, 1 core per run, 2 seeds per setting, all
# with 3 predators (balance.trees_per_predator = 12) unless the name says nopred:
#   frozen        ppo.epochs = 0: no learning (the control; the critic doesn't matter here)
#   nocritic      PPO with instinct.train_value = false (as in results/learning-29nov)
#   critic        PPO with the critic trained in the instinct (the new default)
#   critic-notalk the same with comm.beans_talk = false (experiment A, data/exp/a_no_comm.ini)
#   critic-food   the same with ranking.method = food
#   nopred-critic PPO with the critic, no predators (compare learn-nopred-frozen there)
# Learning: critic beats frozen. Communication: critic beats critic-notalk.
# Summarise with:  python3 analysis/learning.py results/runs/crit-*
# Needs the binary from slurm/03_build_and_test.sbatch. From the repo root:
#   sbatch slurm/32_critic_and_talk.sbatch

set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1

i=${SLURM_ARRAY_TASK_ID:-0}
seed=$(( i % 2 + 1 ))
v=$(( i / 2 ))

args=(--config data/default.ini --set run.days=100 --set run.seed=$seed)
pred=(--set balance.trees_per_predator=12)
case $v in
  0) name=frozen;        args+=("${pred[@]}" --set ppo.epochs=0) ;;
  1) name=nocritic;      args+=("${pred[@]}" --set instinct.train_value=false) ;;
  2) name=critic;        args+=("${pred[@]}") ;;
  3) name=critic-notalk; args=(--config data/default.ini --config data/exp/a_no_comm.ini
                               --set run.days=100 --set run.seed=$seed "${pred[@]}") ;;
  4) name=critic-food;   args+=("${pred[@]}" --set ranking.method=food) ;;
  5) name=nopred-critic; args+=(--set predators.start_count=0 --set run.allow_unbalanced=true) ;;
esac

echo "host $(hostname), job ${SLURM_ARRAY_JOB_ID:-local}_$i, commit $(git rev-parse --short HEAD)"
echo "run crit-$name seed $seed"
srun build/bean_talk "${args[@]}" --set run.name=crit-$name
