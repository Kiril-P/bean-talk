#!/bin/bash
#SBATCH --job-name=bt-learning
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:40:00
#SBATCH --partition=cpu
#SBATCH --array=0-11
#SBATCH --output=results/runs/%x-%A_%a.out
#
# Do the beans learn? Each array task is one serial run (1 core) of the start world with
# the starting instinct (docs/IMPLEMENTATION.md section 11.1), for 100 days:
#   3 predator settings (section 19, "Predator pressure"): none, trees_per_predator 12, the
#     default 6
#   x 2 brains: PPO training as specified ("train"), or ppo.epochs = 0 ("frozen", the
#     untrained control: same instinct, same births and deaths, but nobody learns)
#   x 2 seeds.
# Learning shows as more fruit per bean and fewer catches per bean in "train" than in
# "frozen". Summarise with:  python3 analysis/learning.py results/runs/learn-*
# Needs the binary from slurm/03_build_and_test.sbatch. From the repo root:
#   sbatch slurm/30_learning_sweep.sbatch

set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1

i=${SLURM_ARRAY_TASK_ID:-0}
seed=$(( i % 2 + 1 ))
brain=$(( i / 2 % 2 ))   # 0 train, 1 frozen
pred=$(( i / 4 ))        # 0 none, 1 trees_per_predator 12, 2 default (6)

args=(--config data/default.ini --set run.days=100 --set run.seed=$seed)
case $pred in
  0) pname=nopred; args+=(--set predators.start_count=0 --set run.allow_unbalanced=true) ;;
  1) pname=tpp12;  args+=(--set balance.trees_per_predator=12) ;;
  2) pname=tpp6 ;;
esac
if [ $brain -eq 0 ]; then bname=train; else bname=frozen; args+=(--set ppo.epochs=0); fi

echo "host $(hostname), job ${SLURM_ARRAY_JOB_ID:-local}_$i, commit $(git rev-parse --short HEAD)"
echo "run learn-$pname-$bname seed $seed"
srun build/bean_talk "${args[@]}" --set run.name=learn-$pname-$bname
