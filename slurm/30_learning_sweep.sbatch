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
#   2 predator settings (section 19, "Predator pressure"): none, trees_per_predator 12
#   x 3 brains: "train" (PPO as specified), "frozen" (ppo.epochs = 0: the untrained
#     control, same instinct, births and deaths, but nobody learns) and "noent" (PPO with
#     ppo.entropy_coef = 0, to see whether the entropy bonus blurs the instinct)
#   x 2 seeds.
# Learning shows as more fruit per bean, a bigger colony and fewer catches in "train"
# than in "frozen". Summarise with:  python3 analysis/learning.py results/runs/learn-*
# Needs the binary from slurm/03_build_and_test.sbatch. From the repo root:
#   sbatch slurm/30_learning_sweep.sbatch
# (The first sweep, job 40322 at commit 7d4ab92, also had the default 6 predators: those
# colonies died within ~10 days whether or not they trained.)

set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1

i=${SLURM_ARRAY_TASK_ID:-0}
seed=$(( i % 2 + 1 ))
brain=$(( i / 2 % 3 ))   # 0 train, 1 frozen, 2 noent
pred=$(( i / 6 ))        # 0 none, 1 trees_per_predator 12

args=(--config data/default.ini --set run.days=100 --set run.seed=$seed)
case $pred in
  0) pname=nopred; args+=(--set predators.start_count=0 --set run.allow_unbalanced=true) ;;
  1) pname=tpp12;  args+=(--set balance.trees_per_predator=12) ;;
esac
case $brain in
  0) bname=train ;;
  1) bname=frozen; args+=(--set ppo.epochs=0) ;;
  2) bname=noent;  args+=(--set ppo.entropy_coef=0) ;;
esac

echo "host $(hostname), job ${SLURM_ARRAY_JOB_ID:-local}_$i, commit $(git rev-parse --short HEAD)"
echo "run learn-$pname-$bname seed $seed"
srun build/bean_talk "${args[@]}" --set run.name=learn-$pname-$bname
