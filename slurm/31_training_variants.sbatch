#!/bin/bash
#SBATCH --job-name=bt-variants
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:40:00
#SBATCH --partition=cpu
#SBATCH --array=0-13
#SBATCH --output=results/runs/%x-%A_%a.out
#
# Which training settings let the beans learn? Every run is the start world with the
# starting instinct and no predators, 100 days, 1 core. Without predators the colony
# size is the measure: each night the colony becomes exactly the fruit delivered that day
# (fed + births = store, capped at T x F), so a colony that grows is bringing home more.
# Only TUNABLE keys change (docs/WHAT_CAN_CHANGE.md); compare with learn-nopred-train and
# learn-nopred-frozen from slurm/30_learning_sweep.sbatch.
#   7 variants x 2 seeds:
#     lr1e-3     ppo.learning_rate = 0.001
#     lr3e-3     ppo.learning_rate = 0.003
#     ep16       ppo.epochs = 16
#     own        reward.teamwork_weight = 0 (own reward only)
#     food       ranking.method = food (the best deliverers are fed and breed first)
#     strong     learning_rate 0.001, epochs 8, entropy_coef 0
#     foodfrozen ranking.method = food with ppo.epochs = 0: selection alone, no learning
#                (tasks 12-13: sbatch --array=12-13 slurm/31_training_variants.sbatch)
# Summarise with:  python3 analysis/learning.py results/runs/var-* results/runs/learn-nopred-*
# Needs the binary from slurm/03_build_and_test.sbatch. From the repo root:
#   sbatch slurm/31_training_variants.sbatch

set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1

i=${SLURM_ARRAY_TASK_ID:-0}
seed=$(( i % 2 + 1 ))
v=$(( i / 2 ))

args=(--config data/default.ini --set run.days=100 --set run.seed=$seed
      --set predators.start_count=0 --set run.allow_unbalanced=true)
case $v in
  0) name=lr1e-3; args+=(--set ppo.learning_rate=0.001) ;;
  1) name=lr3e-3; args+=(--set ppo.learning_rate=0.003) ;;
  2) name=ep16;   args+=(--set ppo.epochs=16) ;;
  3) name=own;    args+=(--set reward.teamwork_weight=0) ;;
  4) name=food;   args+=(--set ranking.method=food) ;;
  5) name=strong; args+=(--set ppo.learning_rate=0.001 --set ppo.epochs=8 --set ppo.entropy_coef=0) ;;
  6) name=foodfrozen; args+=(--set ranking.method=food --set ppo.epochs=0) ;;
esac

echo "host $(hostname), job ${SLURM_ARRAY_JOB_ID:-local}_$i, commit $(git rev-parse --short HEAD)"
echo "run var-$name seed $seed"
srun build/bean_talk "${args[@]}" --set run.name=var-$name
