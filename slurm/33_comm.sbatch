#!/bin/bash
#SBATCH --job-name=bt-comm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=01:00:00
#SBATCH --partition=cpu
#SBATCH --array=0-19
#SBATCH --output=results/runs/%x-%A_%a.out
#
# Experiments A vs B (docs/IMPLEMENTATION.md section 19): does communication change the
# outcome? Each array task is one serial run (1 core) of the default config:
#   condition 0  comm-notalk  A, --config data/exp/a_no_comm.ini (comm.beans_talk = false)
#   condition 1  comm-talk    B, the default config
# x SEEDS seeds (run.seed = 1..SEEDS). Task i runs condition i / SEEDS with seed
# i % SEEDS + 1, so every seed runs in both conditions, and one sbatch keeps both
# conditions on the same commit (analysis/paired.py refuses mixed commits).
#
# Needs the binary from slurm/03_build_and_test.sbatch. From the repo root:
#   sbatch slurm/33_comm.sbatch                                         # 10 seeds (development)
#   sbatch --array=0-59 --export=ALL,SEEDS=30 slurm/33_comm.sbatch      # 30 seeds (report)
# The array must cover 2 x SEEDS tasks.
#
# Compare the conditions seed by seed (survival, fruit per bean, population):
#   python3 analysis/paired.py --control results/runs/comm-notalk-s* \
#       --treatment results/runs/comm-talk-s* --out results/comm-<sha> \
#       --control-label notalk --treatment-label talk
# Do the messages carry information about the world (comm.csv, needs comm_log_every=1):
#   python3 analysis/comm.py --control results/runs/comm-notalk-s* \
#       --treatment results/runs/comm-talk-s* --out results/comm-msg-<sha> \
#       --control-label notalk --treatment-label talk
#
# DRY_RUN=1 prints the bean_talk arguments, one per line, instead of running
# (tests/science_jobs.py checks every task this way).

set -eu

SEEDS=${SEEDS:-10}
i=${SLURM_ARRAY_TASK_ID:-0}
cond=$(( i / SEEDS ))
seed=$(( i % SEEDS + 1 ))

args=(--config data/default.ini)
case $cond in
  0) name=comm-notalk; args+=(--config data/exp/a_no_comm.ini) ;;
  1) name=comm-talk ;;
  *) echo "error: array index $i is outside 0..$(( 2 * SEEDS - 1 )) for SEEDS=$SEEDS" >&2; exit 2 ;;
esac
# comm_log_every=1: analysis/comm.py pairs each message with the speaker's sensing one tick earlier.
args+=(--set run.seed=$seed --set run.name=$name --set output.comm_log_every=1)

if [ "${DRY_RUN:-0}" = 1 ]; then
  printf '%s\n' "${args[@]}"
  exit 0
fi

source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1

echo "host $(hostname), job ${SLURM_ARRAY_JOB_ID:-local}_$i, commit $(git rev-parse --short HEAD)"
echo "run $name seed $seed"
srun build/bean_talk "${args[@]}"
