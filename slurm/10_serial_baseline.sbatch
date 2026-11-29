#!/bin/bash
#SBATCH --job-name=bt-serial-baseline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# Milestone M2: the serial baseline on one core (1 rank, OMP_NUM_THREADS=1), with the
# binary built by slurm/03_build_and_test.sbatch. Two measurements:
#  1. the simulation on the debug config (per-phase seconds in timings.csv);
#  2. one training night for 32 beans and for the start world's full population (165).
# The run's run.json also records how long the starting instinct took (section 11.1).
# From the repo root:  sbatch slurm/10_serial_baseline.sbatch

set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1

echo "host $(hostname), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
srun build/bean_talk --config data/default.ini --config data/debug.ini \
     --set run.name=serial-baseline --set run.seed=2
for beans in 32 165; do
  srun build/bench_train "$beans" 32
done
