#!/bin/bash
#SBATCH --job-name=bt-toy-lang
#SBATCH --partition=cpu
#SBATCH --array=0-107%12
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:20:00
#SBATCH --output=results/runs/%x-%A_%a.out
#
# First language runs with the toy prototype (mockup/toy_sim.py, serial Python).
# One array task = one (experiment, seed) from data/toy_runs.ini; at most 12 run at once.
# The array size must equal `python3 mockup/toy_runs.py data/toy_runs.ini --count` minus 1.
#
# Usage (from the repo root on the login node, with the venv from env/README.md):
#   mkdir -p results/runs && sbatch slurm/01_toy_language.sbatch
# Results: results/runs/toy-lang-<array job id>/<experiment>_seed<seed>.json
# Summarise afterwards with: python3 analysis/toy_summary.py results/runs/toy-lang-<id>

set -euo pipefail
PY="${BT_PYTHON:-$HOME/HPC_Final_project/venv/bin/python}"
out="results/runs/toy-lang-${SLURM_ARRAY_JOB_ID}"
mkdir -p "$out"
srun "$PY" mockup/toy_runs.py data/toy_runs.ini --task "$SLURM_ARRAY_TASK_ID" --out "$out"
