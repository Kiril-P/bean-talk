#!/bin/bash
#SBATCH --job-name=bt-long-summary
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=results/runs/%x-%j.out
set -euo pipefail
: "${STUDY_ROOT:?}" "${STUDY_REV:?}"
source env/modules.sh
srun python3 analysis/check_long.py study "$STUDY_ROOT/full" --first-seed 401 --maps 30 \
    --expected-nights 300 --expected-trials 10 --expected-revision "$STUDY_REV" --out "$STUDY_ROOT/summary"
