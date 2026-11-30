#!/bin/bash
#SBATCH --job-name=bt-natural-summary
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=results/runs/%x-%j.out
set -euo pipefail
: "${STUDY_ROOT:?}" "${STUDY_REV:?}"
source env/modules.sh
srun python3 analysis/check_natural.py study "$STUDY_ROOT/full" \
    --first-seed 301 --maps 30 --expected-nights 100 --expected-trials 10 --expected-revision "$STUDY_REV" --out "$STUDY_ROOT/full-summary"
