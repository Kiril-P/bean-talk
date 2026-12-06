#!/bin/bash
#SBATCH --job-name=bt-natural-gate
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=results/runs/%x-%j.out
set -euo pipefail
: "${STUDY_ROOT:?}" "${STUDY_REV:?}" "${LIBTORCH:?}"
test "$(git rev-parse HEAD)" = "$STUDY_REV"
test -z "$(git status --porcelain)"
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBT_TORCH=ON -DBT_OPENMP=ON -DCMAKE_PREFIX_PATH="$LIBTORCH"
cmake --build build -j 8
srun --cpu-bind=cores ctest --test-dir build --output-on-failure -j 2
srun --cpu-bind=cores python3 tests/test_natural_validation.py
gate=$(mktemp -d "$STUDY_ROOT/gate-$SLURM_JOB_ID.XXXXXX")
srun --cpu-bind=cores python3 analysis/run_natural.py map "$gate" 777 2 --workers 4 --trials 1 --set instinct.steps=150
srun --cpu-bind=cores python3 tests/natural_replay.py "$gate/map-777" "$gate/reload"
srun --cpu-bind=cores python3 analysis/check_natural.py study "$gate" --first-seed 777 --maps 1 --expected-nights 2 --expected-trials 1 --expected-revision "$STUDY_REV" --out "$gate/summary"
srun --cpu-bind=cores python3 analysis/run_natural.py benchmark "$STUDY_ROOT/pilot" 201 30
echo "PASS cluster checks, replay, full log validation, 4/8-worker benchmark: $gate"
