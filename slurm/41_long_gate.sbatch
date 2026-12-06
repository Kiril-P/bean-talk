#!/bin/bash
#SBATCH --job-name=bt-long-check
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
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
# Keep the verified executable and the exact library resolution alongside the archives.
runtime="$STUDY_ROOT/runtime-$SLURM_JOB_ID"
mkdir "$runtime"
cp -p build/natural_study "$runtime/natural_study"
git bundle create "$runtime/source.bundle" HEAD
(cd "$runtime" && sha256sum natural_study source.bundle > SHA256SUMS)
ldd "$runtime/natural_study" > "$runtime/shared-libraries.txt"
(module list; uname -a; python3 --version; c++ --version) > "$runtime/environment.txt" 2>&1
srun ctest --test-dir build --output-on-failure -j 2
srun python3 tests/test_natural_validation.py
srun python3 -m unittest discover -s tests -p 'test_long*.py'
gate=$(mktemp -d "$STUDY_ROOT/gate-$SLURM_JOB_ID.XXXXXX")
if [[ "${1:-fruit}" == midday ]]; then
    srun python3 -m unittest discover -s tests -p 'test_midday*.py'
    srun python3 analysis/run_midday.py --binary build/natural_study --out "$gate" --map 792 --nights 3 --workers 1 --trials 2 --set instinct.steps=150
    srun python3 tests/midday_replay.py "$gate/map-792" "$gate/replay"
    srun python3 analysis/check_midday.py study "$gate" --first-seed 792 --maps 1 --expected-nights 3 --expected-trials 2 --expected-revision "$STUDY_REV" --out "$gate/summary"
    srun python3 analysis/long_storage.py "$gate/map-792" "$STUDY_ROOT" --timing-study
    exit 0
fi
srun python3 analysis/run_long.py --binary build/natural_study --out "$gate" --map 791 --nights 3 --workers 1 --trials 2 --set instinct.steps=150
for ecology in uniform uneven; do
    srun python3 tests/long_replay.py "$gate/map-791/$ecology" "$gate/replay-$ecology"
    srun python3 tests/trace_replay.py "$gate/map-791/$ecology"
done
srun python3 analysis/check_long.py study "$gate" --first-seed 791 --maps 1 --expected-nights 3 --expected-trials 2 --expected-revision "$STUDY_REV" --out "$gate/summary"
srun python3 analysis/long_storage.py "$gate/map-791" "$STUDY_ROOT"
