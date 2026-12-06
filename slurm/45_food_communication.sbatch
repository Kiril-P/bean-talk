#!/bin/bash
#SBATCH --job-name=bt-food-comm
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=01:00:00
set -euo pipefail
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ $# -lt 2 || $# -gt 3 || ( $# -eq 3 && $3 != --recover ) ]]; then
    echo "Usage: sbatch $0 OUTPUT pilot|full|return-pilot|return-full [--recover]" >&2
    exit 2
fi
stage=$2
case "$stage" in
    pilot|full|return-pilot|return-full) ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
mkdir -p "$1"
root=$(cd "$1" && pwd)
shift 2

if [[ -f "$root/source.tar.sha256" && -d "$root/source" ]]; then
    (cd "$root" && sha256sum -c source.tar.sha256)
    cd "$root/source"
    revision=$(<"$root/revision.txt")
    build="$root/source/build"
else
    cd "${STUDY_SOURCE:-${SLURM_SUBMIT_DIR:-$PWD}}"
    revision=$(git rev-parse HEAD)
    if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
        echo "Commit study changes before submitting so the revision identifies the source." >&2
        exit 2
    fi
    build="$root/build"
fi
if [[ -f "$root/revision.txt" && $(<"$root/revision.txt") != "$revision" ]]; then
    echo "Study directory already belongs to a different source revision." >&2
    exit 2
fi
binary="$build/natural_study"
source env/modules.sh

if [[ "$stage" == pilot || "$stage" == return-pilot ]]; then
    torch=${LIBTORCH:-"$HOME/libtorch"}
    srun cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DBT_TORCH=ON -DBT_OPENMP=ON -DCMAKE_PREFIX_PATH="$torch"
    srun cmake --build "$build" -j "$SLURM_CPUS_PER_TASK"
    smoke=smoke
    if [[ "$stage" == return-pilot ]]; then
        smoke=return-smoke
    fi
    srun ctest --test-dir "$build" --output-on-failure -j 2
    srun python3 tests/test_natural_validation.py
    srun python3 analysis/food_study.py "$smoke" "$binary" "$root" "$revision"
    printf '%s\n' "$revision" > "$root/revision.txt"
    sha256sum "$binary" > "$root/binary.sha256"
else
    python3 - "$root" "${stage/full/pilot}" <<'PY'
import json
from pathlib import Path
import shutil
import sys
root = Path(sys.argv[1])
gate = json.loads((root / sys.argv[2] / "summary/pilot-gate.json").read_text())
if not gate["advance"]:
    print("Pilot did not meet the survival, food headroom and opportunity criteria.")
    sys.exit(10)
free = shutil.disk_usage(root).free
if free < gate["projected_storage_with_margin"]:
    raise SystemExit("Available storage is below the pilot projection.")
PY
    sha256sum -c "$root/binary.sha256"
fi

srun python3 analysis/food_study.py "$stage" "$binary" "$root" "$revision" --jobs "$SLURM_CPUS_PER_TASK" "$@"
