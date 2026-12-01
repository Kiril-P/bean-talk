#!/bin/bash
#SBATCH --job-name=bt-food-comm
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=01:00:00
set -euo pipefail
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=$1
stage=$2
revision=$(<"$root/revision.txt")
binary="$root/source/build/natural_study"
torch=/home/hpca18/bean-talk-runs/learning.Q65rRw/libtorch
cd "$root/source"
source env/modules.sh

if [[ "$stage" == pilot || "$stage" == return-pilot ]]; then
    (cd "$root" && sha256sum -c source.tar.sha256)
    srun cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBT_TORCH=ON -DBT_OPENMP=ON -DCMAKE_PREFIX_PATH="$torch"
    srun cmake --build build -j 6
    smoke=smoke
    if [[ "$stage" == return-pilot ]]; then
        smoke=return-smoke
        srun ctest --test-dir build --output-on-failure -j 4 -E 'T8_instinct'
    else
        srun ctest --test-dir build --output-on-failure -j 2
    fi
    srun python3 tests/test_natural_validation.py
    srun python3 analysis/food_study.py "$smoke" "$binary" "$root" "$revision"
    sha256sum "$binary" > "$root/binary.sha256"
else
    [[ "$stage" == full || "$stage" == return-full ]]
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

srun python3 analysis/food_study.py "$stage" "$binary" "$root" "$revision" --jobs "$SLURM_CPUS_PER_TASK"
