#!/bin/bash
#SBATCH --job-name=bt-profile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# Profiling with a tool (report sections 2 and 6). perf isn't installed on the compute nodes
# and hardware counters are closed to users (perf_event_paranoid = 4), so we use Valgrind
# 3.23 from EESSI (same GCC 13.2 toolchain):
#   A. Callgrind on a whole short run with training (scale 1, 20 instinct steps, 3 days):
#      where the instructions go, by function.
#   B. Cachegrind with its cache model on one day at scale 16 (783 beans, no instinct):
#      instructions and last-level cache misses of our forward pass against the rest.
# Valgrind can't run AVX-512, so this builds a non-native copy (build-prof/, BT_NATIVE=OFF,
# -g for names, no MPI). One thread, so the counts are exact and repeatable.
# From the repo root:
#   sbatch slurm/59_profile.sbatch
# Writes results/profile-<jobid>/.

set -eu
source env/modules.sh
set +u; module load Valgrind/3.23.0-gompi-2023b; set -u
LIBTORCH="${LIBTORCH:-$HOME/libtorch}"
export ATEN_CPU_CAPABILITY=default
export OMP_NUM_THREADS=1
out="results/profile-${SLURM_JOB_ID:-local}"
mkdir -p "$out"
echo "host $(hostname), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)" | tee "$out/host.txt"
valgrind --version | tee -a "$out/host.txt"

cmake -S . -B build-prof -DCMAKE_BUILD_TYPE=Release -DBT_TORCH=ON -DBT_OPENMP=ON -DBT_MPI=OFF \
      -DBT_NATIVE=OFF -DCMAKE_CXX_FLAGS="-g" -DCMAKE_PREFIX_PATH="$LIBTORCH" > "$out/cmake.txt"
cmake --build build-prof -j 8 --target bean_talk > "$out/build.txt"

COMMON=(--config data/default.ini --set parallel.sensing=grid --set output.comm_log_every=0
        --set run.allow_unbalanced=true)

# A. Whole run with training.
srun -n 1 -c 1 valgrind --tool=callgrind --callgrind-out-file="$out/callgrind.out" \
    build-prof/bean_talk "${COMMON[@]}" --set world.scale=1 --set instinct.steps=20 \
    --set run.days=3 --set run.name=prof-callgrind 2> "$out/callgrind.log"
callgrind_annotate --inclusive=yes "$out/callgrind.out" > "$out/callgrind-inclusive.txt"
callgrind_annotate "$out/callgrind.out" > "$out/callgrind-self.txt"

# B. One day at scale 16, cache model of an EPYC 9005 core: 32 KiB L1i, 48 KiB L1d,
#    32 MiB last level (one CCD's L3).
srun -n 1 -c 1 valgrind --tool=cachegrind --cache-sim=yes --I1=32768,8,64 --D1=49152,12,64 \
    --LL=33554432,16,64 --cachegrind-out-file="$out/cachegrind.out" \
    build-prof/bean_talk "${COMMON[@]}" --set world.scale=16 --set instinct.days=0 \
    --set run.days=1 --set run.name=prof-cachegrind 2> "$out/cachegrind.log"
cg_annotate "$out/cachegrind.out" > "$out/cachegrind-functions.txt"

cp -r results/runs/prof-callgrind-*-"${SLURM_JOB_ID:-local}" results/runs/prof-cachegrind-*-"${SLURM_JOB_ID:-local}" "$out/" 2>/dev/null || true
echo "written to $out"
