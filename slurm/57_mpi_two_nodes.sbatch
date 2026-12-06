#!/bin/bash
#SBATCH --job-name=bt-mpi-two-nodes
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --mem-per-cpu=1G
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# The 2-node points of slurm/51_mpi_scaling.sbatch again, after the multi-node network fix in
# env/modules.sh (1 us TCP event tick, no routed default network; results/scaling/netprobe-42846).
# Same binary, worlds and settings as job 42611, so the rows compare directly with it, and the
# weights hashes must match 42611's (train 50c0ec5a93444df1, day d182bad3dd064eb2).
#   8 x 16: 4 ranks per node, as in 42611
#   2 x 64: 1 rank per node, 64 threads each (same 128 CPUs, fewer ranks to exchange between)
# 1 GB per CPU (64 GB per node) is enough now that a rank stores only its own beans
# (results/scaling/memory-42610: about 1.6 GiB + 15.8 GiB x world/64 / ranks per rank).
#   sbatch slurm/57_mpi_two_nodes.sbatch
set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default
echo "hosts $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' '), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
env | grep -E "OMPI_MCA_(mpi_event|btl_tcp)" || true
COMMON=(--config data/default.ini --set parallel.sensing=grid --set run.days=1
        --set output.comm_log_every=0 --set run.allow_unbalanced=true
        --set ppo.train_chunk=8)
TRAIN=(--set world.scale=64 --set instinct.steps=10)
DAY=(--set world.scale=256 --set instinct.days=0)
run() {  # name ranks threads nodes workload...
    local name=$1 r=$2 t=$3 n=$4
    shift 4
    echo "run $name: $r ranks x $t threads on $n node(s)"
    OMP_NUM_THREADS=$t srun --nodes="$n" --ntasks="$r" --ntasks-per-node=$((r / n)) \
        --cpus-per-task="$t" build-mpi/bean_talk "${COMMON[@]}" "$@" --set run.name="$name"
}
for w in train day; do
    if [ $w = train ]; then W=("${TRAIN[@]}"); else W=("${DAY[@]}"); fi
    run fix-$w-r8-t16 8 16 2 "${W[@]}"
    run fix-$w-r2-t64 2 64 2 "${W[@]}"
done
