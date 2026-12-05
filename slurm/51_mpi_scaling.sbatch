#!/bin/bash
#SBATCH --job-name=bt-mpi-scaling
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=01:30:00
#SBATCH --mem-per-cpu=2G
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# MPI by bean (docs/IMPLEMENTATION.md section 20.4), hybrid with 16 OpenMP threads per rank:
# strong scaling from 16 to 128 CPUs over 2 nodes (128 CPUs is our per-user limit).
#   train  world scale 64 (3,135 starting beans, 205 ticks a day): the instinct, 10 imitation
#          steps for every bean (the same chunked training as the nights).
#   day    world scale 256: one day of the day phases, with the per-tick MPI_Allgatherv.
# ranks x threads: 1x16, 2x16, 4x16 (1 node), 8x16 (2 nodes); and 1x64 against 4x16 on one
# node (threads against ranks at the same CPU count). Same weights hash on every layout.
# ppo.train_chunk = 8: the fastest chunk at these thread counts (slurm/54), same results (T5).
# 2 GB per CPU: every rank keeps the weights and day logs of all max_beans beans (about
# 18 GB at scale 64 whatever the rank count; job 42586 ran out of memory at 900 MB per CPU).
#   sbatch slurm/51_mpi_scaling.sbatch
set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default
echo "hosts $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' '), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
COMMON=(--config data/default.ini --set parallel.sensing=grid --set run.days=1
        --set output.comm_log_every=0 --set run.allow_unbalanced=true
        --set ppo.train_chunk=8)
TRAIN=(--set world.scale=64 --set instinct.steps=10)
DAY=(--set world.scale=256 --set instinct.days=0)
run() {  # name ranks threads nodes workload...
    local name=$1 r=$2 t=$3 n=$4
    shift 4
    echo "run $name: $r ranks x $t threads on $n node(s)"
    OMP_NUM_THREADS=$t srun --nodes="$n" --ntasks="$r" --cpus-per-task="$t" \
        build-mpi/bean_talk "${COMMON[@]}" "$@" --set run.name="$name"
}
for w in train day; do
    if [ $w = train ]; then W=("${TRAIN[@]}"); else W=("${DAY[@]}"); fi
    run mpi-$w-r1-t16 1 16 1 "${W[@]}"
    run mpi-$w-r2-t16 2 16 1 "${W[@]}"
    run mpi-$w-r4-t16 4 16 1 "${W[@]}"
    run mpi-$w-r8-t16 8 16 2 "${W[@]}"
    run mpi-$w-r1-t64 1 64 1 "${W[@]}"
done
