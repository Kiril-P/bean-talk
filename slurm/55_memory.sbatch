#!/bin/bash
#SBATCH --job-name=bt-memory
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:45:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# Memory per rank against the rank count (docs/IMPLEMENTATION.md section 20.4): world scale 64
# (3,135 starting beans, up to 10,450), the instinct with 1 imitation step and one day, on 1, 2,
# 4 and 8 ranks of 16 threads. Each rank's peak resident memory comes from /usr/bin/time.
# Give one or more binaries to compare (for example the build before and after a change):
#   sbatch slurm/55_memory.sbatch build-mpi/bean_talk [other/bean_talk ...]
set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=16
echo "hosts $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' '), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
ARGS=(--config data/default.ini --set world.scale=64 --set parallel.sensing=grid --set run.days=1
      --set instinct.steps=1 --set output.comm_log_every=0 --set run.allow_unbalanced=true
      --set ppo.train_chunk=8)
for bin in "$@"; do
    for r in 1 2 4 8; do
        n=$(( r > 4 ? 2 : 1 ))
        echo "binary $bin, $r ranks"
        srun --nodes=$n --ntasks=$r --cpus-per-task=16 /usr/bin/time -f "rank peak %M KB" \
            "$bin" "${ARGS[@]}" --set run.name=memory-r$r 2>&1 | grep -E "rank peak|weights hash"
    done
done
