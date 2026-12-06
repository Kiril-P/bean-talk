#!/bin/bash
#SBATCH --job-name=bt-netprobe
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:05:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# The network check of report section 7.4: one tick's exchange (MPI_Allgather of the counts
# + MPI_Allgatherv of the records) between two nodes, 200 times, at 8 B, 28 kB and 351 kB
# (scale 256). With the settings in env/modules.sh it should print well under 1 ms; before
# the fix every size took 10 ms (job 42826). The original probes (jobs 42826-42846) are in
# results/logs/. From the repo root:
#   sbatch slurm/61_netprobe.sbatch

set -eu
source env/modules.sh
echo "host $(hostname), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
env | grep -E "OMPI_MCA_(mpi_event|btl_tcp)" || true
mkdir -p build-netprobe
mpicc -O2 -o build-netprobe/agbench results/scaling/netprobe-42846/agbench.c
timeout 120 srun build-netprobe/agbench
