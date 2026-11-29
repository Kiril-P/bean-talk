#!/bin/bash
#SBATCH --job-name=bt-env-probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:05:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# Usage (from the repo root on the login node):
#   mkdir -p results/runs && sbatch slurm/00_env_probe.sbatch
# Records the cluster specs into env/cluster-specs/<date>-<jobid>/.

set -u
out="env/cluster-specs/$(date +%Y-%m-%d)-${SLURM_JOB_ID:-local}"
mkdir -p "$out"

git rev-parse HEAD                    > "$out/git-commit.txt" 2>&1
hostname                              > "$out/hostname.txt"
sinfo -o "%P %a %l %D %c %m %G %N"    > "$out/sinfo.txt" 2>&1
sinfo -N -l                           > "$out/sinfo-nodes.txt" 2>&1
srun lscpu                            > "$out/lscpu.txt" 2>&1
srun free -h                          > "$out/memory.txt" 2>&1
srun nvidia-smi                       > "$out/nvidia-smi.txt" 2>&1 || echo "no GPU on this node" >> "$out/nvidia-smi.txt"
# `module` is not defined in batch jobs until EESSI is initialised (job 36633 found this:
# module-avail.txt only said "module: command not found"), so initialise it first.
{ set +u; source /cvmfs/software.eessi.io/versions/2023.06/init/bash && module avail; set -u; } > "$out/module-avail.txt" 2>&1
# The compilers as the build sees them: after env/modules.sh, so mpicc is EESSI's.
{ source env/modules.sh && module list && gcc --version && mpicc --version && cmake --version; } > "$out/module-list.txt" 2>&1
{ gcc --version; mpicc --version; nvcc --version; } > "$out/compilers-system.txt" 2>&1

echo "Specs written to $out"
