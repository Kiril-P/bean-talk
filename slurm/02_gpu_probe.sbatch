#!/bin/bash
#SBATCH --job-name=bt-gpu-probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:05:00
#SBATCH --partition=gpu
#SBATCH --output=results/runs/%x-%j.out
#
# Milestone M0 / CUDA: the 00 probe asked for no GPU, so nvidia-smi saw none and nvcc
# wasn't found. This one asks for a GPU and lists the CUDA modules.
# Usage (from the repo root on the login node):
#   mkdir -p results/runs && sbatch slurm/02_gpu_probe.sbatch
# Writes env/cluster-specs/<date>-<jobid>-gpu/.

set -u
out="env/cluster-specs/$(date +%Y-%m-%d)-${SLURM_JOB_ID:-local}-gpu"
mkdir -p "$out"

git rev-parse HEAD > "$out/git-commit.txt" 2>&1
hostname           > "$out/hostname.txt"
srun nvidia-smi    > "$out/nvidia-smi.txt" 2>&1
{
  set +u; source /cvmfs/software.eessi.io/versions/2023.06/init/bash; set -u
  module avail CUDA 2>&1
  module avail cuda 2>&1
} > "$out/module-avail-cuda.txt" 2>&1
{ command -v nvcc && nvcc --version; ls -d /usr/local/cuda* 2>/dev/null; } > "$out/nvcc.txt" 2>&1 || true

echo "GPU specs written to $out"
