#!/bin/bash
#SBATCH --job-name=bt-gpu-forward
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --partition=gpu
#SBATCH --output=results/runs/%x-%j.out
#
# The additional technology (report section 8): the daytime forward pass of a scale-256
# colony (12,538 beans, 410 ticks) on one GPU with PyTorch's CUDA build, against PyTorch on
# the node's CPU and our C++ OpenMP forward pass (decide phase of job 42584). Also checks
# the T4 rule (GPU within 1e-5 of the CPU) and GPU repeatability.
#
# Needs a Python with a CUDA build of PyTorch: the cluster has no nvcc and EESSI no CUDA
# module, but the PyTorch wheels bring their own CUDA runtime. Point BT_PYTHON at it, e.g.
#   python -m venv ~/torch-cuda && ~/torch-cuda/bin/pip install torch
#   BT_PYTHON=~/torch-cuda/bin/python sbatch slurm/58_gpu_forward.sbatch
# (we used PyTorch 2.12.1+cu130 from a miniforge environment).
# Writes results/gpu-forward-<jobid>/.

set -euo pipefail
: "${BT_PYTHON:?set BT_PYTHON to a python with a CUDA build of PyTorch}"
out="results/gpu-forward-${SLURM_JOB_ID:-local}"
mkdir -p "$out"
git rev-parse HEAD > "$out/git-commit.txt"
hostname > "$out/hostname.txt"
nvidia-smi > "$out/nvidia-smi.txt"
lscpu > "$out/lscpu.txt"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
srun "$BT_PYTHON" prototype/gpu_forward_bench.py --out "$out" 2>&1 | tee "$out/bench.log"
echo "written to $out"
