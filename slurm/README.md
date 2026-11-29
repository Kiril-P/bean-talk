# Slurm jobs

One sbatch script per experiment, numbered in the order we need them. Always submit from the repo root so relative paths work. Logs go to `results/runs/`.

| Script | Purpose |
|---|---|
| `00_env_probe.sbatch` | Record cluster specs into `env/cluster-specs/` |
| `01_libtorch_probe.sbatch` | Build and run `tests/libtorch_probe/` on a compute node: LibTorch version, repeatability and the T5 chunk question. Unpack LibTorch in `~/libtorch` first (instructions in the script); record the result in `env/README.md` |
| `02_gpu_probe.sbatch` | `nvidia-smi` and the CUDA modules on a `gpu` node with `--gres=gpu:1` (the 00 probe had no GPU) |

Numbering: `0x` setup and probes, `1x` baselines and timing, `2x` scaling, `3x` science experiments (job arrays, array index = seed). Experiments are chosen with `--config data/exp/...` and `--set` (docs/IMPLEMENTATION.md section 19).
