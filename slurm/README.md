# Slurm jobs

One sbatch script per experiment, numbered in the order we need them. Always submit from the repo root so relative paths work. Logs go to `results/runs/`.

| Script | Purpose |
|---|---|
| `00_env_probe.sbatch` | Record cluster specs into `env/cluster-specs/` |
| `01_libtorch_probe.sbatch` | (to write, M0) Build and run a LibTorch test on a compute node; record the version in `env/README.md` |

Numbering: `0x` setup and probes, `1x` baselines and timing, `2x` scaling, `3x` science experiments (job arrays, array index = seed). Experiments are chosen with `--config data/exp/...` and `--set` (docs/IMPLEMENTATION.md section 19).
