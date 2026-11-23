# Slurm jobs

One sbatch script per experiment, numbered in the order we need them. Always submit from the repo root so relative paths work. Logs go to `results/runs/`.

| Script | Purpose |
|---|---|
| `00_env_probe.sbatch` | Record cluster specs into `env/cluster-specs/` |
| `01_toy_language.sbatch` | Toy prototype language runs: job array over `data/toy_runs.ini` (experiment × seed) |
