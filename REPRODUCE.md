# Reproducing our results

Every number in the report must trace back to a row here: a commit, a config and a job script. Filled in as results come in.

## Environment

- Cluster: SciTech. Specs: `env/cluster-specs/` (from `slurm/00_env_probe.sbatch`).
- Modules: `source env/modules.sh`. LibTorch version and location: `env/README.md`.
- Build:
  ```sh
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBT_MPI=ON -DBT_TORCH=ON -DTorch_DIR=<libtorch>/share/cmake/Torch
  cmake --build build -j
  ```
- Every run writes `results/runs/<name>-s<seed>-<git sha>-<job id>/run.json` with the fully resolved config (docs/IMPLEMENTATION.md section 21).
- Tagged commit for the final results: _TBD_

## Results

| Result | Commit | Config (default + overlays + `--set`) | Job script | Output |
|---|---|---|---|---|
| Cluster specs | | — | `slurm/00_env_probe.sbatch` | `env/cluster-specs/` |
| Toy-model cluster runs (check-in deck slide 8, old model) | `fa9a072` (Ali; the toy code is in that commit's history) | `data/toy_runs.ini` at that commit | `slurm/01_toy_language.sbatch` at that commit, job 36634 | `presentation/results.js`, `presentation/data/toy-lang-36634-*` |
