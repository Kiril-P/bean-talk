# Reproducing our results

Filled in as results come in. Every number in the report must trace back to a command here.

## Environment

- Cluster: SciTech (specs in `env/cluster-specs/`)
- Modules: `source env/modules.sh`
- Build: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j`
- Tagged commit for the final results: _TBD_

## Experiments

| Result | Config | Job script | Output |
|---|---|---|---|
| Cluster specs | — | `slurm/00_env_probe.sbatch` | `env/cluster-specs/` |
