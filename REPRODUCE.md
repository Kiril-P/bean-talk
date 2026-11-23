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
| Cluster specs | — | `slurm/00_env_probe.sbatch` (job 36633, 2026-11-23) | `env/cluster-specs/2026-11-23-36633/` |
| Toy language runs: 9 setups × 12 seeds, 300 days (check-in slides 11–12) | `data/toy_runs.ini` | `slurm/01_toy_language.sbatch` (job 36634) | `results/toy/toy-lang-36634-summary.json`, `results/toy/toy-lang-36634.png`, `presentation/results.js` |

### Toy language runs (job 36634)

Toy prototype only (`mockup/toy_sim.py`, serial Python), not the C++ build. Python venv on the cluster: `python3 -m venv ~/HPC_Final_project/venv && ~/HPC_Final_project/venv/bin/pip install numpy` (numpy 2.5.5, Python 3.13.13).

```sh
sbatch slurm/01_toy_language.sbatch                     # 108 tasks, 12 at a time, ~7–12 s each on the cpu partition
python3 analysis/toy_summary.py results/runs/toy-lang-<jobid> \
  --json results/toy/toy-lang-<jobid>-summary.json --js presentation/results.js --plot results/toy
```

`presentation/results.js` feeds the numbers on slides 11 and 12, so a new run updates the deck. Raw per-run JSON lives in `results/runs/` (not committed) and on the cluster in `~/HPC_Final_project/bean-talk/results/runs/`.
