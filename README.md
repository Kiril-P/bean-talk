# Bean Talk

An HPC agent simulation for the High Performance Computing course (IE University).

Beans gather fruit on a grid and bring it to a shared City while predators hunt them. Each agent carries an inherited, mutating genome that decides which bit-message it sends in each situation. We test whether a shared signalling language emerges, and whether it changes survival compared with a no-communication control.

**Stack:** C++ with MPI + OpenMP (main implementation), a CUDA port of the tick kernel (extra experiment), everything run through Slurm on the SciTech cluster (2 nodes). Analysis and plots in Python.

- Full spec: [docs/spec.md](docs/spec.md)
- Open questions and decisions: [docs/decisions.md](docs/decisions.md)
- How to reproduce every result: [REPRODUCE.md](REPRODUCE.md)

## Repo layout

| Path | What lives there |
|---|---|
| `src/` | C++ simulation: `world/`, `agents/`, `comm/`, `mpi/`, `cuda/` |
| `env/` | Module list, compiler flags, cluster specs log |
| `slurm/` | One sbatch script per experiment |
| `data/` | Small config files (INI) per experiment |
| `results/` | CSVs, logs, plots. Job outputs land in `results/runs/` (not committed) |
| `analysis/` | Python: plots, language metrics, replays |
| `docs/` | Spec, decisions, report, EuroHPC plan, slides |

## Plan

Follows the professor's milestones: serial baseline through Slurm first, then OpenMP, then MPI, then measurement and optimisation, with CUDA last.

| # | Step | Milestone | Status |
|---|---|---|---|
| 1 | Setup: repo, structure, Slurm job that records `sinfo`, `lscpu`, `nvidia-smi` into `env/` | | In progress |
| 2 | Serial baseline: world, beans, predators, comm array, day-end feeding, plug-in ranking, counter-based RNG, per-day CSV, baseline timing job | M2 | |
| 3 | OpenMP: parallel decide step, bit-identical to serial, thread-scaling job on 1 node | M3 | |
| 4 | MPI: strip decomposition, halo exchange, migration, day-end gather, identical to serial, 1-vs-2-node runs | M4 | |
| 5 | Science runs: job arrays for phases A–D × seeds, language and survival metrics | | |
| 6 | Profile and optimise: per-phase timers + `perf`, cell-grid neighbour search, load balancing if needed | M5 | |
| 7 | CUDA experiment: GPU decide kernel vs OpenMP, Nsight Systems | | |
| 8 | Write-up: report (5–7 pages), EuroHPC plan (1–2 pages), 5 slides, `REPRODUCE.md` | Final | |

## Cluster workflow

1. `git clone` on the login node.
2. `source env/modules.sh` (GCC + OpenMPI, + CUDA for the GPU build).
3. Build with CMake on the login node:
   ```sh
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j
   ```
4. Run **only** through `sbatch` + `srun`. Nothing heavier than a compile runs on the login node.
5. Every job writes its CSV and Slurm log into `results/runs/`, tagged with the git commit.

## Team

| Name | GitHub | Focus |
|---|---|---|
| Kiril Petrovski | @Kiril-P | |
| Ali | @Allaawii | |
| Declan | @Declamski | |
| Javi Cruz | @javocruz | |
| Matteo | @Inventure72 | |
