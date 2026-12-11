# Bean Talk

An HPC agent simulation for the High Performance Computing course (IE University).

**Can agents learn to cooperate via communication?** Beans gather fruit from a few trees and bring it to a shared City, while scripted predators hunt them. Every bean is driven by its own recurrent neural network. Each tick it picks one action (go home, stay, or go to a tree or bean by ID) and one signal for a shared communication array. Fed beans train nightly with PPO, and kids inherit their parent's weights. We use HPC (our own OpenMP and MPI across nodes, run through Slurm on the SciTech cluster, plus a GPU forward-pass test, report section 8) to run as many neural-network agents as the cluster allows.

## Documents

**Final submission (15 Dec):** the report is [docs/report/Group01_Part2_Final_Report.pdf](docs/report/Group01_Part2_Final_Report.pdf) (source: [report.tex](docs/report/report.tex), [REPORT.md](docs/report/REPORT.md)), the slides of the recorded presentation are [docs/slides/bean-talk-recorded.pdf](docs/slides/bean-talk-recorded.pdf), and [REPRODUCE.md](REPRODUCE.md) explains how to rerun every result. Job logs are in `results/logs/`, curated results and figures in `results/`.

| Read | For |
|---|---|
| [docs/STATUS.md](docs/STATUS.md) | What was done, with the evidence for each piece |
| [docs/report/REPORT.md](docs/report/REPORT.md) | Final report: problem, architecture, HPC implementation, methodology, results, bottlenecks, optimisation, technology exploration, conclusions |
| [docs/eurohpc/EUROHPC_PLAN.md](docs/eurohpc/EUROHPC_PLAN.md) | EuroHPC scale-up plan |
| [docs/WHAT_CAN_CHANGE.md](docs/WHAT_CAN_CHANGE.md) | What is locked, pinned, tunable or open, and how to change it |
| [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) | **The build contract:** exact rules, tests, milestones |
| [docs/BALANCING.md](docs/BALANCING.md) | How world sizes are derived, and the balance checks |
| [docs/PROJECT.md](docs/PROJECT.md) | The question, the model in plain words, the decision log, the plan |
| [AGENTS.md](AGENTS.md) | Working rules for people and AI agents in this repo |
| [Experiment findings](docs/EXPERIMENT_FINDINGS.md) | Results on communication, foraging, survival and the controls behind them |
| [REPRODUCE.md](REPRODUCE.md) | How to replay checkpoints and run your own experiments |

## Repo layout

| Path | What lives there |
|---|---|
| `src/` | C++ simulation: `core/`, `world/`, `agents/`, `comm/`, `nn/`, `mpi/`, `cuda/`, `io/` |
| `tests/` | Tests T1–T8 (IMPLEMENTATION.md section 22) and PyTorch reference vectors |
| `prototype/` | PyTorch prototype of the network and PPO; reference for the C++ |
| `third_party/` | Vendored Random123 (Philox) |
| `data/` | `default.ini`, `debug.ini`, experiment overlays in `exp/` |
| `analysis/` | `balance.py` (balance calculator), metrics and plots |
| `slurm/` | One numbered sbatch script per job |
| `env/` | Pinned modules, LibTorch version, cluster specs |
| `results/` | Curated CSVs and figures; raw job output in `results/runs/` (not committed) |
| `docs/` | Design documents, report, EuroHPC plan, slides |
| `presentation/` | **Separate:** the 24 Nov check-in deck, its live renderer and pixel art. Self-contained, shows the old model, not part of the simulation (see `presentation/README.md`) |

## Plan

| Milestone | By | Done when (details: IMPLEMENTATION.md section 24) |
|---|---|---|
| M0 Setup | 27 Nov | Env probe and LibTorch test job ran on SciTech; modules pinned; PyTorch prototype learns |
| M2 Serial | 1 Dec | Full serial simulation with LibTorch training; T1, T4–T7 pass |
| M3 OpenMP | 4 Dec | Bit-identical with threads (T2a/b); cell grid (T3); thread scaling |
| M4 MPI | 8 Dec | By-bean decomposition, bit-identical with ranks (T2c/d); 1 vs 2 nodes; profiling |
| GPU | 10 Dec | Forward pass on one GPU vs a full OpenMP node (no `nvcc` on SciTech, so PyTorch CUDA; report section 8) |
| Science | 12 Dec | Experiments as job arrays; metrics and plots |
| Final | 15 Dec | Report and EuroHPC plan in one PDF, a recorded 10-minute presentation, `REPRODUCE.md` |
| Phase 2 | after | Map strips; fully hand-written C++ training |

## Quick start

```sh
# Check a config is balanced (pure Python, no dependencies)
python3 analysis/balance.py data/default.ini data/debug.ini

# Build (on the cluster: source env/modules.sh first)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBT_TORCH=ON -DTorch_DIR=$HOME/libtorch/share/cmake/Torch
cmake --build build -j

# Run, only through Slurm on the cluster
bean_talk --config data/default.ini --config data/debug.ini --set run.seed=1
```

**Cluster rules:** build on the login node, or inside a job when using `BT_NATIVE=ON`. Run **only** through `sbatch` + `srun`. Every run writes to `results/runs/`, tagged with the git commit.

## Team

| Name | GitHub | Proposed milestone (what each member actually did: report section 11) |
|---|---|---|
| Kiril Petrovski | @Kiril-P | CUDA, Slurm |
| Ali | @Allaawii | Serial core (M2) |
| Declan | @Declamski | OpenMP (M3) |
| Javi Cruz | @javocruz | Science runs and analysis |
| Matteo | @Inventure72 | MPI (M4) |
