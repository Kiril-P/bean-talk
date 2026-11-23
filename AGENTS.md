# Working context for this repo

Read this before changing anything.

## What the project is

Bean Talk: a C++ agent simulation for an HPC course. Spec in `docs/spec.md`; open questions and their current placeholder answers in `docs/decisions.md`. When a decision is made, update the Answer column there and the matching value in `data/default.ini`.

## Rules that must not break

- **Determinism is the correctness test.** All randomness comes from a counter-based RNG keyed on `(seed, agent_id, tick)`. A run must give identical output on 1 core or 64, serial, OpenMP or MPI. Never use `rand()`, `std::random_device`, a shared `std::mt19937`, or anything that depends on thread or rank order.
- **Double-buffered state.** Agents read the frozen previous-tick snapshot and write only to the next one. Conflicts are resolved by a seeded lottery, never by agent ID or iteration order.
- **Every simulation parameter is a config value** in `data/*.ini`, never a hard-coded number.
- **Ranking is a plug-in** (random, food brought, communication-chain score) selected by config.
- **Nothing heavy on the login node.** Every run goes through `sbatch` with `srun`, one script per experiment in `slurm/`.
- **Outputs are tagged with the git commit** and land in `results/runs/`. Large outputs are not committed.

## Code layout

- `src/world/` grid, City, trees, Evil Lair, snapshot double buffer
- `src/agents/` beans, predators, genomes, rule order
- `src/comm/` communication array, listener selection (closest N within R), Hamming decode
- `src/mpi/` strip decomposition, halo exchange, migration, day-end gather
- `src/cuda/` GPU decide kernel (side experiment)
- `analysis/` Python metrics and plots from the CSV logs

## Git

- Small commits with plain messages. Commit authors are team members only: no AI co-author trailers or "generated with" lines in commits or PRs.
- Branch per feature, PR into `main`.
