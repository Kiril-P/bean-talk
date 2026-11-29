# Working context for this repo

Read this before changing anything. It applies to every person and every AI agent working here.

## Read these first, in this order

1. **[docs/WHAT_CAN_CHANGE.md](docs/WHAT_CAN_CHANGE.md)**: which rules are 🔒 LOCKED, 📌 PINNED, 🎛️ TUNABLE or ❓ OPEN, and how each may be changed.
2. **[docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md)**: the build contract. Exact rules for geometry, tick order, sensing, network, training, RNG, MPI, outputs and tests. **Code follows this file to the letter.**
3. **[docs/BALANCING.md](docs/BALANCING.md)**: the formulas that derive the world's sizes (`auto` config values) and the checks.
4. **[docs/PROJECT.md](docs/PROJECT.md)**: the question, the model in plain words, the reasons, the decision log, open questions and the plan.

`presentation/` is the check-in deck, a separate project inside this repo with its own README; it shows an **old model** and is never built from or changed as part of the simulation.

## What the project is

Bean Talk is a C++ agent simulation for an HPC course. Research question: **can agents learn to cooperate via communication?**

Every bean is driven by its own **recurrent** neural network. Each tick it picks one action (go home, stay, go to a tree or bean by ID) and one signal. Each bean trains only at night in the City, with PPO (feed → train → births), and kids are exact copies of their parent's network. Predators are a fixed, deterministic behaviour tree, not a variable we study.

## How to work here (no divergence)

- **Implement exactly what IMPLEMENTATION.md says.** Don't add features, change rules, rename config keys or pick a "better" algorithm while implementing. If a rule is unclear, missing or seems wrong, **stop and ask the team** (or the user driving you). Don't guess.
- **Check the label** in WHAT_CAN_CHANGE.md before changing any rule. LOCKED and PINNED rules are never changed on your own initiative.
- **One change, all places.** A rule change updates IMPLEMENTATION.md, WHAT_CAN_CHANGE.md, the PROJECT.md decision log, the config and the code in **one pull request**. A formula change also updates BALANCING.md and `analysis/balance.py`.
- **When you recommend something, recommend one best option and say why.** The team are not ML experts; an unranked list of options isn't helpful.
- **Flag anything that weakens memory or communication**, even when it's allowed. Memory and communication are the point of the project.
- **Never make the work lighter.** No smaller networks, dropped parallel technologies or compute shortcuts to save effort. HPC comes first: as many neural-network agents as possible, with our own OpenMP, MPI and CUDA code.

## Rules that must not break

- **Determinism is the correctness test.** All randomness comes from Philox4x32-10, keyed on the seed, with the counter (entity, global tick, purpose, draw index) (IMPLEMENTATION.md section 5). The same binary must give bit-identical `days.csv` and weights hash on 1 thread, 4 threads, 2 ranks × 2 threads and 4 ranks. Never use `rand()`, `std::random_device`, `<random>` engines or LibTorch's RNG, and never let anything depend on thread or rank order. Floating-point sums that reach an output are done in bean-index order. Never compile with `-ffast-math`.
- **Double-buffered state.** Agents read the frozen snapshot of the previous tick and write only to the next one. Conflicts are resolved by seeded lotteries, never by agent ID or iteration order.
- **Every simulation number is a config value** in `data/*.ini`, never hard-coded. Values written `auto` are derived by the formulas in `docs/BALANCING.md`. The C++ start-up, `analysis/balance.py` and that file must agree, and every committed config must pass `python3 analysis/balance.py data/default.ini [overlays]`.
- **The memory (GRU) layer is never removed or bypassed.**
- **Ranking is a plug-in** (random as the main setting; food, talk and chain as extras), chosen by config.
- **Nothing heavy on the login node.** Every run goes through `sbatch` with `srun`, one numbered script per job in `slurm/`. Build with `BT_NATIVE=ON` only inside a job on a compute node.
- **Outputs are tagged with the git commit** and land in `results/runs/` (not committed).

## Code layout

IMPLEMENTATION.md section 23 is the authority. In short:
- `src/core/`: config, RNG, IDs, hashing
- `src/world/`: grid, City, trees, lairs, double buffer, tick driver
- `src/agents/`: bean sensing, inputs, actions, movement; predator behaviour tree; catches
- `src/comm/`: messages, hearing rule
- `src/nn/`: weights, our forward pass, LibTorch PPO training in chunks
- `src/mpi/`: by-bean decomposition (strips later)
- `src/cuda/`: forward kernel
- `src/io/`: outputs and timers
- `tests/`: T1–T8
- `prototype/`: the PyTorch reference
- `analysis/`: `balance.py`, metrics, plots

## Git

- Small commits with plain messages. Commit authors are team members only: no AI co-author trailers or "generated with" lines in commits or PRs.
- Branch per feature, PR into `main`.
