# Bean Talk: can neural-network agents learn to cooperate by talking, and what does it take to run them at scale?

**Short answer.** The beans' networks *can* learn a code: in a controlled two-choice game they reach 99.4% with real messages against chance when the channel is muted or shuffled. In the full colony they never did. In every colony test (30 paired maps, up to 2,000 nights, with and without predators) real messages delivered the same fruit as silence or shuffled messages, or less. A scripted test explains a large part of this: in the predator-free world, telling every bean where the nearest fruit is adds nothing (−0.2%), and with predators the most any tree message could add is about 17%. On the HPC side, one C++ code runs every bean's recurrent network and its PPO training in parallel. It uses OpenMP threads, MPI ranks (by bean, across nodes) and a many-maps MPI layer, and it gives **bit-identical results on any thread and rank count**. A cell-grid optimisation makes sensing 35× and predator work up to 300× faster at the largest world.

<!-- SCALING-SUMMARY -->

## 1. The model in one page

- **World.** A square map with fruit trees, a central City (home), beans and predators. One day is `time.ticks_per_day` ticks; at night each bean that brought food home is fed, trains and may have a child. `world.scale` = k multiplies the map area, trees, beans and predators by k at constant density (k = 1: 50 starting beans, max 160; k = 256: 12,538 starting, max 41,795).
- **Beans.** Each bean has **its own recurrent network**: an encoder (64 units), a GRU memory (64), an action head (go home, stay, go to a tree or a bean by ID) and a message head (`comm.message_bits` bits). About 35,500 parameters per bean. Each tick it senses the 3 nearest trees and predators within sight and **hears the messages of the 3 nearest beans** within range R = 12, then picks one action and one message.
- **Learning.** Starting beans imitate a scripted forager (the *instinct*, 1,000 steps). After that, each fed bean trains every night with PPO on its own day (4 epochs, clip 0.2, its own Adam). A child is an exact copy of its parent's network.
- **Predators** follow a fixed, deterministic behaviour tree (patrol, chase the loneliest visible bean, eat). They are the environment, not a variable we study.
- **Determinism is the correctness test.** All randomness is Philox4x32-10 keyed on (seed, entity, global tick, purpose, draw). Agents read the frozen snapshot S_t and write only S_{t+1}. Conflicts are settled by seeded lotteries, and floating-point sums that reach an output are taken in bean-index order. Full rules: [IMPLEMENTATION.md](../IMPLEMENTATION.md); derived sizes: [BALANCING.md](../BALANCING.md).

## 2. Where the time goes (profile)

One core, start world (scale 1), 20 days, naive sensing, from `timings.csv` and `run.json`:

| Phase | Share of the run |
|---|---:|
| Night training (LibTorch PPO, per bean) | 96.8% |
| Day forward pass (our C++ GRU) | 2.8% |
| Sensing, moves, resolution, predators, births, I/O | 0.4% |

The instinct (imitation for every starting bean) took 358 s before day 0, and a night costs about 30 ms per fed bean. **Training is the work**, so it is what the parallel design has to spread. At large scale with naive sensing the picture changes: sensing, predators and catch resolution are all-pairs, so they grow with the square of the bean count. That is why we built the cell grid (section 4).

## 3. Parallel design

| Level | Technology | What runs in parallel | Code |
|---|---|---|---|
| Inside a rank | **OpenMP** | Sensing, forward pass and moves over the rank's beans; predator decisions and catch choices; **training chunks** at night and in the instinct (32 beans per chunk, `schedule(dynamic,1)`, LibTorch held to 1 thread) | `src/core/parallel.hpp`, `src/world/sim.cpp`, `src/nn/train_torch.cpp` |
| Across ranks and nodes | **MPI by bean** | Bean b belongs to rank b mod P. Each rank senses, decides, moves and trains only its own beans. One `MPI_Allgatherv` of a 28-byte decision record per bean per tick, then the cheap resolution is replicated, so every rank holds the same S_{t+1}. Children whose owner is another rank get their parent's weights with `MPI_Isend`/`Irecv` in birth order. | `src/mpi/comm.cpp`, `src/world/sim.cpp` |
| Across maps | **MPI many-maps layer** | `MPI_Comm_split` makes G equal groups. Each group runs its own map (seed + g) with MPI-by-bean inside the group. This is how the science runs use the cluster. | `src/main.cpp` |
| Algorithm | **Cell grid** | Per-tick counting sort of beans and predators into map cells. Sensing, hearing (ring counting with an exact tie lottery) and predator chase/catch read only nearby cells. | `src/world/cells.hpp`, `src/comm/hearing.cpp` |
| Batch system | **Slurm** | One numbered script per job, `srun` with PMIx, binaries built on a compute node with `-march=native` | `slurm/04`, `50`–`53` |

**Why by bean and not map strips first.** Training is about 97% of the time and is per bean. Splitting beans evenly (cyclic ownership, so reused low indices spread out) balances the expensive part regardless of where beans stand. Almost every bean spends the night in the City, so strips would put most of them on one rank exactly when training runs. Strips with halo exchange remain the designed phase-2 comparison ([IMPLEMENTATION.md 20.5](../IMPLEMENTATION.md)). They are not built.

**Determinism across decompositions** (test T2/T3, `tests/t2_determinism.sh`, run on SciTech with the MPI build). Debug world, 3 predators, training on: 1×1, 1×4, 2×2 and 4×1 ranks×threads, grid sensing on 4×1 and 2×2, and two maps in one job. Every pair must give identical `days.csv` and final weights hash.

<!-- T2-RESULTS -->

## 4. Optimisation with evidence: the cell grid

Naive sensing checks every pair of beans, and so does the predators' search for the loneliest bean and the catch check. The grid gives **identical** outputs (same `comm.csv` of 4.6 M rows, `days.csv` and weights hash at scale 1, 16, 64 and 256) and removes the quadratic term:

| Scale 256, one day, 32 threads | Naive | Grid | Speedup |
|---|---:|---:|---:|
| Sensing (sight + hearing) | 93.5 s | 2.68 s | 35× |
| Predators (decide + move) | 47.5 s | 0.16 s | 300× |
| Catch resolution | 34.2 s | 1.45 s | 24× |
| Forward pass (unchanged) | 18.4 s | 18.4 s | 1× |

The hard part was keeping the exact hearing rule. A bean hears its N nearest beans, with ties at the cut-off distance settled by a seeded lottery over the tied beans in index order. At dawn thousands of beans share the City cell. The grid counts beans ring by ring to find the cut-off. When the tied ring is huge, it runs the lottery over a *virtual* sorted list, finding each drawn position by binary search over the ring's per-cell lists. So it takes the same draws and gets the same answer without copying thousands of beans per listener.

<!-- GRID-AT-SCALE-16 -->

## 5. Scaling

All runs on SciTech nodes (2 × AMD EPYC 9745/9755, 2 hardware threads per core). Our per-user limit is 128 hardware threads, so **"CPUs" below are hardware threads**, and 64 CPUs are 32 physical cores with SMT. Every run is the starting instinct plus 2 days and nights with training on, grid sensing. Times are the slowest rank's.

<!-- STRONG-OMP -->

<!-- STRONG-MPI -->

<!-- WEAK -->

## 6. The research question

### 6.1 Can the networks learn a code at all? Yes.

Two-choice game (one bean sees which of two choices pays, the other chooses from one bit, shared reward), full-size networks, PPO: **99.40%** correct with real messages, **49.94%** muted and **51.32%** shuffled (learning rate 0.003, discount 0). With the default PPO settings it stayed at chance (49.85%). Source: [EXPERIMENT_FINDINGS.md](../EXPERIMENT_FINDINGS.md).

### 6.2 Did colonies learn useful communication? No, in every setting we tried.

| Study (30 paired maps unless stated) | Real vs silence |
|---|---|
| Colony with predators, 100 nights | **−763 fruit** per colony [−1,317, −141]; survival difference not significant |
| More experience per update (16 rollouts) | +930 fruit from more data, but real ≈ shuffled at night 100 |
| Midday + nightly training | +30.4 nights survival from the schedule; too few surviving pairs for the channel test |
| Predator-free, 2,000 nights | real −1.60 fruit/day vs silence, +0.45 vs shuffle (10 survivors) |
| Automatic return, 2,000 nights (27/30 alive in both arms) | real 18.115, muted 18.104, shuffled 18.067 fruit/day: **no difference** |
| Training on the last 5 days (2 seeds, no predators) | stops PPO from eroding the instinct (117 vs 101 beans; frozen 124) and halves fruit lost at day end, but no talk benefit |

**New run with the HPC code: 30 maps in one MPI job** ([results/maps-talk-42561](../../results/maps-talk-42561/README.md)). We used `parallel.maps = 30`: 30 ranks × 4 threads on one node, one map per rank group. Default world, 3 predators, 100 days, training on. The same 30 maps were then trained silent from day 0. Each arm took about 7 minutes of wall time. The same work on one core would take several hours.

| Paired by map (95% bootstrap) | Talk | No talk | Difference |
|---|---:|---:|---:|
| Nights survived | 81.4 | 73.6 | +7.8 [−6.0, +21.3] |
| Fruit per bean-day | 0.984 | 0.985 | −0.001 [−0.006, +0.004] |
| Caught per 100 bean-days | 20.45 | 18.81 | +1.64 [−0.55, +3.95] |

We also measured how much the messages say about the sender (mutual information, most informative bit). It rose with training: being in the City 0.017 → 0.036 bits, carrying 0.002 → 0.013 bits. So training does reach the message head. But the signals stay at hundredths of a bit and listeners don't turn them into fruit or safety.

### 6.3 Why not? What information is worth in this world

We ran the scripted forager on 30 fresh maps × 5 days, with sight only and again with a perfect "nearest tree with fruit" message every tick. Same maps, same draws, nothing learns ([results/info-value](../../results/info-value/README.md)):

| World | Sight only | Informed | Gain [95% CI] |
|---|---:|---:|---:|
| No predators | 101.6 | 101.4 | −0.2% [−4%, +3%] |
| Uneven fruit, no predators | 97.3 | 94.5 | −2.9% [−7%, +1%] |
| 3 predators | 75.7 | 88.6 | **+17.1%** [+12%, +22%] (caught 7.3 → 4.6/day) |
| 6 predators | 61.6 | 72.3 | **+17.3%** [+9%, +25%] |

**In the predator-free world there was nothing to learn.** Beans find fruit on their own as fast as they could be told. With predators the ceiling is real but modest. The learning problem is also harder there: the reward is shared only through survival, colonies die early, and a code has to emerge among ~50 beans that each train alone on one day of their own experience. The networks can learn a code when the task needs one (6.1). The colony task, as designed, barely needs one.

### 6.4 What we would change

Make information valuable before asking agents to learn to share it: patchy, short-lived fruit beyond sight, or predators that only some beans can see. Then reward the colony rather than the individual, and keep the multi-day training data (section 6.2 last row), because one day of experience per update is too noisy for PPO.

## 7. Technology matrix

| Technology | Tested | In the final application | Role and observation |
|---|---|---|---|
| Slurm (`sbatch` + `srun`, PMIx) | yes | yes | Every run; numbered scripts in `slurm/`; per-user cap 128 CPUs and 2 GPUs |
| OpenMP | yes | yes | Day phases, predators, training chunks, instinct; LibTorch pinned to 1 thread so our threads don't oversubscribe |
| MPI (Open MPI 4.1.6) | yes | yes | By-bean decomposition across nodes (`Allgatherv`, `Allreduce`, `Isend/Irecv`) and the many-maps layer (`Comm_split`) |
| LibTorch 2.5.1 (CPU) | yes | yes | Gradients only, for PPO and the instinct, in chunks; our own forward pass by day; `ATEN_CPU_CAPABILITY=default` for bit-identical results across nodes |
| Philox4x32-10 counter RNG | yes | yes | Makes results independent of thread and rank count |
| CUDA | probed | no | <!-- CUDA-NOTE --> |
| Profilers | timers | yes | Per-phase wall timers (max over ranks) in every `timings.csv`; `sacct` for job totals |

## 8. Limits and honest caveats

- Training stays on the CPU. GPU training would not be bit-identical to CPU, and the forward pass the GPU could take is about 3% of the time.
- Map strips with halo exchange are designed (IMPLEMENTATION.md 20.5) but not built. By-bean already spans nodes and balances the training.
- The replicated resolution and the per-tick all-gather are the serial and communication parts that limit MPI scaling at small worlds (section 5).
- The colony science used up to 30 maps per arm. Its confidence intervals are paired map bootstraps. The history-days runs had only 2 seeds.

## 9. Reproduce

Build and test on a compute node: `sbatch slurm/04_build_mpi.sbatch` (ctest plus `tests/t2_determinism.sh`). Scaling: `slurm/50_omp_scaling.sbatch`, `51_mpi_scaling.sbatch`, `53_weak_scaling.sbatch`, analysed with `python analysis/scaling.py <run folders> --out <dir>` (`--weak` for 53). Many maps: `slurm/52_maps_talk.sbatch`, analysed with `analysis/paired.py`. Earlier science: [REPRODUCE.md](../../REPRODUCE.md).
