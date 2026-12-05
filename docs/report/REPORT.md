# Bean Talk: can neural-network agents learn to cooperate by talking, and what does it take to run them at scale?

**Summary.** Every bean (agent) is driven by its own recurrent network and trains with PPO. The networks *can* learn a code: in a two-choice game they reach 99.4% with real messages against chance with muted or shuffled ones. In the colony they never did. The last test was 480 colonies with predators: talk vs silence × two reward settings, 120 maps each. Talking never improved survival or food, and information turns out to be worth at most 17% in this world. On the HPC side, one C++ code runs every bean's network and training with OpenMP, MPI by bean across nodes, and a many-maps MPI layer, with **bit-identical results on any thread, rank and node count**. On one SciTech node training is **23.2× faster on 64 hardware threads**. Memory per rank falls as 1/P (17.4 → 3.6 GiB on 8 ranks). After we found and fixed a 10 ms delay in Open MPI's TCP path, **training on 2 nodes is 5.6× faster than 1 × 16 threads, the fastest layout we measured**. Detailed tables for every number are in `results/` (linked below); how to rerun them is in [REPRODUCE.md](../../REPRODUCE.md).

## 1. The application

- **World.** A square map with fruit trees, a central City, beans and predators. A day is `time.ticks_per_day` ticks. At night every bean that brought fruit home is fed, trains and may have a child. `world.scale` = k multiplies area, trees, beans and predators by k (k = 1: 50 starting beans; k = 256: 12,538 starting, up to 41,795).
- **Beans.** Each has its own network (encoder 64, GRU memory 64, action head, message head; about 35,500 weights). Each tick it sees the 3 nearest trees and predators, hears the 16-bit messages of the 3 nearest beans, and picks an action (go home, stay, go to a tree or bean) and a message.
- **Learning.** Starting beans imitate a scripted forager (the *instinct*). Then each fed bean trains every night with PPO on its own day. A child copies its parent's network. Predators follow a fixed behaviour tree.
- **Determinism is the correctness test.** All randomness is Philox4x32-10, keyed on (seed, entity, tick, purpose, draw). Agents read a frozen snapshot and write the next one, conflicts are seeded lotteries, and output sums run in bean order. Full rules: [IMPLEMENTATION.md](../IMPLEMENTATION.md).

## 2. Serial baseline and profile

One core through Slurm, scale 1, 20 days (per-phase timers in `timings.csv`):

| Phase | Share of the run |
|---|---:|
| Night training (LibTorch PPO, per bean) | 96.8% |
| Day forward pass (our C++ GRU) | 2.8% |
| Sensing, moves, resolution, predators, births, I/O | 0.4% |

The instinct took 358 s, and a night costs about 30 ms per fed bean. **Training is the work**, so the design spreads training first. At large scale, the all-pairs sensing, predator search and catch checks grow with the square of the bean count. This is the second bottleneck, fixed in section 4.1.

## 3. Parallel design

| Level | Technology | What runs in parallel |
|---|---|---|
| Inside a rank | **OpenMP** | Sensing, forward pass and moves over the rank's beans; predators; **training in chunks** of `ppo.train_chunk` beans (`schedule(dynamic,1)`, LibTorch held to 1 thread per chunk) |
| Across ranks and nodes | **MPI by bean** | Bean b on rank b mod P. Each rank senses, decides and trains its own beans. One `MPI_Allgatherv` of a 28-byte decision per bean per tick, then the cheap resolution is replicated. A child's weights go to its owner with `Isend/Irecv` |
| Across maps | **MPI many maps** | `MPI_Comm_split` runs G independent maps in one job, each with MPI by bean inside |
| Algorithm | **Cell grid** | Beans and predators are sorted into cells each tick; sensing, hearing and the predator chase read only nearby cells |
| Memory | **Owned-only storage** | A rank stores weights, Adam state and day logs only for its own beans |
| Batch | **Slurm** | One numbered `sbatch` script per job, `srun` with PMIx, built on a compute node with `-march=native` |

**Why split by bean and not by map strips.** Training is 97% of the time and is per bean, and cyclic ownership balances it wherever beans stand. At night almost every bean is in the City, so strips would put them all on one rank exactly when training runs. Strips with halo exchange are designed (IMPLEMENTATION.md 20.5) but not built.

**Determinism across decompositions** (`tests/t2_determinism.sh`, jobs 42585 and 42609, after all 15 `ctest` tests pass). We ran a 10-day colony with 147 births and 121 catches on 1×1, 1×4, 2×2 and 4×1 ranks×threads, with grid sensing on 4×1 and 2×2, and as 2 maps in one job. Every run gave the same `days.csv` and weights hash (`f302aa18fdf27a2c`). Every scaling sweep below repeats the check on the big worlds, up to 8 ranks on 2 nodes.

## 4. Optimisations, each with evidence

All on SciTech (2 × AMD EPYC 9745/9755 per node, 2 hardware threads per core). Our limit is 128 hardware threads, so **"CPUs" are hardware threads** and 64 CPUs are 32 cores with SMT. Every optimisation gives the same weights hash as before.

**4.1 Cell grid** (job 42584; scale 256, 12,538 beans, one 410-tick day, 64 threads). The exact hearing rule had to survive it. Ties at the cut-off distance go to a seeded lottery, and at dawn thousands of beans share the City cell, so the grid runs the lottery over a *virtual* sorted list. It makes the same draws without copying beans.

| | Sensing | Predators | Catch resolution | Whole day |
|---|---:|---:|---:|---:|
| All pairs | 34.8 s | 17.3 s | 1.7 s | 66.3 s |
| Cell grid | 2.2 s | 1.2 s | 1.4 s | **16.2 s** |

**4.2 Training chunk size** (jobs 42584, 42605). With 32 beans per chunk, 783 beans make only 25 chunks, so threads ran out of work. With 8 there are 98 chunks. Training at 64 threads went from **7.9× to 21.7×**. At 32 threads the instinct took 38.5 / 12.1 / 10.5 / 9.9 / 19.9 s for chunks of 1 / 4 / 8 / 16 / 64. Small chunks lose batched matrix products and large ones run out of parallel work. Results don't depend on the chunk (test T5).

**4.3 Owned-only memory** (job 42610; scale 64). At first every rank stored all beans' weights, Adam state and logs, so more ranks never let a bigger world fit. Now a rank stores only its own beans: about 1.6 GiB + 15.8 GiB ÷ P per rank.

| Ranks | 1 | 2 | 4 | 8 (2 nodes) |
|---|---:|---:|---:|---:|
| Before, GiB per rank | 17.4 | 17.4 | 17.4 | 17.4 |
| After, GiB per rank | 17.4 | 9.5 | 5.5 | **3.6** |

**4.4 The network across nodes** (jobs 42826–42846, `results/scaling/netprobe-42846`). On 2 nodes the per-tick all-gather took 69 s of a 74 s day (169 ms per tick), yet the nodes ping in 0.065 ms. A 2-rank benchmark of one tick's exchange (`MPI_Allgather` + `MPI_Allgatherv`) found two causes. Every call took exactly 10 ms, because Open MPI progresses TCP on a 10 ms event tick by default (`mpi_event_tick_rate`). And it used the routed default network (ping 0.6 ms) rather than the direct one. `env/modules.sh` now sets a 1 µs tick and leaves out the default-route network in multi-node jobs:

| 2 ranks on 2 nodes, one tick's exchange | 8 B | 351 kB (scale 256) |
|---|---:|---:|
| Before | 10.0 ms | 9.7 ms |
| After | **0.05 ms** | **0.26 ms** |

Two more cluster problems were found and fixed the same way. Open MPI's PSM3 path hung in `MPI_Init`, so we use the TCP path. Thread pinning put every thread on one core, because LibTorch ships its own OpenMP runtime, so we don't pin.

## 5. Scaling

**5.1 OpenMP strong scaling on one node** (jobs 42584, 42605). Training is the instinct at scale 16 (783 beans, chunk 8). Day phases are one day at scale 256 (12,538 beans).

| Threads | 1 | 2 | 4 | 8 | 16 | 32 | 64 (SMT) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training time | 217.9 s | 108.3 s | 54.7 s | 29.1 s | 16.4 s | 10.5 s | 9.4 s |
| Training speedup | 1.0 | 2.0 | 4.0 | 7.5 | 13.3 | 20.8 | **23.2** |
| Day time | 93.7 s | 48.3 s | 24.5 s | 14.1 s | 11.7 s | 10.7 s | 16.2 s |
| Day speedup | 1.0 | 1.9 | 3.8 | 6.7 | 8.0 | 8.7 | 5.8 |

<img src="../../results/scaling/chunk-42605/chunk8/scaling.png" width="640" alt="OpenMP training speedup and efficiency, chunk 8">

*Figure 1. OpenMP training on one node, 8 beans per chunk (job 42605): speedup (log scale, dashed = ideal) and whole-run efficiency.*

Sensing and predators keep scaling, but the forward pass stops at about 8 threads. Each tick it reads every live bean's weights (about 164 kB each, about 1.8 GB per tick here) for about 0.5 flop per byte. That is about 87 GB/s at 32 threads, so it is limited by moving weights, not by arithmetic. It stays below the node's peak bandwidth: each bean is a chain of small 64-wide products on one thread, the weights sit on the socket that first wrote them, and threads can't be pinned. We did not profile this further.

**5.2 MPI strong scaling** (jobs 42611, 42883). Training at scale 64 (3,135 beans), day phases at scale 256. 16 threads per rank; the 2-node rows use the network fix of 4.4.

| Ranks × threads | CPUs | Nodes | Training | Speedup | Day | Speedup | All-gather |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 × 16 | 16 | 1 | 120.2 s | 1.00 | 15.4 s | 1.00 | 0.1 s |
| 2 × 16 | 32 | 1 | 49.9 s | 2.41 | 15.6 s | 0.99 | 0.9 s |
| 4 × 16 | 64 | 1 | 39.0 s | 3.09 | 13.0 s | 1.18 | 1.8 s |
| 1 × 64 | 64 | 1 | 40.1 s | 3.00 | 10.0 s | 1.54 | 0.2 s |
| 8 × 16 (before the fix: 161.4 s, 73.9 s) | 128 | 2 | **21.5 s** | **5.59** | 33.6 s | 0.46 | 15.3 s |
| 2 × 64 | 128 | 2 | 31.1 s | 3.87 | 30.9 s | 0.50 | 13.8 s |

- **Training scales with ranks and across nodes.** 1 → 2 ranks is 2.4×, better than linear, because each rank's weights and logs halve and more stay in cache. 8 ranks on 2 nodes are 1.8× faster than the best one-node layout. Over the whole run that is 5.3× on 8× the CPUs, an efficiency of 0.67.
- **Day phases don't gain from more ranks.** On one node the ranks share one memory system, while the all-gather and the replicated resolution grow. On 2 nodes the fix cut the day from 73.9 s to 33.6 s. It is still slower than one node: the all-gather waits about 37 ms per tick, which includes waiting for the slowest rank on nodes shared with other jobs. We did not isolate this further. Days are a few percent of a run and training about 97%, so the layout that trains fastest is the one to use.

**5.3 Weak scaling** (job 42612). World scale = CPUs. Efficiency is the cost per unit of work at 1 CPU divided by the cost at N CPUs.

| CPUs (layout) | 1 (1×1) | 4 (1×4) | 16 (1×16) | 64 (4×16) | 100 (5×20, 2 nodes, before the fix) |
|---|---:|---:|---:|---:|---:|
| Starting beans | 50 | 196 | 783 | 3,135 | 4,898 |
| Training efficiency | 1.00 | 0.89 | 0.56 | 0.78 | 0.13 |
| Day efficiency (per bean-tick) | 1.00 | 0.75 | 0.36 | 0.18 | 0.00 |

<img src="../../results/scaling/weak-42612/weak_scaling.png" width="360" alt="Weak scaling efficiency">

*Figure 2. Weak scaling efficiency (job 42612); the last point is 2 nodes, before the network fix.*

On one node training keeps 0.56–0.89, better with 4 ranks than with 16 threads in one rank. Day efficiency falls because more threads share one memory system (5.1). The 2-node point predates the network fix and was not re-run.

**Sensitivity.** Problem size: 50 to 12,538 starting beans (5.3, 4.1). Decomposition: ranks × threads at a fixed CPU count (5.2). Chunk size: 1 to 64 (4.2). Reward weight: 0.5 vs 0.9 (6.2). Grid vs all pairs (4.1).

## 6. The research question

**6.1 Can the networks learn a code? Yes.** In a two-choice game, one bean sees which choice pays and the other chooses from one bit, with a shared reward. Full-size networks with PPO reach **99.40%** with real messages, against 49.94% muted and 51.32% shuffled ([EXPERIMENT_FINDINGS.md](../EXPERIMENT_FINDINGS.md)).

**6.2 Did colonies learn useful communication? No, in every setting.** Earlier studies (30 paired maps each) all found real messages equal to silence or shuffled messages, or worse. With predators over 100 nights: −763 fruit [−1,317, −141]. Predator-free over 2,000 nights, with automatic return: 18.115 vs 18.104 vs 18.067 fruit per day. With more experience per update, real ≈ shuffled. With the HPC code, 30 maps in one MPI job (`parallel.maps = 30`, 4 min 49 s per arm, [maps-talk-42561](../../results/maps-talk-42561/README.md)) hinted at +7.8 nights survival [−6.0, +21.3]. Since information pays only with predators (6.3), we tested that hint properly: **480 colonies** with predators, talk vs no talk, with `reward.teamwork_weight` 0.5 (default) and 0.9 (reward mostly the colony's). That is 120 maps per cell, run as 16 job steps of 30 maps in 1 h 12 min on 120 CPUs ([talk-teamwork-42823](../../results/talk-teamwork-42823/README.md)). Seeds 1–30 reproduce the 30-map run exactly.

| Talk − no talk, paired by map (95% bootstrap) | Teamwork 0.5 | Teamwork 0.9 |
|---|---:|---:|
| Nights survived (of 100) | −1.4 [−9.1, +6.1] | −5.7 [−12.9, +1.5] |
| Lifetime fruit delivered | **−293 [−558, −24]** | −187 [−462, +82] |
| Fruit per bean-day | −0.002 [−0.005, +0.000] | −0.002 [−0.005, +0.001] |

<img src="../../results/talk-teamwork-42823/paired-tw05/outcomes.png" width="440" alt="Survival, food per bean and population, talk vs no talk">

*Figure 3. 120 paired colonies at teamwork 0.5 (job 42823): share of colonies alive, fruit per bean, and population against the ceiling, talk vs no talk.*

With 4× the maps the survival hint disappears. The only significant difference goes against talking: talking colonies stay slightly smaller, while foraging per bean is the same. A colony-weighted reward doesn't change this. The messages carry only hundredths of a bit about the sender (0.036 bits about being in the City by day 90, 0.033 at 0.9), and listeners don't turn them into fruit or safety.

**6.3 Why not: what information is worth here.** We gave a scripted forager a perfect "nearest tree with fruit" message on 30 maps, with the same draws and nothing learning ([info-value](../../results/info-value/README.md)). Fruit delivered changed by −0.2% [−4, +3] without predators and by **+17%** with 3 or 6 predators. Without predators there was nothing to learn, and with them the ceiling is modest. So the networks learn a code when the task needs one (6.1), and the colony task, as designed, barely needs one. **What we would change:** make information valuable first (fruit that is patchy and short-lived beyond sight, or predators only some beans can see). Rewarding the colony more did not help on its own.

## 7. Technology matrix

| Technology | Tested | In the final app | Role and observation |
|---|---|---|---|
| Slurm (`sbatch`, `srun`, PMIx) | yes | yes | Every run, one numbered script per job; per-user cap 128 CPUs, 2 GPUs |
| OpenMP | yes | yes | Day phases, predators, training chunks; 23.2× training on one node |
| MPI (Open MPI 4.1.6) | yes | yes | By bean across nodes (`Allgatherv`, `Allreduce`, `Isend/Irecv`) and many maps (`Comm_split`); 5.6× training on 2 nodes after the network fix |
| LibTorch 2.5.1 (CPU) | yes | yes | Gradients for PPO and the instinct, in chunks; our own forward pass by day; `ATEN_CPU_CAPABILITY=default` for bit-identical maths |
| Philox4x32-10 RNG | yes | yes | Results independent of thread, rank and node count |
| CUDA | probed | no | The GPU node (RTX PRO 6000) has no CUDA compiler and EESSI no CUDA module (job 42551), so the forward kernel was not built. It is the right target: the forward pass is bandwidth-bound (5.1) |
| Profiling | yes | yes | Per-phase timers (slowest rank) in every `timings.csv`, peak memory per rank (`/usr/bin/time`), an MPI micro-benchmark (4.4), `sacct` |

## 8. Limits

- Training stays on the CPU, because GPU training would not be bit-identical. The forward pass a GPU could take is about 3% of a run.
- Map strips with halo exchange are designed but not built.
- Day phases at the largest world don't speed up across nodes (5.2), and the 2-node weak-scaling point predates the network fix.
- Threads are unpinned (LibTorch's OpenMP runtime), which costs the bandwidth-bound forward pass.
- Colony results use 30 to 120 maps per arm with paired map bootstraps. The two-choice game and the early studies come from Matteo's runs ([EXPERIMENT_FINDINGS.md](../EXPERIMENT_FINDINGS.md)).

## 9. Reproduce

`sbatch slurm/04_build_mpi.sbatch` builds on a compute node and runs every test, including the determinism test. The scaling jobs are `slurm/50`, `51`, `53`, `54`, `55` and `57`; the many-maps science is `52` and `56`. They are analysed with `analysis/scaling.py`, `talk_outcomes.py`, `paired.py` and `message_info.py`. Step by step: [REPRODUCE.md](../../REPRODUCE.md).
