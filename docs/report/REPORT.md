# Bean Talk: can neural-network agents learn to cooperate by talking, and what does it take to run them at scale?

**Repository:** https://github.com/Kiril-P/bean-talk (tag `final-report`). How to rerun everything: [REPRODUCE.md](https://github.com/Kiril-P/bean-talk/blob/main/REPRODUCE.md); job logs: `results/logs/`.

**Summary.** Every bean (agent) is driven by its own recurrent network and trains with PPO. The networks *can* learn a code: in a two-choice game they reach 99.4% with real messages, against chance when the messages are muted or shuffled. In the colony they never did. Our last test was 480 colonies with predators, talk vs silence under two reward settings, 120 maps each: talking never improved survival or food, and information turns out to be worth at most 17% in this world. On the HPC side, one C++ code runs every bean's network and training with OpenMP, MPI by bean across nodes and a many-maps MPI layer, with **bit-identical results on any thread, rank and node count**. On one SciTech node training is **23.2× faster on 64 hardware threads**. Memory per rank falls as 1/P (17.4 → 3.6 GiB on 8 ranks). After we found and fixed a 10 ms delay in Open MPI's TCP path, **training on 2 nodes is 5.6× faster than 1 × 16 threads, the fastest layout we measured**. On one GPU the day's forward pass is **about 10× faster** than on 32 CPU threads, but it isn't bit-identical to the CPU and is under 2% of a run, so it stays on the CPU.

## 1. Problem and motivation

Can agents that each learn on their own discover that talking helps the group? To give communication a fair chance, every agent needs its own network with memory, trained on its own experience, in colonies large enough for messages to matter. That is the HPC problem: thousands of different small networks, each trained every night, which no framework batches for us. At scale 256 a colony starts with 12,538 beans and can grow to 41,795, each with 41,194 weights. Answering the question also needs many independent colonies per setting, so the job runs both very large worlds and large ensembles of small ones.

**Objectives.** (1) Answer the research question with paired, many-map experiments. (2) Run as many learning agents as possible with our own OpenMP and MPI code across nodes, with results that are bit-identical on any layout. (3) Measure where the time goes, optimise it, and explore a GPU as an additional technology.

## 2. Architecture

- **World.** A square map with fruit trees, a central City, beans and predators. A day is `time.ticks_per_day` ticks. At night every bean that brought fruit home is fed, trains and may have a child. `world.scale` = k multiplies area, trees, beans and predators by k (k = 1: 50 starting beans).
- **Beans.** Each has its own network (encoder 64, GRU memory 64, action head, message head; 35,500 weights at scale 1). Each tick it sees the 3 nearest trees and predators, hears the messages of the 3 nearest beans, and picks an action (go home, stay, go to a tree or bean) and a message.
- **Learning.** Starting beans imitate a scripted forager (the *instinct*). Then each fed bean trains every night with PPO on its own day (LibTorch). A child copies its parent's network. Predators follow a fixed behaviour tree.
- **Determinism is the correctness test.** All randomness is Philox4x32-10, keyed on (seed, entity, tick, purpose, draw). Agents read a frozen snapshot and write the next one, conflicts are settled by seeded lotteries, and output sums run in bean order. Full rules: [IMPLEMENTATION.md](https://github.com/Kiril-P/bean-talk/blob/main/docs/IMPLEMENTATION.md).

## 3. HPC implementation

| Level | Technology | What runs in parallel |
|---|---|---|
| Inside a rank | **OpenMP** | Sensing, forward pass and moves over the rank's beans; predators; **training in chunks** of `ppo.train_chunk` beans (`schedule(dynamic,1)`, LibTorch held to 1 thread per chunk) |
| Across ranks and nodes | **MPI by bean** | Bean b on rank b mod P. Each rank senses, decides and trains its own beans. One `MPI_Allgatherv` of a 28-byte decision per bean per tick, then the cheap resolution is replicated. A child's weights go to its owner with `Isend/Irecv` |
| Across maps | **MPI many maps** | `MPI_Comm_split` runs G independent maps in one job, each with MPI by bean inside |
| Algorithm | **Cell grid** | Beans and predators are sorted into cells each tick; sensing, hearing and the chase read only nearby cells |
| Memory | **Owned-only storage** | A rank stores weights, Adam state and day logs only for its own beans |
| Batch | **Slurm** | One numbered `sbatch` script per job, `srun` with PMIx, built on a compute node |

**Slurm execution.** Every run is one numbered script in `slurm/` (00–61), submitted with `sbatch` and launched with `srun` (PMIx); nothing runs on the login node. `env/modules.sh` loads the toolchain and the MPI settings (7.4) in every job. The binary is built inside a job on a compute node (`slurm/04_build_mpi.sbatch`), which also runs all tests. A hybrid run asks for ranks with `--ntasks` and threads with `--cpus-per-task`, and sets `OMP_NUM_THREADS` to match; for example, the 2-node scaling uses `--nodes=2 --ntasks-per-node=4 --cpus-per-task=16`. A scaling script runs each layout as its own `srun` step inside one allocation, so all layouts share the same nodes and binary. The 480-colony study is one job of 16 steps on 120 CPUs: each step is 30 ranks × 4 threads with `parallel.maps = 30`, one map per rank. Every run writes the git commit, the resolved config and its timings next to its results.

**Why split by bean and not by map strips.** Training dominates and is per bean, and cyclic ownership balances it wherever beans stand. At night almost every bean is in the City, so strips would put them all on one rank exactly when training runs. Strips with halo exchange are designed (IMPLEMENTATION.md 20.5) but not built.

**Determinism across decompositions** (`tests/t2_determinism.sh`, jobs 42585 and 42609, after all 15 `ctest` tests pass). A 10-day colony with 147 births and 121 catches gave the same `days.csv` and weights hash (`f302aa18fdf27a2c`) on 1×1, 1×4, 2×2 and 4×1 ranks × threads, with grid sensing, and as 2 maps in one job. Every scaling sweep repeats the check on the big worlds, up to 8 ranks on 2 nodes.

## 4. Experimental methodology

- **Machine.** SciTech: three nodes, each 2 × AMD EPYC 9755 or 9745 (up to 2 × 128 cores, AVX-512, 32 MB L3 per CCD), 406–756 GB RAM, 1–2 NVIDIA RTX 6000-class GPUs; nodes talk over TCP (7.4); Slurm partitions `cpu`, `gpu` and `interactive`. Our per-user limit was 128 hardware threads, so **"CPUs" are hardware threads** and 64 CPUs are 32 cores with SMT. Nodes are shared with other users' jobs.
- **Build.** GCC 13.2 and Open MPI 4.1.6 from EESSI, `-O3 -ffp-contract=off -march=native`, built inside a job on a compute node; LibTorch 2.5.1 CPU with `ATEN_CPU_CAPABILITY=default` (needed for bit-identical training).
- **Configurations and data.** There is no input dataset: every world is generated from `data/default.ini` and a seed (Philox, section 2), and an experiment is that file plus overlays (`data/exp/a_no_comm.ini` for no talk) and `--set key=value` overrides written in its Slurm script, such as `world.scale`, `parallel.sensing=grid` and `ppo.train_chunk=8`. Science runs use map seeds 1–30 (job 42561) and 1–120 (job 42823), the same seeds in both arms. Every committed config passes `analysis/balance.py`.
- **Workloads.** *Training*: the instinct (imitation steps), which uses the same trainer as the nights, at scale 16 (783 beans) for OpenMP and scale 64 (3,135 beans) for MPI. *Day phases*: one 410-tick day at scale 256 (12,538 beans). Each workload is fixed by its script and seed.
- **Measurements.** Wall-clock seconds per phase, the maximum over ranks (`timings.csv`); peak memory per rank (`/usr/bin/time`); Valgrind for instruction and cache profiles (`perf` isn't available to users); an MPI micro-benchmark for the network; Slurm's `sacct` for job wall times. Speedup is the time of the smallest layout divided by the time of the larger one, on the same workload; efficiency is speedup divided by the increase in CPUs. Each point is one run (no repeats, so differences of a few percent are within noise on shared nodes); every run in a sweep must give the same weights hash, so a speedup can't come from doing different work.
- **Science.** Talk and no-talk colonies are paired by map seed; differences are means over maps with 95% bootstrap intervals (10,000 resamples of maps).

## 5. Results

**5.1 OpenMP strong scaling on one node** (jobs 42584, 42605; training at chunk 8).

| Threads | 1 | 2 | 4 | 8 | 16 | 32 | 64 (SMT) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training time | 217.9 s | 108.3 s | 54.7 s | 29.1 s | 16.4 s | 10.5 s | 9.4 s |
| Training speedup | 1.0 | 2.0 | 4.0 | 7.5 | 13.3 | 20.8 | **23.2** |
| Training efficiency | 1.00 | 1.01 | 1.00 | 0.94 | 0.83 | 0.65 | 0.36 |
| Day time | 93.7 s | 48.3 s | 24.5 s | 14.1 s | 11.7 s | 10.7 s | 16.2 s |
| Day speedup | 1.0 | 1.9 | 3.8 | 6.7 | 8.0 | 8.7 | 5.8 |
| Day efficiency | 1.00 | 0.97 | 0.96 | 0.83 | 0.50 | 0.27 | 0.09 |

<img src="../../results/scaling/chunk-42605/chunk8/scaling.png" width="500" alt="OpenMP training speedup and efficiency, chunk 8">

*Figure 1. OpenMP training on one node, 8 beans per chunk (job 42605): speedup (log scale, dashed = ideal) and whole-run efficiency.*

Training scales well to 32 threads (20.8×, efficiency 0.65); SMT adds little. Day phases stop at about 8 threads, because the forward pass is limited by memory bandwidth (section 6).

**5.2 MPI strong scaling** (jobs 42611, 42883). Training at scale 64, day phases at scale 256. Mostly 16 threads per rank; the 2-node rows use the network fix of 7.4.

| Ranks × threads | CPUs | Nodes | Training | Speedup | Eff. | Day | Speedup | Eff. | All-gather |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 × 16 | 16 | 1 | 120.2 s | 1.00 | 1.00 | 15.4 s | 1.00 | 1.00 | 0.1 s |
| 2 × 16 | 32 | 1 | 49.9 s | 2.41 | 1.20 | 15.6 s | 0.99 | 0.49 | 0.9 s |
| 4 × 16 | 64 | 1 | 39.0 s | 3.09 | 0.77 | 13.0 s | 1.18 | 0.30 | 1.8 s |
| 1 × 64 | 64 | 1 | 40.1 s | 3.00 | 0.75 | 10.0 s | 1.54 | 0.38 | 0.2 s |
| 8 × 16 (before the fix: 161.4 s, 73.9 s) | 128 | 2 | **21.5 s** | **5.59** | 0.70 | 33.6 s | 0.46 | 0.06 | 15.3 s |
| 2 × 64 | 128 | 2 | 31.1 s | 3.87 | 0.48 | 30.9 s | 0.50 | 0.06 | 13.8 s |

<img src="../../results/scaling/mpi-fix-42883/strong.png" width="560" alt="MPI strong scaling of training and day phases">

*Figure 2. MPI strong scaling against 1 rank × 16 threads (jobs 42611, 42883; `analysis/mpi_figure.py`). The 128-CPU points are on 2 nodes; the crosses are the same 8 × 16 runs before the network fix (7.4).*

- **Training scales with ranks and across nodes.** 1 → 2 ranks is 2.4×, better than linear, because each rank's weights and logs halve and more of them stay in cache. 8 ranks on 2 nodes are 1.8× faster than the best one-node layout. Over the whole run that is 5.3× on 8× the CPUs, an efficiency of 0.67.
- **Day phases don't gain from more ranks.** On one node the ranks share one memory system, while the all-gather and the replicated resolution grow. On 2 nodes the fix cut the day from 73.9 s to 33.6 s, still slower than one node: the all-gather waits about 37 ms per tick, which includes waiting for the slowest rank on shared nodes. We did not isolate this further. Days are a small part of a run, so the layout that trains fastest is the one to use.

**5.3 Weak scaling** (job 42612). World scale = CPUs. Efficiency is the cost per unit of work at 1 CPU divided by the cost at N CPUs.

| CPUs (layout) | 1 (1×1) | 4 (1×4) | 16 (1×16) | 64 (4×16) | 100 (5×20, 2 nodes, before the fix) |
|---|---:|---:|---:|---:|---:|
| Starting beans | 50 | 196 | 783 | 3,135 | 4,898 |
| Training efficiency | 1.00 | 0.89 | 0.56 | 0.78 | 0.13 |
| Day efficiency (per bean-tick) | 1.00 | 0.75 | 0.36 | 0.18 | 0.00 |

<img src="../../results/scaling/weak-42612/weak_scaling.png" width="330" alt="Weak scaling efficiency">

*Figure 3. Weak scaling efficiency (job 42612); the last point is 2 nodes, before the network fix, and was not re-run.*

On one node training keeps 0.56–0.89, better with 4 ranks than with 16 threads in one rank; day efficiency falls as more threads share one memory system.

**5.4 Sensitivity.** Problem size: 50 to 12,538 starting beans (5.3, 7.1). Decomposition: ranks × threads at a fixed CPU count (5.2). Chunk size: 1 to 64 (7.2). Algorithm: grid vs all pairs (7.1). Reward: teamwork weight 0.5 vs 0.9 (5.5).

**5.5 The research question.** *Can the networks learn a code? Yes.* In a two-choice game, one bean sees which choice pays and the other chooses from one bit, with a shared reward. Full-size networks with PPO reach **99.40%** with real messages, against 49.94% muted and 51.32% shuffled ([EXPERIMENT_FINDINGS.md](https://github.com/Kiril-P/bean-talk/blob/main/docs/EXPERIMENT_FINDINGS.md)).

*Did colonies learn useful communication? No, in every setting.* Eight earlier studies, with up to 30 paired maps and up to 2,000 nights (Appendix A), found no reliable benefit from real messages over both silence and shuffled messages. A 30-map MPI job (`parallel.maps = 30`, 4 min 49 s per arm, [maps-talk-42561](https://github.com/Kiril-P/bean-talk/blob/main/results/maps-talk-42561/README.md)) hinted at +7.8 nights survival [−6.0, +21.3] with predators. We tested that hint properly: **480 colonies** with predators, talk vs no talk, at `reward.teamwork_weight` 0.5 (default) and 0.9 (reward mostly the colony's), 120 maps per cell, run as 16 job steps of 30 maps in 1 h 12 min on 120 CPUs ([talk-teamwork-42823](https://github.com/Kiril-P/bean-talk/blob/main/results/talk-teamwork-42823/README.md)).

| Talk − no talk, paired by map (95% bootstrap) | Teamwork 0.5 | Teamwork 0.9 |
|---|---:|---:|
| Nights survived (of 100) | −1.4 [−9.1, +6.1] | −5.7 [−12.9, +1.5] |
| Lifetime fruit delivered | **−293 [−558, −24]** | −187 [−462, +82] |
| Fruit per bean-day | −0.002 [−0.005, +0.000] | −0.002 [−0.005, +0.001] |

<img src="../../results/talk-teamwork-42823/paired-tw05/outcomes.png" width="330" alt="Survival, food per bean and population, talk vs no talk">

*Figure 4. 120 paired colonies at teamwork 0.5 (job 42823): share of colonies alive, fruit per bean, and population, talk vs no talk.*

With 4× the maps the survival hint disappears. The only significant difference goes against talking: talking colonies stay slightly smaller, with the same foraging per bean. The messages carry only hundredths of a bit about the sender (0.036 bits about being in the City by day 90), and listeners don't turn them into fruit or safety.

*Why not: what information is worth here.* We gave a scripted forager a perfect "nearest tree with fruit" message on 30 maps, with the same draws and nothing learning ([info-value](https://github.com/Kiril-P/bean-talk/blob/main/results/info-value/README.md)). Fruit delivered changed by −0.2% [−4%, +3%] without predators and by **+17%** with predators. The networks learn a code when the task needs one, and the colony task, as designed, barely needs one.

## 6. Bottleneck analysis

**Serial baseline and profile** (job 42936, [serial-42936](https://github.com/Kiril-P/bean-talk/blob/main/results/serial-42936/README.md)): the default world (50 beans, 6 predators) on one hardware thread, the 1,000-step instinct, then 20 days.

| Phase | Time | Share of the 20 days |
|---|---:|---:|
| Instinct (imitation, before day 0) | 204.7 s | |
| Night training (LibTorch PPO, per bean) | 17.06 s | **98.1%** |
| Decide (our forward pass and sampling) | 0.29 s | 1.7% |
| Sensing, moves, resolution, predators, births, I/O | 0.04 s | 0.2% |

**Training is the work**: with the instinct it is 99.8% of the run, and a night costs 22.2 ms per fed bean. So the design spreads training first. At large scale a second bottleneck appears: all-pairs sensing, predator search and catch checks grow with the square of the bean count (fixed in 7.1).

**Training: what bit-identical results cost** (Callgrind, job 42935, [profile-42935](https://github.com/Kiril-P/bean-talk/blob/main/results/profile-42935/README.md)). On a short run with training, 83% of all instructions are LibTorch's element-wise multiply, add and sum loops; our forward pass is 0.3%. Most of these loops are the broadcast multiply-and-sum the trainer uses instead of `bmm`, because `bmm` picks its kernel by batch size and would make a bean's result depend on its chunk (test T5). Training therefore runs simple loops at a fraction of the node's peak, and it scales well because the work is independent per chunk.

**The day's forward pass is memory-bound** (Cachegrind, same job; scale 16, 783 beans, 120 MB of weights). The forward pass is 42% of a day's instructions but **99.2% of last-level cache read misses** (164 million, 10.5 GB): the weights don't fit in a 32 MB cache, so every tick streams all of them from memory again. At scale 256 each live bean's weights are 165 kB, about 1.8 GB per tick on average (beans are caught during the day), for about 0.5 flop per byte: about 87 GB/s at 32 threads (21 ms per tick). That is why day phases stop scaling at 8 threads (5.1). It stays below the node's peak bandwidth because each bean is a chain of small 64-wide products on one thread, the weights sit on the socket that first wrote them, and threads can't be pinned (7.4).

**Across nodes.** Before the fix, the per-tick all-gather took 69 s of a 74 s day on 2 nodes (section 7.4). After it, day phases still don't gain from a second node (5.2); training, the dominant cost, does.

## 7. Optimisation

All four changes keep the weights hash unchanged.

**7.1 Cell grid** (job 42584; scale 256, one 410-tick day, 64 threads). All-pairs sensing, predator search and catch checks grow with the square of the bean count. The exact hearing rule had to survive the grid: ties at the cut-off distance go to a seeded lottery, and at dawn thousands of beans share the City cell, so the grid runs the lottery over a *virtual* sorted list that makes the same draws without copying beans.

| | Sensing | Predators | Catch resolution | Whole day |
|---|---:|---:|---:|---:|
| All pairs | 34.8 s | 17.3 s | 1.7 s | 66.3 s |
| Cell grid | 2.2 s | 1.2 s | 1.4 s | **16.2 s** |

**7.2 Training chunk size** (jobs 42584, 42605). With 32 beans per chunk, 783 beans make only 25 chunks, so threads ran out of work; with 8 there are 98. Training at 64 threads went from **7.9× to 21.7×**. At 32 threads the instinct took 38.5 / 12.1 / 10.5 / 9.9 / 19.9 s for chunks of 1 / 4 / 8 / 16 / 64: small chunks lose batched products and large ones run out of parallel work. Results don't depend on the chunk (test T5).

**7.3 Owned-only memory** (job 42610; scale 64). At first every rank stored all beans' weights, Adam state and logs, so more ranks never let a bigger world fit. Now a rank stores only its own beans: about 1.6 GiB + 15.8 GiB ÷ P per rank.

| Ranks | 1 | 2 | 4 | 8 (2 nodes) |
|---|---:|---:|---:|---:|
| Before, GiB per rank | 17.4 | 17.4 | 17.4 | 17.4 |
| After, GiB per rank | 17.4 | 9.5 | 5.5 | **3.6** |

**7.4 The network across nodes** (jobs 42826–42846, [netprobe-42846](https://github.com/Kiril-P/bean-talk/blob/main/results/scaling/netprobe-42846/README.md)). On 2 nodes the all-gather took 169 ms per tick, yet the nodes ping in 0.065 ms. A 2-rank benchmark of one tick's exchange (`MPI_Allgather` + `MPI_Allgatherv`) found two causes: every call took exactly 10 ms, because Open MPI progresses TCP on a 10 ms event tick by default (`mpi_event_tick_rate`), and it used the routed default network (ping 0.6 ms) rather than the direct one. `env/modules.sh` now sets a 1 µs tick and leaves out the default-route network in multi-node jobs:

| 2 ranks on 2 nodes, one tick's exchange | 8 B | 351 kB (scale 256) |
|---|---:|---:|
| Before | 10.0 ms | 9.7 ms |
| After | **0.05 ms** | **0.26 ms** |

## 8. Technology comparison

**OpenMP vs MPI vs hybrid at the same CPU count** (jobs 42611, 42883, training at scale 64):

| CPUs | OpenMP only | Hybrid MPI + OpenMP | Best |
|---:|---|---|---|
| 64, 1 node | 1 × 64: 40.1 s | 4 × 16: 39.0 s | About equal (within run-to-run noise) |
| 128, 2 nodes | not possible (one rank can't span nodes) | 2 × 64: 31.1 s · 8 × 16: **21.5 s** | More ranks: each rank's data is smaller (5.2) |

OpenMP is the simpler way to use one node and is best for the day phases (10.0 s vs 13.0 s at 64 CPUs, no all-gather). MPI is what reaches a second node, what shrinks memory per rank (7.3), and is better for training. Our runs therefore use hybrid MPI + OpenMP, with as many ranks as memory allows.

**GPU** (job 42932, [gpu-forward-42932](https://github.com/Kiril-P/bean-talk/blob/main/results/gpu-forward-42932/README.md)). SciTech's GPU nodes have no `nvcc` and EESSI has no CUDA module (job 42551), so our own CUDA kernel can't be built. We ran the same forward pass with PyTorch's CUDA build on one RTX PRO 6000 Blackwell: all 12,538 beans of scale 256, 2.07 GB of weights per tick. With each tick's inputs copied in and the 42 outputs per bean copied back, a tick takes **2.1 ms**, against 17.0 ms for PyTorch on 32 CPU threads of the same node and 21 ms for our C++ decide phase at 32 threads (section 6): about 10× faster, reading weights at 970 GB/s. `torch.compile` saves only 4%. Outputs are within 2.5 × 10⁻⁷ of the CPU (T4 allows 10⁻⁵) and two GPU runs are bit-identical, but GPU and CPU results are not, so a GPU run wouldn't reproduce a CPU run's hash. With the forward pass at 1.7% of a serial run's days and nights (0.1% counting the instinct), we keep it on the CPU.

| Technology | Tested | In the final app | Role and observation |
|---|---|---|---|
| Slurm (`sbatch`, `srun`, PMIx) | yes | yes | Every run, one numbered script per job; per-user cap 128 CPUs |
| OpenMP | yes | yes | Day phases, predators, training chunks; 23.2× training on one node |
| MPI (Open MPI 4.1.6) | yes | yes | By bean across nodes (`Allgatherv`, `Allreduce`, `Isend/Irecv`) and many maps (`Comm_split`); 5.6× training on 2 nodes |
| LibTorch 2.5.1 (CPU) | yes | yes | Gradients for PPO and the instinct, in chunks; our own forward pass by day |
| Philox4x32-10 RNG | yes | yes | Results independent of thread, rank and node count |
| CUDA (PyTorch on one GPU) | yes | no | Forward pass 2.1 ms vs 21 ms per tick at 32 threads, within T4; not bit-identical to the CPU, and 1.7% of a run's days |
| Profiling | yes | yes | Per-phase timers in every `timings.csv`, `/usr/bin/time`, Valgrind Callgrind and Cachegrind, an MPI micro-benchmark |

**Unsuccessful experiments.**
- *Our own CUDA kernel*: designed but never built, because no `nvcc` is available (job 42551); replaced by the PyTorch test above.
- *Open MPI's PSM3 path*: hung in `MPI_Init`; we use TCP and shared memory instead.
- *Thread pinning*: put every thread on one core next to LibTorch's OpenMP runtime, so threads stay unpinned.
- *`perf`*: not available to users; replaced by Valgrind.
- *`bmm` in training*: makes a bean's result depend on its chunk (T5); replaced by element-wise loops (section 6).
- *Two nodes before the network fix*: training on 8 ranks was slower than on 1 × 16 (161.4 vs 120.2 s).
- *Map strips with halo exchange*: designed (IMPLEMENTATION.md 20.5) but not built, because nightly training crowds every bean into the City cell.
- *Stopping PPO from lowering foraging below the instinct* (other learning rates and epochs, training the critic in the instinct, 5 fresh days per update): none beat the frozen instinct (Appendix A).

## 9. Reproducibility

- **Repository:** https://github.com/Kiril-P/bean-talk, tag `final-report`. Source in `src/`, tests in `tests/`, configs in `data/`, analysis in `analysis/`, one Slurm script per job in `slurm/`.
- **Step by step:** [REPRODUCE.md](https://github.com/Kiril-P/bean-talk/blob/main/REPRODUCE.md) lists the modules, versions, compiler flags, environment variables and seeds, and the command for every result.
- **Build and test:** `sbatch slurm/04_build_mpi.sbatch` builds on a compute node and runs all 15 tests, then the determinism check across ranks and threads (`tests/t2_determinism.sh`).
- **Results in this report:** OpenMP `slurm/50`, chunk size `54`, MPI `51` and `57`, weak scaling `53`, memory `55`, network probe `61`, profiling `59` and `60`, GPU `58`, science `52` and `56`. Every result folder in `results/` names its job and commit, and its job log is in `results/logs/`. Tables and figures are rebuilt with `analysis/scaling.py`, `analysis/mpi_figure.py`, `analysis/paired.py` and `analysis/talk_outcomes.py`.
- **Checking a rerun:** each run prints its weights hash; a rerun of the same config with the same binary must give the same hash on any layout.

## 10. Conclusions and lessons learned

- **The research answer is no, for this world.** The networks can learn a code when the task needs one (99.4%), but in the colony, across 480 colonies and two reward settings, talking never helped, because information is worth little there. The next step is to make information valuable (patchy, short-lived fruit beyond sight, or predators only some beans see), which is what our [EuroHPC plan](https://github.com/Kiril-P/bean-talk/blob/main/docs/eurohpc/EUROHPC_PLAN.md) asks for.
- **Parallelise where the time is.** Training was almost all of the time, so splitting by bean (not by map area) and fixing the chunk size mattered most: 23.2× on one node and 5.6× on 2 nodes.
- **Determinism was worth its cost.** Bit-identical results on any layout prove that every faster layout does exactly the same work, and make the 480-colony statistics repeatable. It costs speed (element-wise loops instead of `bmm`, plain kernels, no GPU training), which the profile shows.
- **Measure the cluster, not just the code.** Three of our biggest problems were configuration (PSM3 hang, pinning, the 10 ms TCP tick); a small micro-benchmark found the worst one.
- **Limits.** Day phases don't speed up across nodes and the 2-node weak-scaling point predates the network fix. Threads are unpinned. Map strips are designed, not built. Each timing is one run on shared nodes.

## 11. Contributions

- **Ali Samara**: the serial C++ core and the instinct; the parallel layer (OpenMP, MPI by bean, cell grid, many maps); the scaling jobs, the network fix, profiling and the GPU run.
- **Kiril Petrovski**: the model redesign and the build contract (IMPLEMENTATION.md); the check-in and final presentations; review and integration of every pull request.
- **Matteo Giorgetti**: designed and ran the communication experiments: the two-choice game (99.4%) and eight colony studies (Appendix A). Built the real vs muted vs shuffled message replay test.
- **Javier Cruz**: the talk vs no-talk job arrays, the paired outcome analysis and the message analysis from `comm.csv`.
- **Declan van Dam**: the final report: structure against the brief, the colony-study appendix, accuracy checks, the LaTeX source and the submission PDF.

## Appendix A. Other colony studies

Before the 480-colony study (5.5), the communication question was tested in eight further settings. The colony runs went through Slurm on SciTech (`slurm/30`–`46`; for example jobs 40869–41505), and comparisons are paired by map with 95% bootstrap intervals. None found a reliable benefit from real messages. Full write-up: [EXPERIMENT_FINDINGS.md](https://github.com/Kiril-P/bean-talk/blob/main/docs/EXPERIMENT_FINDINGS.md).

| Study | What changed | Result |
|---|---|---|
| [Learning and foraging](https://github.com/Kiril-P/bean-talk/tree/main/results/communication-studies/learning) | Frozen instinct vs nightly PPO; learning rate, epochs and critic training; 1 or 5 fresh days per update | PPO lowered foraging: 92.7 deliveries per day frozen, 86.8 with 1 day, 89.4 with 5 |
| [Original colony](https://github.com/Kiril-P/bean-talk/tree/main/results/communication-studies/channel-controls) | Real messages, silence or random bits, predators, 30 maps × 100 nights | Real messages delivered **763 fewer fruit** than silence [−1,317, −141]; survival differences not significant |
| [More experience per update](https://github.com/Kiril-P/bean-talk/tree/main/results/communication-studies/rollout-scale) | 1, 4 or 16 sampled copies of each day per update | 16 copies: **+930 fruit**, **+13.9 nights**; real messages still no better than shuffled |
| [Uneven fruit](https://github.com/Kiril-P/bean-talk/tree/main/results/communication-studies/fruit-ecology) | Same daily total, uneven fruit per tree, up to 300 nights | More starvation (+3.24 deaths per 100 bean-days); too few survivors to test messages |
| [Midday training](https://github.com/Kiril-P/bean-talk/tree/main/results/communication-studies/midday) | PPO at midday and night vs night only | **+30.4 nights** survived [+4.9, +60.9]; only one surviving pair for the message test |
| [Predator warnings](https://github.com/Kiril-P/bean-talk/tree/main/results/communication-studies/midday) | Planted and searched-for warnings in 91 saved checkpoints | A planted warning changed listeners' moves in all 39 positions; no learned warning found (decoding 52.0%, chance 50%) |
| [Predator-free, 2,000 nights](https://github.com/Kiril-P/bean-talk/tree/main/results/communication-studies/predator-free) | 8-bit messages, uneven fruit, no predators | Real messages beat shuffled (+0.45 fruit per day) but lost to silence (−1.60); all 41 extinctions were starvation; in 37, beans picked fruit but delivered none on the last day |
| [Automatic return, 2,000 nights](https://github.com/Kiril-P/bean-talk/tree/main/results/communication-studies/automatic-return) | Beans carrying fruit walk home in every arm, 30 maps | 27/30 colonies alive in each arm; fruit per replay day 18.115 real, 18.104 muted, 18.067 shuffled; 58 million decisions recorded |

The pattern is the same as in 5.5. Changes to training (more experience, midday updates) and to the world (automatic return) improved foraging or survival, but none made real messages beat both silence and shuffled messages. In the longest run, messages did change listeners' moves (1,680 of 22,937 swaps changed an immediate move, against 569 of 21,311 before training) without improving what the colony found or delivered.
