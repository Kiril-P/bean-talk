# Bean Talk: can neural-network agents learn to cooperate by talking, and what does it take to run them at scale?

**Short answer.** The beans' networks *can* learn a code: in a controlled two-choice game they reach 99.4% with real messages against chance when the channel is muted or shuffled. In the full colony they never did. Our colony tests include 30 paired maps over up to 2,000 nights with and without predators, and a final run of 480 colonies with predators (talk vs silence × individual vs colony-weighted reward, 120 maps each). Real messages delivered the same fruit as silence or shuffled messages, or less, and never improved survival. A scripted test explains a large part of this: in the predator-free world, telling every bean where the nearest fruit is adds nothing (−0.2%), and with predators the most any tree message could add is about 17%. On the HPC side, one C++ code runs every bean's recurrent network and its PPO training in parallel. It uses OpenMP threads, MPI ranks (by bean, across nodes) and a many-maps MPI layer, and it gives **bit-identical results on any thread and rank count**. A cell-grid optimisation makes sensing 35× and predator work up to 300× faster at the largest world.

**Scaling in one paragraph** (section 5). On one SciTech node, OpenMP makes training, the expensive part, **20.8× faster on 32 hardware threads and 23.2× on 64**, once the training chunks are small enough (8 beans) to keep every thread busy. Day phases at the largest world (12,538 beans) get 8.7× faster on 32 threads and then stop, because the forward pass reads every bean's weights every tick. MPI by bean makes training 2.4× faster going from 1 to 2 ranks on one node. After we changed each rank to store only its own beans, **memory per rank falls as 1/P** (17.4 → 3.6 GiB on 8 ranks), so a world can outgrow one node. Across two nodes, the per-tick exchange first cost 10 ms per call because of two Open MPI settings. With those fixed, **training on 8 ranks over 2 nodes is 5.6× faster than 1 × 16 and the fastest layout we measured** (section 5.3). Every run in every sweep ends with the same weights hash.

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
| Inside a rank | **OpenMP** | Sensing, forward pass and moves over the rank's beans; predator decisions and catch choices; **training chunks** at night and in the instinct (`ppo.train_chunk` beans per chunk, 32 by default and 8 for the scaling runs; `schedule(dynamic,1)`, LibTorch held to 1 thread) | `src/core/parallel.hpp`, `src/world/sim.cpp`, `src/nn/train_torch.cpp` |
| Across ranks and nodes | **MPI by bean** | Bean b belongs to rank b mod P. Each rank senses, decides, moves and trains only its own beans. One `MPI_Allgatherv` of a 28-byte decision record per bean per tick, then the cheap resolution is replicated, so every rank holds the same S_{t+1}. Children whose owner is another rank get their parent's weights with `MPI_Isend`/`Irecv` in birth order. | `src/mpi/comm.cpp`, `src/world/sim.cpp` |
| Across maps | **MPI many-maps layer** | `MPI_Comm_split` makes G equal groups. Each group runs its own map (seed + g) with MPI-by-bean inside the group. This is how the science runs use the cluster. | `src/main.cpp` |
| Algorithm | **Cell grid** | Per-tick counting sort of beans and predators into map cells. Sensing, hearing (ring counting with an exact tie lottery) and predator chase/catch read only nearby cells. | `src/world/cells.hpp`, `src/comm/hearing.cpp` |
| Memory | **Owned-only storage** | A rank stores weights, Adam state and the big day logs only for its own beans (slot b ÷ P), so memory per rank falls as 1/P | `src/nn/train_torch.cpp`, `src/world/sim.cpp` |
| Batch system | **Slurm** | One numbered script per job, `srun` with PMIx, binaries built on a compute node with `-march=native` | `slurm/04`, `50`–`56` |

**Why by bean and not map strips first.** Training is about 97% of the time and is per bean. Splitting beans evenly (cyclic ownership, so reused low indices spread out) balances the expensive part regardless of where beans stand. Almost every bean spends the night in the City, so strips would put most of them on one rank exactly when training runs. Strips with halo exchange remain the designed phase-2 comparison ([IMPLEMENTATION.md 20.5](../IMPLEMENTATION.md)). They are not built.

**Determinism across decompositions** (test T2/T3, `tests/t2_determinism.sh`, run on SciTech with the MPI build). Debug world, 3 predators, training on: 1×1, 1×4, 2×2 and 4×1 ranks×threads, grid sensing on 4×1 and 2×2, and two maps in one job. Every pair must give identical `days.csv` and final weights hash.

Result on SciTech (jobs 42585 and 42609, the MPI build, all 15 `ctest` tests passing first): a 10-day debug colony with 147 births and 121 catches, reference hash `f302aa18fdf27a2c`.

| Layout | Same `days.csv` and hash as 1 rank × 1 thread |
|---|---|
| T2a: 1 rank × 4 threads | yes |
| T2c: 2 ranks × 2 threads | yes |
| T2d: 4 ranks × 1 thread | yes |
| T3: grid sensing, 4 ranks × 1 thread | yes |
| T3: grid sensing, 2 ranks × 2 threads | yes |
| Many maps: map 0 of 2 vs seed 1 alone | yes |
| Many maps: map 1 of 2 vs seed 2 alone | yes |

Every scaling sweep in section 5 also checks this on the big worlds: every run in one sweep ends with the same weights hash, on 1 to 64 threads and 1 to 8 ranks over 2 nodes. The hash differs between binaries built for different CPUs (`-march=native` changes where the compiler fuses multiply-adds), so a check always compares runs of one binary.

## 4. Optimisation with evidence: the cell grid

Naive sensing checks every pair of beans, and so does the predators' search for the loneliest bean and the catch check. The grid gives **identical** outputs (same `comm.csv` of 4.6 M rows, `days.csv` and weights hash at scale 1, 16, 64 and 256) and removes the quadratic term:

| Scale 256, one day, 32 threads | Naive | Grid | Speedup |
|---|---:|---:|---:|
| Sensing (sight + hearing) | 93.5 s | 2.68 s | 35× |
| Predators (decide + move) | 47.5 s | 0.16 s | 300× |
| Catch resolution | 34.2 s | 1.45 s | 24× |
| Forward pass (unchanged) | 18.4 s | 18.4 s | 1× |

The hard part was keeping the exact hearing rule. A bean hears its N nearest beans, with ties at the cut-off distance settled by a seeded lottery over the tied beans in index order. At dawn thousands of beans share the City cell. The grid counts beans ring by ring to find the cut-off. When the tied ring is huge, it runs the lottery over a *virtual* sorted list, finding each drawn position by binary search over the ring's per-cell lists. So it takes the same draws and gets the same answer without copying thousands of beans per listener.

The OpenMP sweep (job 42584) repeated the comparison at 64 threads on a full scale-256 day (12,538 starting beans, 410 ticks). Both runs ended with the same weights hash (`d182bad3dd064eb2`):

| Scale 256, one day, 64 threads (job 42584) | Naive | Grid |
|---|---:|---:|
| Sensing | 34.8 s | 2.2 s |
| Predators | 17.3 s | 1.2 s |
| Catch resolution | 1.7 s | 1.4 s |
| Whole day | 66.3 s | 16.2 s |

## 5. Scaling

All runs on SciTech nodes (2 × AMD EPYC 9745/9755, 2 hardware threads per core). Our per-user limit is 128 hardware threads, so **"CPUs" below are hardware threads**, and 64 CPUs are 32 physical cores with SMT. Every run is the starting instinct plus 2 days and nights with training on, grid sensing. Times are the slowest rank's.

### 5.1 OpenMP on one node (strong scaling)

**Training** is the expensive part, so the first sweep times the instinct (every starting bean imitating the scripted forager, chunked LibTorch training) at world scale 16 (783 starting beans, 20 imitation steps), then 2 days and nights. Two chunk sizes, same binary, same hash `3d3c1a3842d99282` on every row:

| Threads | Instinct, chunk 32 (job 42584) | Speedup | Instinct, chunk 8 (job 42605) | Speedup |
|---:|---:|---:|---:|---:|
| 1 | 197.5 s | 1.0 | 217.9 s | 1.0 |
| 2 | 96.5 s | 2.0 | 108.3 s | 2.0 |
| 4 | 52.6 s | 3.8 | 54.7 s | 4.0 |
| 8 | 30.5 s | 6.5 | 29.1 s | 7.5 |
| 16 | 16.5 s | 12.0 | 16.4 s | 13.3 |
| 32 | 12.6 s | 15.7 | **10.5 s** | **20.8** |
| 64 (SMT) | 19.9 s | 9.9 | **9.4 s** | **23.2** |

With 32 beans per chunk, 783 beans make only 25 chunks, so from 32 threads on some threads have nothing to do, and at 64 the extra threads only add contention. With 8 beans per chunk there are 98 chunks, enough for every thread, and training keeps scaling to 64 hardware threads. At 32 threads the instinct took 38.5 s with chunk 1, 12.1 s with 4, 10.5 s with 8, 9.9 s with 16 and 19.9 s with 64. Small chunks lose the batched matrix products and large ones run out of parallel work. `ppo.train_chunk` doesn't change results (test T5), so it is a pure tuning knob: 8 is the right value from 16 threads up.

**Day phases** at the largest world (scale 256: 12,538 starting beans, 410 ticks, no instinct), job 42584, same hash `d182bad3dd064eb2` on every row:

| Threads | Whole day | Speedup | Decide (forward pass) | Sense | Predators |
|---:|---:|---:|---:|---:|---:|
| 1 | 93.7 s | 1.0 | 77.0 s | 14.9 s | 0.9 s |
| 2 | 48.3 s | 1.9 | 38.9 s | 8.0 s | 0.5 s |
| 4 | 24.5 s | 3.8 | 19.3 s | 4.3 s | 0.3 s |
| 8 | 14.1 s | 6.7 | 10.8 s | 2.6 s | 0.2 s |
| 16 | 11.7 s | 8.0 | 9.4 s | 1.6 s | 0.1 s |
| 32 | 10.7 s | 8.7 | 8.6 s | 1.3 s | 0.1 s |
| 64 (SMT) | 16.2 s | 5.8 | 10.3 s | 2.2 s | 1.2 s |

Sensing and predators keep scaling. The forward pass stops at about 8 threads. Each tick it reads every live bean's weights (about 164 kB per bean, roughly 1.8 GB per tick on this world) for about 0.5 floating-point operations per byte. At 32 threads that is about 87 GB/s, so the pass is limited by moving weights, not by arithmetic. It stays well below the node's peak memory bandwidth, though. Each bean is a chain of small (64-wide) matrix-vector products done by one thread, all the weights were first written by one thread and so sit on one of the two sockets, and we cannot pin threads (section 8). We did not profile this further. A GPU is the natural home for this pass (section 7), and spreading the beans over ranks on two nodes does speed it up (section 5.3).

### 5.2 Memory per rank (job 42610)

At first every rank stored the weights, Adam state and day logs of all `max_beans` beans, so more ranks split the work but never let a bigger world fit. We changed the storage so a rank keeps these only for its own beans (bean b on rank b mod P at slot b ÷ P). Small per-bean data stays replicated (the snapshot, rewards and memory). Scale 64, 16 threads per rank, peak resident memory per rank:

| Ranks | Before | After | Same hash |
|---:|---:|---:|---|
| 1 | 17.4 GiB | 17.4 GiB | yes |
| 2 | 17.4 GiB | 9.5 GiB | yes |
| 4 | 17.4 GiB | 5.5 GiB | yes |
| 8 (2 nodes) | 17.4 GiB | 3.6 GiB | yes |

After the change it is about 1.6 GiB + 15.8 GiB ÷ P per rank. This is what lets MPI hold worlds larger than one node's memory ([results/scaling/memory-42610](../../results/scaling/memory-42610/README.md)).

### 5.3 MPI by bean (job 42611)

Training at scale 64 (3,135 starting beans, 10 imitation steps, chunk 8) and day phases at scale 256 (12,538 beans, one 410-tick day), 16 threads per rank, 2 GB per CPU. 8 ranks are 4 per node on 2 nodes. Each sweep gives the same hash on every row.

| Ranks × threads | CPUs | Nodes | Training: instinct | Speedup | Day phases: day | Speedup | All-gather in the day |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 × 16 | 16 | 1 | 120.2 s | 1.00 | 15.4 s | 1.00 | 0.1 s |
| 2 × 16 | 32 | 1 | 49.9 s | 2.41 | 15.6 s | 0.99 | 0.9 s |
| 4 × 16 | 64 | 1 | 39.0 s | 3.09 | 13.0 s | 1.18 | 1.8 s |
| 1 × 64 (OpenMP only) | 64 | 1 | 40.1 s | 3.00 | 10.0 s | 1.54 | 0.2 s |
| 8 × 16, before the network fix | 128 | 2 | 161.4 s | 0.75 | 73.9 s | 0.21 | 69.1 s |
| **8 × 16, after the fix** (job 42883) | 128 | 2 | **21.5 s** | **5.59** | 33.6 s | 0.46 | 15.3 s |
| 2 × 64, after the fix (job 42883) | 128 | 2 | 31.1 s | 3.87 | 30.9 s | 0.50 | 13.8 s |

- **Training on one node scales with ranks.** Going from 1 to 2 ranks is 2.4× faster, better than linear, because each rank now trains half the beans with half the weights and logs, so more of them stay in cache. 4 ranks × 16 threads match 1 rank × 64 threads.
- **Day phases barely gain from ranks on one node.** The forward pass is the bulk of the day, and ranks on one node share the same memory system. Meanwhile the all-gather grows (0.1 → 1.8 s), and the resolution after it runs on every rank.
- **Before the fix, two nodes were slower, because of the network.** On 8 ranks over 2 nodes the forward pass itself gets much faster (decide 12.6 s on 1 × 16, 2.4 s on 8 × 16, since the second node brings its own memory), but the all-gather takes 69 s. That is 169 ms per tick for about 350 kB of decisions, about 2 MB/s. The same exchange takes 4 ms per tick on one node. The training sweep shows the same thing: the practice days inside the 2-node instinct spent 30 s in the all-gather.

**Why, and the fix.** The nodes ping each other in 0.065 ms, so the network itself isn't slow. A 2-rank MPI benchmark across the two nodes (`MPI_Allgather` + `MPI_Allgatherv`, as in one tick) found two problems in how Open MPI used it:

1. Every call took **exactly 10.0 ms**, for 8 bytes as for 351 kB. Open MPI's TCP path is progressed by an event loop that by default runs only every 10 ms (`mpi_event_tick_rate`). Setting it to 1 µs brings small calls down to 0.63 ms.
2. The nodes have two networks. The default route is a routed one (ping 0.6 ms), and Open MPI was using it. A second network links the nodes directly (ping 0.065 ms). Leaving the default-route network out brings small calls to 0.07 ms.

| 2 ranks on 2 nodes, Allgather + Allgatherv | 8 B | 28 kB | 351 kB |
|---|---:|---:|---:|
| Before (jobs 42826, 42828) | 10.0 ms | 10.0 ms | 9.7 ms |
| Event tick 1 µs | 0.63 ms | 1.8 ms | 9.8 ms |
| Event tick 1 µs + direct network (job 42839) | 0.07 ms | 0.15 ms | 0.29 ms |
| The same through `env/modules.sh` (job 42846) | 0.05 ms | 0.07 ms | 0.26 ms |

On the real code (job 42841: scale 64, one day, 1 rank × 4 threads per node, same hash in every run), the all-gather fell from 2.13 s to 0.37 s, and the 2-node day from 7.0 s to 5.3 s, against 8.0 s for 1 rank on one node. `env/modules.sh` now sets both in every multi-node job, working out the default-route network on the node rather than naming any address. **After the fix (job 42883, the same binary, worlds and hashes as 42611):**
- **Training now scales across nodes.** On 8 ranks × 16 threads over 2 nodes the instinct takes 21.5 s, against 161.4 s before the fix. That is 5.6× faster than 1 × 16, and 1.8× faster than the best one-node layout (4 × 16, 39.0 s). It is the fastest layout we measured. Over the whole run (instinct, day and night) it is 5.3× faster on 8× the CPUs, an efficiency of 0.67.
- **Day phases at scale 256 still don't gain from a second node.** The all-gather fell from 69.1 s to 15.3 s, and the day from 73.9 s to 33.6 s. But that is still slower than one node (10.0 s on 1 × 64). The all-gather still averages 37 ms per tick, far above the 0.3 ms the benchmark needs for the same bytes. Since it is timed as the slowest rank's, it includes the wait for the slowest rank. Sensing, moves, predators and resolution also took several times longer than in 42611, on nodes shared with other users' jobs. We did not isolate this further. A day is only a few percent of a normal run, while training is about 97% (section 2), so the layout that matters is the one that trains fastest.

### 5.4 Weak scaling (job 42612)

The world grows with the CPUs: world scale = CPUs (1, 4, 16, 64, then 100 on 2 nodes, because the scale must be a perfect square). 10 imitation steps, one day, chunk 8. Efficiency is the cost per unit of work at 1 CPU divided by the cost at N CPUs (1.0 is perfect):

| CPUs | Layout | Starting beans | Instinct | Instinct efficiency | Day | Day efficiency |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 1 × 1 | 50 | 2.7 s | 1.00 | 0.02 s | 1.00 |
| 4 | 1 × 4 | 196 | 6.0 s | 0.89 | 0.05 s | 0.75 |
| 16 | 1 × 16 | 783 | 18.7 s | 0.56 | 0.19 s | 0.36 |
| 64 | 4 × 16 | 3,135 | 26.9 s | 0.78 | 0.74 s | 0.18 |
| 100 | 5 × 20, 2 nodes | 4,898 | 195.3 s | 0.13 | 39.4 s | 0.00 |

On one node, training keeps 0.56 to 0.89 of perfect efficiency, and better with 4 ranks than with 16 threads in one rank (0.78 at 64 CPUs against 0.56 at 16). The day phases lose efficiency faster (measured per bean-tick, since a bigger map also has longer days: 26 ticks at scale 1, 205 at scale 64). The forward pass is limited by memory (5.1), so more threads on one node share the same memory bandwidth. The 2-node point was measured before the network fix and is dominated by it (5.3). It was not re-run.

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
| Predators, 120 maps, teamwork 0.5 and 0.9 (this work, below) | survival −1.4 and −5.7 nights (not significant); lifetime fruit −293 [−558, −24] at 0.5 |

**New run with the HPC code: 30 maps in one MPI job** ([results/maps-talk-42561](../../results/maps-talk-42561/README.md)). We used `parallel.maps = 30`: 30 ranks × 4 threads on one node, one map per rank group. Default world, 3 predators, 100 days, training on. The same 30 maps were then trained silent from day 0. Each arm took 4 min 49 s of wall time (`sacct`), about 10 CPU-hours of work.

| Paired by map (95% bootstrap) | Talk | No talk | Difference |
|---|---:|---:|---:|
| Nights survived | 81.4 | 73.6 | +7.8 [−6.0, +21.3] |
| Fruit per bean-day | 0.984 | 0.985 | −0.001 [−0.006, +0.004] |
| Caught per 100 bean-days | 20.45 | 18.81 | +1.64 [−0.55, +3.95] |

The +7.8 nights looked like a possible survival benefit, and the value-of-information test (6.3) says information is worth something only with predators. So we tested it properly. **Talk × teamwork, 120 maps per cell** ([results/talk-teamwork-42823](../../results/talk-teamwork-42823/README.md)): the same world, talk vs no talk, with `reward.teamwork_weight` at the default 0.5 and at 0.9, so a bean's reward is mostly the colony's. That is 480 colonies, run as 16 job steps of 30 maps each, in 1 h 12 min on 120 CPUs. Seeds 1–30 at 0.5 reproduce the run above exactly.

| Paired by map (95% bootstrap) | Teamwork 0.5: talk − no talk | Teamwork 0.9: talk − no talk |
|---|---:|---:|
| Nights survived | −1.4 [−9.1, +6.1] | −5.7 [−12.9, +1.5] |
| Alive at day 100 | 61 vs 66 of 120 | 54 vs 61 of 120 |
| Lifetime fruit delivered | **−293 [−558, −24]** | −187 [−462, +82] |
| Fruit per bean-day | −0.002 [−0.005, +0.000] | −0.002 [−0.005, +0.001] |
| Caught per 100 bean-days | +0.4 [−0.9, +1.7] | −0.9 [−2.1, +0.2] |

With 4× the maps the survival hint disappears (+7.8 → −1.4 nights). The only interval that excludes zero goes against talking: at 0.5, talking colonies stay slightly smaller and deliver less fruit over their lives, while foraging per bean stays the same. Rewarding the colony more doesn't change this (no interaction interval excludes zero). It doesn't make the messages more informative either: about the City, 0.036 bits at 0.5 and 0.033 at 0.9 by day 90.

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

Make information valuable before asking agents to learn to share it: patchy, short-lived fruit beyond sight, or predators that only some beans can see. Rewarding the colony more did not help on its own (teamwork 0.9, section 6.2), so the information has to be worth having first. Keep the multi-day training data (section 6.2), because one day of experience per update is too noisy for PPO.

## 7. Technology matrix

| Technology | Tested | In the final application | Role and observation |
|---|---|---|---|
| Slurm (`sbatch` + `srun`, PMIx) | yes | yes | Every run; numbered scripts in `slurm/`; per-user cap 128 CPUs and 2 GPUs |
| OpenMP | yes | yes | Day phases, predators, training chunks, instinct; LibTorch pinned to 1 thread so our threads don't oversubscribe |
| MPI (Open MPI 4.1.6) | yes | yes | By-bean decomposition across nodes (`Allgatherv`, `Allreduce`, `Isend/Irecv`) and the many-maps layer (`Comm_split`) |
| LibTorch 2.5.1 (CPU) | yes | yes | Gradients only, for PPO and the instinct, in chunks; our own forward pass by day; `ATEN_CPU_CAPABILITY=default` for bit-identical results across nodes |
| Philox4x32-10 counter RNG | yes | yes | Makes results independent of thread and rank count |
| CUDA | probed | no | The GPU node has an RTX PRO 6000 (96 GB) but no CUDA compiler, and EESSI has no CUDA module (probe job 42551), so the forward kernel was not built. It would be the right target: the forward pass is limited by memory bandwidth (section 5.1), which a GPU has far more of. |
| Profilers | timers | yes | Per-phase wall timers (max over ranks) in every `timings.csv`; `sacct` for job totals |

## 8. Limits and honest caveats

- Training stays on the CPU. GPU training would not be bit-identical to CPU, and the forward pass the GPU could take is about 3% of the time.
- Map strips with halo exchange are designed (IMPLEMENTATION.md 20.5) but not built. By-bean already spans nodes and balances the training.
- The replicated resolution and the per-tick all-gather are the serial and communication parts of MPI by bean. On one node they stay small (under 2 s of a 13 s day on 4 ranks). Across nodes they depend on the network (section 5.3).
- Threads are not pinned. Pinning (`OMP_PROC_BIND`, `OMP_PLACES`) put every thread on one core, because LibTorch ships its own OpenMP runtime next to the system one. So NUMA placement is left to the operating system, which costs the memory-bound forward pass (5.1).
- Open MPI's fast path on these nodes (PSM3 over the irdma NIC) sometimes hung in `MPI_Init`, so all runs use the TCP path (`env/modules.sh`).
- The colony science used 30 maps per arm, or 120 in the talk × teamwork run. Its confidence intervals are paired map bootstraps. The history-days runs had only 2 seeds.

## 9. Reproduce

Build and test on a compute node: `sbatch slurm/04_build_mpi.sbatch` (ctest plus `tests/t2_determinism.sh`). Scaling: `slurm/50_omp_scaling.sbatch`, `51_mpi_scaling.sbatch`, `53_weak_scaling.sbatch`, `54_chunk_scaling.sbatch`, analysed with `python analysis/scaling.py <run folders> --out <dir>` (`--weak` for 53). Memory: `slurm/55_memory.sbatch <old binary> <new binary>`. Many maps: `slurm/52_maps_talk.sbatch` and `56_talk_teamwork.sbatch`, analysed with `analysis/paired.py` and `analysis/message_info.py`. Curated results are in `results/scaling/` and `results/maps-talk-42561/`. Earlier science: [REPRODUCE.md](../../REPRODUCE.md).
