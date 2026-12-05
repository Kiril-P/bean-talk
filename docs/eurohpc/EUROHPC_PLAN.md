# EuroHPC scale-up plan

**What we would ask for, and why.** A EuroHPC *Benchmark* access call (CPU partition) to run Bean Talk where the research question gets an answer worth having. That means hundreds of independent maps per experimental arm, in worlds where information is valuable (section 6.3 of the [report](../report/REPORT.md)), and worlds of tens of thousands of learning agents. Our SciTech allocation (128 hardware threads per user) allows about 30 maps per arm at the smallest world, or one large world at a time.

## Why the code is ready to scale

- **Two MPI layers already in the code.** The many-maps layer (`parallel.maps`, `MPI_Comm_split`) runs independent maps with no communication between groups, so ensembles scale perfectly with nodes. Inside a map, MPI by bean spreads the networks and their training over ranks and nodes with one `MPI_Allgatherv` per tick.
- **Correctness doesn't depend on the machine.** Results are bit-identical on any thread and rank count (tests T2/T3), so a run on a EuroHPC system can be checked against a SciTech run of the same config.
- **No GPU dependence.** 97% of the time is per-bean PPO training on the CPU (LibTorch, 1 thread per chunk). This fits CPU partitions such as LUMI-C, MareNostrum 5 GPP or Discoverer.

## Measured basis for the estimate

All on SciTech (2 × AMD EPYC 9745/9755 per node). "CPUs" are hardware threads, 2 per physical core. Core-hours below are physical cores, as EuroHPC counts them.

| What | Measured | Source |
|---|---|---|
| One small-world map, 100 days with training, 1,000-step instinct, 4 threads | 30 maps in 4 min 49 s on 120 CPUs: **0.32 CPU-hours ≈ 0.16 core-hours per map** | job 42561 (`sacct`) |
| Training (instinct) on one node | 20.8× on 32 threads, 23.2× on 64 (chunk 8) | jobs 42584, 42605 |
| Training with MPI on one node | 1 → 2 ranks × 16 threads: 2.4×; 4 × 16 = 1 × 64 | job 42611 |
| Memory per rank, world scale 64 | 1.6 GiB + 15.8 GiB ÷ ranks | job 42610 |
| Instinct cost per bean, imitation step and tick | about 0.14 ms (scale 16, one core) to 0.28 ms (scale 1) | jobs 42605, profile |
| Night training per fed bean | about 30 ms at 26 ticks per day, so about 1.2 ms per tick of the day | profile (report section 2) |
| Ensembles of maps | 30 maps in one MPI job, one rank group each, no communication between groups after the split | job 42561 |

## Resource estimate

Two kinds of work, both CPU only.

**1. Ensembles in worlds where information matters** (the experiment the report says is still missing, section 6.3). 3 world designs (fruit that is patchy and short-lived beyond sight, predators only some beans see, and the default as control) × 3 arms (talk, silent, shuffled) × 256 maps × 500 days. At 0.16 core-hours per map per 100 days, doubled because colonies that survive longer have more beans, a map is about 1.6 core-hours. 2,304 maps → **about 3,700 core-hours**. With the many-maps layer this is a few jobs of 256 to 1,024 ranks, and it scales perfectly over nodes because maps don't talk to each other.

**2. Large worlds** (scale 256: 12,538 starting beans, up to 41,795, 410 ticks per day). Costs scale with ticks per day, so from the measured per-tick costs:
- instinct, 1,000 steps: 12,538 × 1,000 × 410 × 0.14–0.28 ms ≈ **200–400 core-hours**;
- one night: about 10,000 fed beans × 410 ticks × 1.2 ms ≈ 1.4 core-hours, so 200 nights ≈ **280 core-hours**;
- day phases: under 0.1 core-hours per day (93.7 s on one core for a full day, job 42584), so about 15 core-hours.

So about 600 core-hours per 200-day run. 5 seeds × talk/silent = 10 runs → **about 6,000 core-hours**, on 2 to 4 nodes per run (memory per rank 1/P, section 4.3 of the report).

**3. Scaling study on the target machine** (1 to 16 nodes, strong and weak, both MPI layers): **about 2,000 core-hours.**

| Work | Core-hours |
|---|---:|
| Ensembles (3 worlds × 3 arms × 256 maps × 500 days) | 3,700 |
| Large worlds (10 runs, scale 256, 200 days) | 6,000 |
| Scaling study, 1–16 nodes | 2,000 |
| Margin (50%: failed runs, debugging, longer-lived colonies) | 5,900 |
| **Total** | **about 18,000** |

Storage: `days.csv` and checkpoints are small (a scale-256 checkpoint of all weights is about 7 GB at the maximum bean count). `comm.csv` logged every 10th tick for the ensembles is about 5 GB in all. Under 200 GB in total.

## Risks and how we handle them

- **Serial part inside a map.** Resolution, feeding and births are replicated on every rank. At large ranks per map the all-gather and the replicated work bound the speedup (measured in the report, section 5). Mitigation: prefer more maps with fewer ranks each.
- **Network latency across nodes.** MPI by bean does a small all-gather every tick, so it needs a low-latency interconnect. On SciTech's TCP path this was the bottleneck across 2 nodes (report, section 4.4). EuroHPC systems use InfiniBand or Slingshot, with latencies of a few microseconds. We would check that first, with a 2-node run of `slurm/51_mpi_scaling.sbatch`. Map strips with halo exchange (designed, IMPLEMENTATION.md 20.5) would cut the replicated sensing state.
- **Storage.** `comm.csv` every tick is about 4.6 M rows per day at scale 256. Ensemble runs log every 10th tick and keep only `days.csv` and checkpoints.
- **Portability.** LibTorch 2.5.1 CPU and Open MPI 4.1 or newer, plus `ATEN_CPU_CAPABILITY=default` for bit-identical maths. The build is CMake with no system-specific code.
