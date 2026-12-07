# EuroHPC scale-up plan

**Why EuroHPC.** Our answer to the research question is "no" in the world we built, and the report (section 5.5) says why: information is worth at most 17% there. The next step is hundreds of independent maps per arm in worlds where information is valuable, plus colonies of tens of thousands of learning agents. SciTech gives us 128 hardware threads per user, which is about 30 maps per arm at the smallest world, or one large world at a time. We would apply to a EuroHPC **Benchmark** access call for a **CPU partition** (for example LUMI-C, MareNostrum 5 GPP or Discoverer).

**Why CPU and not GPU.** Training is 99.8% of a serial run (report section 6): per-bean imitation and PPO on thousands of tiny, different networks with LibTorch, one thread per chunk of 8 beans. It has to stay bit-identical on any thread or rank count, and GPU maths isn't bit-identical to the CPU. We measured the part a GPU could take, the day's forward pass, on one GPU (report section 8): it is about 10× faster than on 32 CPU threads (2.1 vs 21 ms per tick at scale 256), but not bit-identical to the CPU, and it is only 1.7% of a serial run's days and nights. CPU nodes are the right fit.

## Why the code is ready to scale

- **Two MPI layers already in the code.** The many-maps layer (`parallel.maps`, `MPI_Comm_split`) runs independent maps with no communication between groups, so ensembles scale perfectly with nodes. Inside a map, MPI by bean spreads the networks and their training over ranks and nodes with one `MPI_Allgatherv` per tick.
- **Correctness doesn't depend on the machine.** Results are bit-identical on any thread and rank count (tests T2/T3), so a run on a EuroHPC system can be checked against a SciTech run of the same config.
- **Software:** C++17 with CMake, Open MPI 4.1 or newer, LibTorch 2.5.1 (CPU), OpenMP. Nothing system-specific; on SciTech it builds from the EESSI GCC 13.2 toolchain.

## Measured basis

All on SciTech (2 × AMD EPYC 9745/9755 per node). "CPUs" are hardware threads, 2 per core; core-hours below are physical cores, as EuroHPC counts them.

| What | Measured | Source |
|---|---|---|
| One small-world map, 100 days, 1,000-step instinct, 4 threads | 30 maps in 4 min 49 s on 120 CPUs: **0.16 core-hours per map** | job 42561 |
| Training on one node | 20.8× on 32 threads, 23.2× on 64 | jobs 42584, 42605 |
| Training on 2 nodes, 8 ranks × 16 threads | 5.6× against 1 × 16, efficiency 0.67 | job 42883 |
| Memory per rank, scale 64 | 1.6 GiB + 15.8 GiB ÷ ranks | job 42610 |
| Instinct cost per bean, imitation step and tick | 0.14 ms (scale 16) to 0.16 ms (scale 1) on one core | jobs 42605, 42936 |
| Night training per fed bean | 22.2 ms at 26 ticks a day: about 0.85 ms per tick of its day | job 42936 |

## The experiments and what each needs

**1. Ensembles where information matters.** 3 world designs (fruit that is patchy and short-lived beyond sight; predators only some beans see; the default as control) × 3 arms (talk, silent, shuffled) × 256 maps × 500 days. A map is 0.16 core-hours per 100 days, doubled because colonies that survive longer have more beans: about 1.6 core-hours. **9 jobs of 256 maps**, each map one rank of 2 cores: **4 nodes, about 50 minutes per job**. 2,304 maps = 3,700 core-hours.

**2. Large worlds.** Scale 256: 12,538 starting beans, up to 41,795, 410 ticks per day, 200 days. From the per-tick costs: the instinct 12,538 × 1,000 × 410 × 0.14–0.16 ms = 200–230 core-hours; 200 nights of about 10,000 fed beans × 410 ticks × 0.85 ms = about 195; day phases about 15 (93.7 s on one core for a day of 12,538 beans, job 42584, more as the colony grows). That is about 440 core-hours per run at one core's speed, or about 650 at the 0.67 efficiency we measured on 2 nodes. Memory at the largest colony is about 6.4 GiB + 63 GiB ÷ ranks (4 × the scale-64 measurement), so 8 ranks fit in **2 nodes** with room to spare. **10 runs** (5 seeds × talk/silent), **about 2.5 hours each** on 2 nodes = 6,500 core-hours. We would first check whether 4 nodes still pay.

**3. Scaling study on the target machine.** 1 to 16 nodes, strong and weak, both MPI layers, about 40 jobs of under 30 minutes: 2,000 core-hours.

## Estimated request

| Work | Jobs | Nodes per job | Wall time per job | Core-hours | Node-hours (128 cores) |
|---|---:|---:|---:|---:|---:|
| Ensembles | 9 | 4 | 50 min | 3,700 | 29 |
| Large worlds | 10 | 2 | 2.5 h | 6,500 | 51 |
| Scaling study | about 40 | 1–16 | under 30 min | 2,000 | 16 |
| Margin (about 35%: failed runs, debugging, longer-lived colonies) | | | | 4,300 | 34 |
| **Total** | | | | **16,500** | **about 130** |

That is about 130 node-hours on 128-core nodes such as LUMI-C (about 150 on 112-core MareNostrum 5 GPP nodes), well inside a Benchmark allocation. Storage: `days.csv`, checkpoints (about 7 GB for a scale-256 colony at its largest) and `comm.csv` every 10th tick for the ensembles, under 200 GB in all.

## Scaling challenges and the support we would need

- **Network latency inside a map.** MPI by bean does a small all-gather every tick. On SciTech's TCP path this cost 10 ms per call until we changed Open MPI's progress settings (report section 7.4). EuroHPC systems have InfiniBand or Slingshot with microsecond latency. **Support:** help choosing the right MPI transport and process binding on the target system; our first job is a 2-node run of `slurm/51_mpi_scaling.sbatch`.
- **Replicated work inside a map.** Resolution, feeding and births run on every rank, and day phases did not speed up across nodes (report section 5.2). We would prefer more maps with fewer ranks each. Map strips with halo exchange (designed, IMPLEMENTATION.md 20.5) would cut this.
- **Memory bandwidth.** The forward pass is limited by reading every bean's weights each tick (report section 6), and we couldn't pin threads on SciTech because LibTorch brings its own OpenMP runtime. **Support:** advice on thread pinning and NUMA placement with two OpenMP runtimes in one process.
- **Software.** LibTorch 2.5.1 CPU installed in the project space, with `ATEN_CPU_CAPABILITY=default` for bit-identical maths. **Support:** a check that the system's compilers and MPI are compatible with LibTorch's C++ ABI.
