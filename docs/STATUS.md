# Where the project stands (7 Dec 2026, `main`)

Read this first if you are picking the work up. Everything for the final hand-in is on `main`: the parallel layer, the scaling jobs, the science runs, the report (PR #12), Javi's communication analysis (PR #10) and the final slides. Tag `final-report` marks the submitted version.

## What was done

**HPC (the main deliverable).** Full numbers are in [the report](report/REPORT.md), sections 5 to 8.

| Piece | What it is | Evidence |
|---|---|---|
| OpenMP | Day phases over a rank's beans, predators, catch choices, and **training chunks** at night and in the instinct (LibTorch held to 1 thread per chunk) | Training 20.8× on 32 threads, 23.2× on 64 (jobs 42584, 42605) |
| Cell grid | Sensing, hearing, predator chase and catches read only nearby cells; **identical** results to the all-pairs version | Scale 256, 64 threads: sensing 34.8 s → 2.2 s, predators 17.3 s → 1.2 s (job 42584) |
| MPI by bean | Bean b on rank b mod P; one `MPI_Allgatherv` of 28-byte decisions per tick; children's weights sent `Isend/Irecv` across ranks | Training 2.4× from 1 to 2 ranks on a node (job 42611) |
| Many-maps layer | `parallel.maps = G` splits one MPI job into G independent maps (`MPI_Comm_split`) | 30 maps per job step, 480 maps in job 42823 |
| Owned-only memory | A rank stores weights, Adam state and the big day logs only for its own beans | Scale 64: 17.4 GiB per rank → 9.5 / 5.5 / 3.6 GiB on 2 / 4 / 8 ranks, same hash (job 42610) |
| Chunk size | `ppo.train_chunk` 32 → 8 gives more parallel chunks; results identical (test T5) | Training at 64 threads 7.9× → 21.7× |
| Multi-node network fix | Open MPI's 10 ms TCP event tick and a routed default network made every collective across nodes cost 10 ms | 351 kB all-gather on 2 nodes: 9.7 → 0.26 ms. Training on 8 ranks over 2 nodes: 161.4 → 21.5 s, 5.6× faster than 1 × 16 and the fastest layout (`results/scaling/netprobe-42846`, `mpi-fix-42883`) |
| Determinism | Same `days.csv` and weights hash on 1×1, 1×4, 2×2, 4×1 ranks×threads, grid sensing, and two maps in one job, over a 10-day colony with 147 births and 121 catches | `tests/t2_determinism.sh`, jobs 42585 and 42609; also every scaling sweep |
| Profiling | Serial baseline on SciTech (training 98.1% of the days, 99.8% with the instinct); Valgrind Callgrind and Cachegrind, since `perf` isn't available to users | jobs 42936, 42935 (`results/serial-42936`, `results/profile-42935`) |
| GPU (additional technology) | Our CUDA kernel can't be built (no `nvcc`, no EESSI CUDA module, probe job 42551), so the forward pass was run with PyTorch's CUDA build on one GPU | Done, job 42932 (`results/gpu-forward-42932`): 2.1 ms per tick on the GPU vs 21 ms for our C++ at 32 threads; passes T4 but not bit-identical to the CPU, so it stays out of the simulation (report section 8) |

**Cluster problems found and fixed** (all in `env/modules.sh`, explained in `env/README.md`):
- Open MPI sometimes hung in `MPI_Init` on the nodes' PSM3/irdma NIC. Fix: the ob1 layer with shared memory and TCP.
- Thread pinning put every thread on one core, because LibTorch ships its own OpenMP runtime. Fix: no pinning.
- A plain (non-`srun`) run of the MPI build hung inside a job. Fix: MPI starts only under a launcher.
- Across nodes, every MPI call took 10 ms. Fix: `mpi_event_tick_rate=1` and leaving out the routed default network, in multi-node jobs only.

**Science**
- **Talk vs no talk with predators, 120 maps per arm, at teamwork 0.5 and 0.9** (job 42823, `results/talk-teamwork-42823`): **talking doesn't help with either reward.** With 4× the maps of the earlier run, the survival hint disappeared (talk − no talk: −1.4 nights at 0.5, −5.7 at 0.9, both within noise). The one significant difference goes against talking (−293 lifetime fruit at 0.5, from slightly smaller colonies). 480 colonies took 1 h 12 min on 120 CPUs.
- **30 maps, talk vs no talk** (`results/maps-talk-42561`): no benefit from talking. Messages carry only hundredths of a bit about the sender.
- **Value of information** (`results/info-value`): telling every forager the nearest tree with fruit adds nothing without predators (−0.2%) and about 17% with predators. That is the ceiling for tree messages.
- Matteo's earlier studies are in `docs/EXPERIMENT_FINDINGS.md`. The networks can learn a code in a two-choice game (99.4%), but no colony setting showed a benefit.

## Hand-in (due 15 Dec 2026)

Done:
- **Report and EuroHPC plan**: `docs/report/Group01_Part2_Final_Report.pdf` (the file name the brief asks for), built from `docs/report/report.tex`, with the repository link.
- **Slides and script for the recorded video**: `docs/slides/bean-talk-recorded.pdf` (13 slides) and `docs/slides/VIDEO_SCRIPT.md` (script per speaker, recording runbook, hand-in checklist). The brief asks for a recorded talk of about 10 minutes with each member's contribution.
- **Reproduction**: `README.md` and `REPRODUCE.md`.

Left:
1. **Repository access**: the repository is private; its owner must add the instructor as a collaborator.
2. **Report length**: the report is 8 pages before the EuroHPC plan; check it against the brief's limit.
3. **Record the video** with `docs/slides/VIDEO_SCRIPT.md`; each member first checks their line on the contributions slide.
4. **Upload** the report PDF, the supporting files (zip of `final-report` or the repo link) and the video link; test the link logged out.

## Branch notes

- `history-days` holds the `ppo.history_days` test and its results (`results/history-29nov`). It is **not merged**: it changes training code, the report doesn't cite it, and its `slurm/33_history_days.sbatch` clashes with `main`'s `33_comm` number.
- Run outputs (`results/runs/`) stay on the cluster and are never committed. Curated tables and figures go in `results/`.
