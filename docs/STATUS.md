# Where the project stands (5 Dec 2026, branch `hpc`)

Read this first if you are picking the work up. Branch `hpc` is Matteo's branch (`matteo`) plus the whole parallel layer, the scaling jobs, the new science runs and the report drafts. Nothing here is merged into `main` yet.

## What was done

**HPC (the main deliverable)**

| Piece | What it is | Evidence |
|---|---|---|
| OpenMP | Day phases over a rank's beans, predators, catch choices, and **training chunks** at night and in the instinct (LibTorch held to 1 thread per chunk) | `src/core/parallel.hpp`, job 42584 |
| Cell grid | Sensing, hearing, predator chase and catches read only nearby cells; **identical** results to the all-pairs version | Scale 256, 64 threads: sensing 34.8 s → 2.2 s, predators 17.3 s → 1.2 s (job 42584) |
| MPI by bean | Bean b on rank b mod P; one `MPI_Allgatherv` of 28-byte decisions per tick; children's weights sent `Isend/Irecv` across ranks | `src/mpi/comm.cpp`; determinism below |
| Many-maps layer | `parallel.maps = G` splits one MPI job into G independent maps (`MPI_Comm_split`) | 30 maps in one job, job 42561 |
| Owned-only memory | A rank stores weights, Adam state and the big day logs only for its own beans (slot = bean ÷ ranks) | Scale 64: 17.4 GiB per rank on any rank count → 9.5 / 5.5 / 3.6 GiB on 2 / 4 / 8 ranks, same hash (job 42610, `results/scaling/memory-42610`) |
| Chunk size | `ppo.train_chunk` 32 → 8 gives more parallel chunks; results identical (test T5) | Training speedup at 64 threads 7.9× → 21.7× (jobs 42584, 42605) |
| Determinism | Same `days.csv` and weights hash on 1×1, 1×4, 2×2, 4×1 ranks×threads, grid sensing, and two maps in one job, over a 10-day colony with 147 births and 121 catches | `tests/t2_determinism.sh`, jobs 42585 and 42609 |

**Cluster problems found and fixed** (all in `env/modules.sh` and the docs):
- Open MPI sometimes hung in `MPI_Init` on the nodes' PSM3/irdma NIC. Fix: the ob1 layer with shared memory and TCP.
- Thread pinning (`OMP_PROC_BIND`, `OMP_PLACES`) put every thread on one core, because LibTorch ships its own OpenMP runtime. Fix: no pinning.
- A plain (non-`srun`) run of the MPI build hung inside a job. Fix: MPI starts only under a launcher.

**Science**
- **30 maps, talk vs no talk, in one MPI job** (`results/maps-talk-42561`): no benefit from talking. Fruit per bean-day 0.984 vs 0.985; survival and catch differences within noise. Messages pick up a little information about the sender with training (best single bit: 0.017 → 0.036 bits about being in the City).
- **Value of information** (`results/info-value`): telling every forager the nearest tree with fruit adds nothing without predators (−0.2%) and about 17% with predators. So there was little for tree messages to win.
- Matteo's earlier studies are in `docs/EXPERIMENT_FINDINGS.md`. The networks can learn a code in a two-choice game (99.4%), but no colony setting showed a benefit.

## Still running on SciTech when this was written

| Job | Script | What it measures | Output |
|---|---|---|---|
| 42611 | `slurm/51_mpi_scaling.sbatch` | MPI strong scaling, 16 → 128 CPUs over 2 nodes, training (scale 64) and day phases (scale 256), with the memory fix and chunk 8 | `results/runs/mpi-*-42611` |
| 42612 | `slurm/53_weak_scaling.sbatch` | Weak scaling, world scale = CPUs (1, 4, 16, 64, 100) | `results/runs/weak-*-42612` |
| 42551 | GPU probe (home dir) | Whether the GPU nodes have `nvcc`, to decide on the CUDA forward kernel | `~/bt-gpu-nvcc-42551.out` |

When they finish, copy each run's `days.csv`, `run.json` and `timings.csv` into `results/scaling/<name>-<job>/`, then:

```sh
python analysis/scaling.py results/scaling/mpi-42611/mpi-train-*/ --out results/scaling/mpi-42611/train --title "MPI, training (scale 64)"
python analysis/scaling.py results/scaling/mpi-42611/mpi-day-*/ --out results/scaling/mpi-42611/day --title "MPI, day phases (scale 256)"
python analysis/scaling.py results/scaling/weak-42612/weak-*/ --weak --out results/scaling/weak-42612 --title "Weak scaling"
```

Every run in one sweep must print `weights hash identical across runs: yes`.

## What is left

1. **Fill the report** ([docs/report/REPORT.md](report/REPORT.md)). It is drafted. The `<!-- ... -->` markers are where the MPI, weak-scaling and chunk numbers go, plus the OpenMP tables from `results/scaling/omp-42584` and `chunk-42605`. Also add a short "memory" subsection from `results/scaling/memory-42610`, and say that the forward pass is memory-bandwidth bound: about 1.8 GB of weights read per tick at scale 256, about 87 GB/s at 32 threads.
2. **EuroHPC plan** ([docs/eurohpc/EUROHPC_PLAN.md](eurohpc/EUROHPC_PLAN.md)). The structure is there; the resource estimate needs the measured MPI and weak numbers.
3. **CUDA.** Decide from the GPU probe. The forward pass is the right target: it is limited by memory bandwidth, which a GPU has far more of. But it is only about 3% of a normal run, and training stays on the CPU (determinism).
4. **Slides (5) and video**, from the report.
5. **Merge `hpc` into `main`** once the team has reviewed it (open a PR).

## Branch notes

- `history-days` (pushed alongside) holds the `ppo.history_days` test and its results (`results/history-29nov`), cited in the report. Its `slurm/33_history_days.sbatch` clashes with `main`'s `33_comm` number; renumber it before merging.
- Run outputs (`results/runs/`) stay on the cluster and are never committed. Curated tables and figures go in `results/`.
