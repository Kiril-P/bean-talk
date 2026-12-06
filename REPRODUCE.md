# Reproduce the Bean Talk experiments

Start with the [report](docs/report/REPORT.md), the [findings](docs/EXPERIMENT_FINDINGS.md) and the [per-map tables](results/communication-studies/). The commands here run from the repository root. The HPC build, scaling jobs and many-map science come first; the earlier single-map studies follow. Use the source revisions in the table for exact historical reruns. Changes in LibTorch, compiler or machine can change individual trajectories.

## The HPC build, scaling and many-map science (SciTech)

Every job is one numbered script in `slurm/`, submitted from the repository root of a checkout on the cluster. `source env/modules.sh` is inside every script. It loads EESSI's Open MPI 4.1.6 and sets the transport fixes found on SciTech (no PSM3, no thread pinning, and the multi-node TCP settings; see `env/README.md`). Install LibTorch first (`env/README.md`).

**What the submitted results were made with.**

| Item | Value |
|---|---|
| Source | git tag `final-report` (this text and the report). The jobs ran commits `630af77` (OpenMP and chunk sweeps) and `1ab04f0` (everything later); every run folder and `run.json` records its commit. The code under `src/` is the same at `1ab04f0` and at the tag. |
| Machine | SciTech nodes fortran, haskell, julia: 2 × AMD EPYC 9755 or 9745, Slurm with PMIx |
| Modules | EESSI 2023.06: `OpenMPI/4.1.6-GCC-13.2.0`, `CMake/3.27.6-GCCcore-13.2.0` (`env/modules.sh`); `Valgrind/3.23.0-gompi-2023b` for the profile |
| Compiler and flags | GCC 13.2.0, C++17, `-O3 -ffp-contract=off` (`CMakeLists.txt`), plus `-march=native` with `-DBT_NATIVE=ON`, built inside a job on a compute node. Never `-ffast-math`. |
| Libraries | LibTorch 2.5.1 CPU, cxx11 ABI (`env/README.md`); Random123 1.14.0 (vendored); Python 3 with numpy and matplotlib for `analysis/`; PyTorch with CUDA (we used 2.12.1+cu130) only for `slurm/58` |
| Environment variables | `ATEN_CPU_CAPABILITY=default` (required, set by the scripts); `OMP_NUM_THREADS` per run (set by the scripts); in multi-node jobs `env/modules.sh` sets `OMPI_MCA_mpi_event_tick_rate=1` and `OMPI_MCA_btl_tcp_if_exclude=127.0.0.0/8,<default-route network>`; it always sets `OMPI_MCA_pml=ob1`, `OMPI_MCA_btl=self,vader,tcp`, `OMPI_MCA_mtl=^psm3,ofi`, `PMIX_MCA_psec=native`, and unsets `OMP_PROC_BIND` and `OMP_PLACES` |
| Input | `data/default.ini` and the `--set` overrides written in each script; every resolved value is in each run's `run.json` |
| Seeds | `run.seed = 1` unless the script says otherwise; with `parallel.maps = G` map g uses `run.seed + g` |
| Slurm requests | In the `#SBATCH` lines of each script; never more than 128 hardware threads per job |
| Job logs | `results/logs/` (IP addresses and home paths removed) |

**1. Build and test on a compute node.** This builds `build-mpi/bean_talk` with LibTorch, OpenMP, MPI and `-march=native`. It then runs every `ctest` test and `tests/t2_determinism.sh`, which compares `days.csv` and the weights hash across 1×1, 1×4, 2×2 and 4×1 ranks×threads, grid sensing and two maps in one job. Every later job uses this binary.

```sh
sbatch slurm/04_build_mpi.sbatch          # ~30 min; the log ends with "same:" lines for every layout
```

**2. Scaling.** Each run writes `days.csv`, `run.json` and `timings.csv` (per-phase seconds, the slowest rank's) to `results/runs/<name>-s<seed>-<commit>-<job>/`. Copy those three files of each run into `results/scaling/<sweep>/`, then tabulate and plot. Every run in one sweep must print `weights hash identical across runs: yes`.

| Measures | Script | Analysis | Our result |
|---|---|---|---|
| OpenMP strong scaling, 1–64 threads (training at scale 16, day phases at scale 256, naive vs grid) | `slurm/50_omp_scaling.sbatch` | `python analysis/scaling.py results/scaling/omp-*/omp-train-*/ --out <dir>` (and `omp-day-*`) | [omp-42584](results/scaling/omp-42584/) |
| Training chunk size (`ppo.train_chunk` 8 vs 32, and 1–64 at 32 threads) | `slurm/54_chunk_scaling.sbatch` | the same | [chunk-42605](results/scaling/chunk-42605/) |
| Memory per rank before and after owned-only storage | `slurm/55_memory.sbatch <old binary> <new binary>` | `memory.txt` (peak RSS per rank) | [memory-42610](results/scaling/memory-42610/README.md) |
| MPI strong scaling, 16–128 CPUs on 1–2 nodes | `slurm/51_mpi_scaling.sbatch` | `analysis/scaling.py` on `mpi-train-*` and `mpi-day-*` | [mpi-42611](results/scaling/mpi-42611/) |
| Weak scaling, world scale = CPUs | `slurm/53_weak_scaling.sbatch` | `python analysis/scaling.py results/scaling/weak-*/weak-*/ --weak --out <dir>` | [weak-42612](results/scaling/weak-42612/) |
| The network across nodes (2 CPUs on 2 nodes) | `slurm/61_netprobe.sbatch` (builds `results/scaling/netprobe-42846/agbench.c` with `mpicc`, one rank per node) | the timings it prints (job 42946: 0.08 ms at 8 B, 0.20 ms at 351 kB) | [netprobe-42846](results/scaling/netprobe-42846/README.md) |
| The forward pass on one GPU (additional technology) | `BT_PYTHON=<python with CUDA PyTorch> sbatch slurm/58_gpu_forward.sbatch` | `gpu_forward.json` (ms per tick, T4 check) | [gpu-forward-42932](results/gpu-forward-42932/README.md) |
| The 2-node MPI points after the network fix | `slurm/57_mpi_two_nodes.sbatch` | `analysis/scaling.py` with the 42611 baselines | [mpi-fix-42883](results/scaling/mpi-fix-42883/README.md) |

Our per-user limit was 128 hardware threads, so these scripts never ask for more. Absolute times depend on the node and on other jobs sharing it. Speedups and hashes are what must reproduce. Compare hashes only between runs of one binary on one CPU type. Our own code can't fuse multiply-adds (`-ffp-contract=off`), but libraries choose code paths by CPU at run time (the maths library inside LibTorch, glibc's maths functions), so another CPU or build may change the last bits. Within one binary the hash must not change with threads, ranks or nodes.

**3. Many maps in one MPI job (the research question).** `parallel.maps = G` splits the job's ranks into G groups with `MPI_Comm_split`. Map g uses seed `run.seed + g`.

```sh
sbatch slurm/52_maps_talk.sbatch          # 30 maps, talk vs no talk, 3 predators, 100 days (~10 min)
sbatch slurm/56_talk_teamwork.sbatch      # 480 colonies: talk x teamwork 0.5/0.9, 120 maps each (~1 h 15 min)
python analysis/talk_outcomes.py <folder with the run folders> --prefix tw05 --prefix tw09
python analysis/paired.py --control <runs>/tw05-notalk-s* --treatment <runs>/tw05-talk-s* \
    --out <dir> --control-label notalk --treatment-label talk
python analysis/message_info.py <runs>/tw05-talk-s*/ --windows 0-9 90-99   # reads comm.csv
```

Seeds 1–30 of the teamwork-0.5 cells give exactly the 30-map table, which makes a quick check. Results: [maps-talk-42561](results/maps-talk-42561/README.md), [talk-teamwork-42823](results/talk-teamwork-42823/README.md). The value-of-information test (`analysis/info_value.cpp`, commands in [results/info-value](results/info-value/README.md)) runs on one core.

## Build with training enabled (single-map studies)

Use CPU LibTorch 2.5.1 on SciTech. Install it following [the environment instructions](env/README.md), then load the cluster modules with `source env/modules.sh`. On a local machine, set `Torch_DIR` to the directory containing `TorchConfig.cmake`. For a compatible Python PyTorch install, that directory is inside the package at `share/cmake/Torch`.

```sh
export Torch_DIR="${Torch_DIR:-${LIBTORCH:-$HOME/libtorch}/share/cmake/Torch}"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DBT_TORCH=ON -DBT_OPENMP=OFF -DTorch_DIR="$Torch_DIR"
cmake --build build -j 4
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ctest --test-dir build --output-on-failure
python3 tests/test_natural_validation.py
```

Add `-DBT_OPENMP=ON` where the compiler supports it. The studies here use CPU training, with independent maps run in parallel on SciTech. On the local Apple build with LibTorch 2.12.1, the imitation test `T8_instinct` has an existing batch-size reproducibility failure. It passed on SciTech in job 41328. Use the pinned SciTech environment for comparisons with the historical results. Submit simulation runs through Slurm on the cluster.

## Start with a matched one-map experiment

First run the three-night smoke. It checks matching starts, real and muted traffic, homeward movement, archive integrity and evaluation coverage.

```sh
mkdir -p results/runs
out=$(mktemp -d "$PWD/results/runs/return-smoke.XXXXXX")
python3 analysis/food_study.py return-smoke build/natural_study "$out" "$(git rev-parse HEAD)"
```

Then try changing one variable. This example uses six message bits in both cohorts. `nights=3` is a quick check, and `nights=100` gives a pilot-length run. Each pair starts from the same imitation checkpoint. Use new output directories when changing a setting.

```sh
out=$(mktemp -d "$PWD/results/runs/custom-food.XXXXXX")
map=797 nights=3 workers=1 trials=2
build/natural_study food-init "$out/sunrise.bin" unused "$map" "$nights" "$workers" "$trials" comm.message_bits=6
build/natural_study food-train-home "$out/sunrise.bin" "$out/intact" "$map" "$nights" "$workers" "$trials" comm.message_bits=6
build/natural_study food-muted-home "$out/sunrise.bin" "$out/muted" "$map" "$nights" "$workers" "$trials" comm.message_bits=6

# Checkpoint replay with the exact original horizon and config.
build/natural_study food-replay-home "$out/intact/checkpoints/day-${nights}-copies-1.bin" \
  "$out/replay" "$map" "$nights" "$workers" "$trials" comm.message_bits=6
```

A colony extinct before the final checkpoint can replay an earlier live checkpoint listed in `checkpoints.csv`. Keep the initial checkpoint and arm directories on the same filesystem so the runner can hard-link the shared start. Repeat with the eight-bit setting on the same map IDs to compare message sizes. For a uniform-food comparison, use `world.fruit_distribution=uniform` in every command. See [the configuration](data/default.ini) for keys and [the balance rules](docs/BALANCING.md) for valid worlds. To let the policy choose how to return, use `food-train`, `food-muted` and `food-replay`.

Inspect `resolved.txt` for the effective config, `days.csv` for growth, deliveries and causes of death, and `evaluations.csv` for frozen home and held-out comparisons. `food-opportunities.csv` records opportunities and, with automatic return, pickups from previously unseen trees for each replay channel. A separately trained muted cohort evaluates only silence. The intact cohort's checkpoint evaluates all three channels.

To inspect the decisions and world state of a real training day:

```sh
python3 analysis/read_trajectory.py "$out/intact/trajectory.bin.gz" --summary
python3 analysis/read_trajectory.py "$out/intact/trajectory.bin.gz" --compact > "$out/intact/trace.jsonl"
```

The [trajectory format](docs/TRAINING_TRAJECTORY.md) explains how to reconstruct episodes and use the exact observations, decisions, behavior-policy probabilities, rewards and lineage for future offline analysis. Omit `--compact` for the full arrays. The predator studies also support full tick-level frozen replay through `replay-trace`. Food checkpoints support the paired CSV replay above.

## Run the standard food study on SciTech

From a dedicated clean checkout, choose a new output directory on a shared filesystem with enough quota. The script builds into that directory, checks the pilot and records the exact revision and binary hash for the full stage. `LIBTORCH` may point to a different absolute install directory.

```sh
export LIBTORCH="$HOME/libtorch"
mkdir -p "$HOME/bean-talk-studies"
out=$(mktemp -d "$HOME/bean-talk-studies/return.XXXXXX")
pilot=$(sbatch --parsable --output="$out/pilot-%j.log" \
  slurm/45_food_communication.sbatch "$out" return-pilot)
sbatch --dependency="afterok:${pilot%%;*}" --time=06:00:00 --output="$out/full-%j.log" \
  slurm/45_food_communication.sbatch "$out" return-full
```

Adjust the full job's time limit to your allocation. The historical full job stopped after one hour. If interrupted, submit the same full command with the same output directory, source and binary, adding `--recover` after the stage. Recovery reuses validated complete arms and starts incomplete arms from sunrise zero. The full job checks the gate and available space before running. The historic pilot forecast roughly 57 GB including its storage margin. Use `pilot` and `full` for the study where beans choose their return movement. Choose a separate output directory for that pair of stages.

The automatic-return pilot has eight maps and four arms per map. The full stage has 30 fresh pairs with automatic return in both arms. Both use a fixed preset and fail validation if it changes. Use the one-map commands above for custom settings. See [the full protocol](docs/FOOD_COMMUNICATION.md) for the pilot criteria, map eligibility and planned tests.

## Match a historical result to its inputs

| Study | Source revision | Job and entry point |
| --- | --- | --- |
| Cluster environment | See the probe reports | [Environment probes](env/cluster-specs/) from `slurm/00_env_probe.sbatch` |
| Old toy-model presentation runs | `fa9a072` | Job 36634, `data/toy_runs.ini` and `slurm/01_toy_language.sbatch` at that revision |
| Early foraging sweeps | See the per-run `run.json` | [Original sweep report](results/learning-29nov/README.md) |
| First night and fixed-cohort rollout batches | `68505d5`, `45bbc2c` | `slurm/34_first_night.sbatch` and `slurm/35_rollout_batches.sbatch` |
| Two-choice training | `8df868a` | 40873, `slurm/36_two_choice.sbatch`. Locally run `python3 analysis/communication_control.py OUTPUT --learning-rate 0.003 --discount 0` with NumPy and PyTorch. Omit the options for the original settings. The delayed control's config and scores are archived separately. |
| Frozen colony channels and lifetime survival | `d9e553c`, `fbff6d7` | 40869–40872 and 40882/40894. Scripts `slurm/46_communication_trial.sbatch` (historically 35) and `slurm/37_communication_survival.sbatch`. |
| Natural 1/4/16-rollout scaling | `f72fb77` | 40926–40929, [`slurm/queue_natural.sh` protocol](docs/NATURAL_COMMUNICATION.md) |
| Uniform vs uneven fruit | `781c54b` | 41040–41042, [`slurm/queue_long.sh` protocol](docs/LONG_COLONIES.md) |
| Midday plus nightly vs nightly | `9218e4a` | 41043–41044, [`slurm/queue_long.sh midday` protocol](docs/MIDDAY_STUDY.md) |
| Predator-free food | `0db1d44` | 41156 and 41159, `slurm/45_food_communication.sbatch` stages `pilot` and `full` |
| Automatic return | `4da7b5b` for simulation, `8a1ad13` for the corrected pilot gate, `68963cb` for recovery | 41326, 41352 and 41505, `slurm/45_food_communication.sbatch` stages `return-pilot` and `return-full` |
| OpenMP, chunk, memory, MPI, weak scaling | `630af77` (OpenMP, chunk), `1ab04f0` (memory after, MPI, weak) | 42584, 42605, 42610, 42611, 42612; `slurm/50`, `54`, `55`, `51`, `53` |
| Network fix and 2-node rerun | `1ab04f0` binary, `env/modules.sh` from `11bd1e8` | 42826–42846 probes, 42883 (`slurm/57`) |
| Many-map talk studies | `630af77`, `1ab04f0` | 42561 (`slurm/52`), 42823 (`slurm/56`) |

For the experimental preset use the corresponding script or design doc above. The standard simulator writes a full configuration to `run.json` in its output directory. Long studies use a manifest, resolved configuration and SHA-256 index per completed arm or map. The branch includes the small tables for analysis. Large checkpoints and trajectories can be regenerated with the corresponding runner.
