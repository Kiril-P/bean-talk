# Slurm jobs

One sbatch script per experiment, numbered in the order we need them. Always submit from the repo root so relative paths work. Logs go to `results/runs/`.

| Script | Purpose |
|---|---|
| `00_env_probe.sbatch` | Record cluster specs into `env/cluster-specs/` |
| `01_libtorch_probe.sbatch` | Build and run `tests/libtorch_probe/` on a compute node: LibTorch version, repeatability and the T5 chunk question. Unpack LibTorch in `~/libtorch` first (instructions in the script); record the result in `env/README.md` |
| `02_gpu_probe.sbatch` | `nvidia-smi` and the CUDA modules on a `gpu` node with `--gres=gpu:1` (the 00 probe had no GPU) |
| `03_build_and_test.sbatch` | Build with LibTorch and OpenMP on a compute node and run every test; leaves the binary in `build/` for the run scripts |
| `10_serial_baseline.sbatch` | M2 serial baseline on 1 core: the debug config, plus one training night for 32 and 165 beans |
| `30_learning_sweep.sbatch` | Do the beans learn? 12 one-core runs of 100 days: no / fewer predators × trained / frozen (`ppo.epochs = 0`) / trained without the entropy bonus × 2 seeds; summarise with `analysis/learning.py` |
| `31_training_variants.sbatch` | Which training settings let beans learn? 12 one-core runs of 100 days without predators: PPO learning rate, epochs, own-only reward, food ranking, a stronger combination × 2 seeds |
| `32_critic_and_talk.sbatch` | Does the critic trained in the instinct make PPO learn, and does talking help? 12 one-core runs of 100 days with 3 predators: frozen / no critic / critic / critic without talk / critic with food ranking, plus critic without predators × 2 seeds |
| `33_comm.sbatch` | Experiments A vs B: talk off (`data/exp/a_no_comm.ini`) vs talk on (default), 10 seeds each as one job array (`SEEDS=30` with `--array=0-59` for the report); compare with `analysis/paired.py` (command in the script) |
| `34_first_night.sbatch`, `35_rollout_batches.sbatch` | Test the first update and compare one or five fresh daylight trajectories per update |
| `36_two_choice.sbatch`, `37_communication_survival.sbatch`, `46_communication_trial.sbatch` | Two-choice control, 30-map lifetime channel comparison, and frozen colony replays |
| `queue_natural.sh`, `queue_long.sh` | Launch gated studies of experience scaling, uneven fruit and midday updates |
| `45_food_communication.sbatch` | Predator-free study with optional automatic return. Accepts an output directory, stage and optional `--recover`. See [submission commands](../REPRODUCE.md#run-the-standard-food-study-on-scitech). |
| `04_build_mpi.sbatch` | The HPC build (LibTorch, OpenMP, MPI, `-march=native`) into `build-mpi/`, every test and the determinism test across layouts; every `5x`/`60` job uses this binary |
| `05_determinism.sbatch` | Same `days.csv` and weights hash on every ranks × threads layout |
| `50_omp_scaling.sbatch` | OpenMP strong scaling on one node, grid vs all pairs (report 5.1, 7.1) |
| `51_mpi_scaling.sbatch` | MPI strong scaling on 1–2 nodes (report 5.2) |
| `52_maps_talk.sbatch` | 30 maps in one MPI job, talk vs no talk (report 5.5) |
| `53_weak_scaling.sbatch` | Weak scaling, world scale = CPUs (report 5.3) |
| `54_chunk_scaling.sbatch` | Training chunk size (report 7.2) |
| `55_memory.sbatch` | Memory per rank before and after owned-only storage (report 7.3) |
| `56_talk_teamwork.sbatch` | 480 colonies: talk × teamwork 0.5/0.9, 120 maps each (report 5.5) |
| `57_mpi_two_nodes.sbatch` | The 2-node MPI points after the network fix (report 5.2) |
| `58_gpu_forward.sbatch` | The forward pass on one GPU with PyTorch's CUDA build, against the CPU (report 8) |
| `59_profile.sbatch` | Valgrind Callgrind and Cachegrind profiles (report 6) |
| `60_serial_profile.sbatch` | Serial baseline and per-phase shares on one hardware thread (report 6) |
| `61_netprobe.sbatch` | One tick's MPI exchange between two nodes (report 7.4) |

Numbering: `0x` setup and probes, `1x` baselines and timing, `3x`–`4x` single-map science, `5x`–`6x` the HPC scaling, profiling and many-map jobs. Experiments are chosen with `--config data/exp/...` and `--set` (docs/IMPLEMENTATION.md section 19).
