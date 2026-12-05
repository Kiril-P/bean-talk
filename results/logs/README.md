# Slurm job logs

The `.out` files of the SciTech jobs behind the report, copied from `results/runs/` on the cluster. Cluster IP addresses are replaced by `<netA>` (the routed default network) and `<netB>` (the direct network between nodes), and home directories by `$HOME`. Nothing else is changed.

| Log | Script | What it shows | Report |
|---|---|---|---|
| `bt-env-probe-40298.out` | `00_env_probe` | Modules load (full probe output in `env/cluster-specs/2026-11-29-40298/`) | 4 |
| `bt-libtorch-probe-40301.out` | `01_libtorch_probe` | LibTorch builds and runs on a compute node, repeatable bit for bit | 4 |
| `bt-gpu-nvcc-42551.out` | an ad hoc GPU probe | The GPU node has no `nvcc` | 8 |
| `bt-build-test-40302.out` | `03_build_and_test` | Every test passes with LibTorch and OpenMP | 3 |
| `bt-build-mpi-42609.out` | `04_build_mpi` | The MPI build, every `ctest` test and the determinism test across layouts | 3 |
| `bt-determinism-42585.out` | `05_determinism` | Same `days.csv` and weights hash on every ranks × threads layout | 3 |
| `bt-serial-baseline-40305.out` | `10_serial_baseline` | First serial run and the per-bean training cost (M2) | 6 |
| `bt-serial-profile-42936.out` | `60_serial_profile` | Serial baseline: instinct time and each phase's share | 6 |
| `bt-profile-42935.out` | `59_profile` | Valgrind build and runs (results in `results/profile-42935/`) | 6 |
| `bt-omp-scaling-42584.out` | `50_omp_scaling` | OpenMP strong scaling, grid vs all pairs | 5.1, 7.1 |
| `bt-chunk-scaling-42605.out` | `54_chunk_scaling` | Training chunk size | 5.1, 7.2 |
| `bt-memory-42610.out` | `55_memory` | Memory per rank before and after owned-only storage | 7.3 |
| `bt-mpi-scaling-42611.out` | `51_mpi_scaling` | MPI strong scaling, 1–2 nodes, before the network fix | 5.2 |
| `bt-weak-scaling-42612.out` | `53_weak_scaling` | Weak scaling | 5.3 |
| `bt-net-probe-42826.out` … `bt-net-probe5-42846.out` | ad hoc probes around the same benchmark as `61_netprobe` (settings printed in each log) | Ping, interfaces and the all-gather micro-benchmark before and after the fix | 7.4 |
| `bt-netprobe-42946.out` | `61_netprobe` | The same check rerun from the committed script after the fix: 0.08 ms at 8 B, 0.20 ms at 351 kB | 7.4 |
| `bt-mpi-two-nodes-42883.out` | `57_mpi_two_nodes` | The 2-node MPI points after the network fix | 5.2 |
| `bt-gpu-forward-42932.out` | `58_gpu_forward` | The forward pass on one GPU | 8 |
| `bt-maps-talk-42561.out` | `52_maps_talk` | 30 maps, talk vs no talk | 5.5 |
| `bt-talk-teamwork-42823.out` | `56_talk_teamwork` | 480 colonies, talk × teamwork | 5.5 |
| `bt-msg-info-42878.out` | ad hoc job running `analysis/message_info.py` | Message information of the 480-colony runs | 5.5 |
