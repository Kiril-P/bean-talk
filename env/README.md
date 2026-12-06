# Environment

- `modules.sh`: modules to load before building. Pin exact versions here.
- `cluster-specs/`: output of `slurm/00_env_probe.sbatch` (`sinfo`, `lscpu`, `nvidia-smi`, `module avail`, compiler versions), one folder per probe run.
- Compiler flags live in `CMakeLists.txt`; note any changes here with the reason.

## SciTech, from the env probe (job 36633, 23 Nov 2026)

| Node | CPUs | RAM | GPUs |
|---|---|---|---|
| fortran | 2 × AMD EPYC 9755 (2 × 128 cores, 512 threads, AVX-512) | 756 GB | 2 × RTX 6000 |
| haskell | same | 406 GB | 2 × RTX 6000 Ada |
| julia | 2 × AMD EPYC 9745 (lscpu, job 40298) | 515 GB | 1 × RTX 6000 |

- Partitions: `cpu` (default, 7 days), `gpu` (3 days), `interactive` (8 h). All three nodes are in every partition.
- GPUs are only visible with `--gres=gpu:N`; the probe didn't request one, so `nvidia-smi` saw none.
- System compiler: GCC 14.2 (Debian). `module` is **not** defined in batch jobs: `env/modules.sh` loads EESSI first.
- Raw output: `cluster-specs/2026-11-23-36633/`.

## Modules (M0 done, env probe job 40298, 29 Nov 2026)

`env/modules.sh` loads EESSI 2023.06, `OpenMPI/4.1.6-GCC-13.2.0` and `CMake/3.27.6-GCCcore-13.2.0` (the same toolchain as our Practice 2): GCC 13.2.0, OpenMPI 4.1.6, CMake 3.27.6. Raw output: `cluster-specs/2026-11-29-40298/` (`module-list.txt` is the loaded toolchain; `compilers-system.txt` is the system GCC 14.2 before loading).

Two traps found on the way, both fixed:
- **EESSI's init script reads unset variables**, so a job script with `set -u` exits while sourcing it (jobs 36633 and 40295 recorded nothing after it). `modules.sh` turns `-u` off around it.
- **EESSI's loader picks its compat layer's old libstdc++ (GCC 10)**, so a program built with GCC 13 fails with `GLIBCXX_3.4.32 not found` (job 40299). `CMakeLists.txt` adds an rpath to the compiler's own libstdc++.

Three more found while scaling (5 Dec), all set in `modules.sh` with the evidence in its comments:
- **Open MPI's PSM3 path over the irdma NIC sometimes hangs in `MPI_Init`.** We use ob1 with shared memory and TCP.
- **Thread pinning puts every thread on one core**, because LibTorch brings its own OpenMP runtime. We don't pin.
- **Across nodes, TCP calls cost 10 ms each**: Open MPI's default event tick, plus a routed default network. Multi-node jobs set `mpi_event_tick_rate=1` and leave out the default-route network, which makes a 2-node Allgather of 351 kB 0.26 ms instead of 9.7 ms (report, section 7.4).

EESSI has no CUDA module, and the GPU node has no `nvcc` (probe job 42551), so our own CUDA kernel could not be built. The GPU probe (`slurm/02_gpu_probe.sbatch`) records what the GPU nodes have. The GPU test (`slurm/58_gpu_forward.sbatch`, report section 8) uses a PyTorch CUDA build instead, which brings its own CUDA runtime.

`perf` isn't installed on the compute nodes and `perf_event_paranoid` is 4, so hardware counters are closed to users. The profile (`slurm/59_profile.sbatch`) uses Valgrind from EESSI (`Valgrind/3.23.0-gompi-2023b`) on a build without `-march=native`, because Valgrind can't run AVX-512.

## Random123

Vendored in `third_party/random123/` (version 1.14.0, see `third_party/README.md`). Nothing to install.

## Building locally (development only)

Any C++17 compiler with GCC-style flags works for the day loop and the tests (results always come from SciTech):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

On a 32-bit x86 compiler add `-DCMAKE_CXX_FLAGS="-msse2 -mfpmath=sse"` so floating point uses SSE like x86-64 (x87 extended precision would change results). Without OpenMP support pass `-DBT_OPENMP=OFF`. Without `BT_TORCH` the binary runs but **beans do not train**; it says so on stderr and in `run.json`.

## LibTorch (M0 done)

- **Version 2.5.1, CPU, cxx11 ABI:** https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.5.1%2Bcpu.zip, unpacked in `~/libtorch` (each of us in our own home; the build takes `-DCMAKE_PREFIX_PATH=$HOME/libtorch`).
- **Runs on a compute node:** LibTorch probe job 40301 (julia): builds with GCC 13.2, 1 intra-op thread, repeatable bit for bit.
- **Every test passes on a compute node** with LibTorch and OpenMP, T5 and T6 included: `slurm/03_build_and_test.sbatch`, job 40302 (julia).
- **`ATEN_CPU_CAPABILITY=default` is required.** LibTorch's SIMD kernels (AVX2, AVX-512) give a bean different last bits depending on how many beans share its training chunk, which breaks T5 (the probe shows it: "T5 alone == in chunk of 32: NO"). The plain kernels don't. The trainer refuses to start without the variable; the Slurm scripts and ctest set it. Cost: training ~26 ms per bean per night in chunks of 32 (a development workstation, 1 thread), against ~61 ms for the spec's fallback of chunks of 1 with SIMD (`tests/bench_train.cpp`).
