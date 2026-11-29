# Environment

- `modules.sh`: modules to load before building. Pin exact versions here.
- `cluster-specs/`: output of `slurm/00_env_probe.sbatch` (`sinfo`, `lscpu`, `nvidia-smi`, `module avail`, compiler versions), one folder per probe run.
- Compiler flags live in `CMakeLists.txt`; note any changes here with the reason.

## SciTech, from the env probe (job 36633, 23 Nov 2026)

| Node | CPUs | RAM | GPUs |
|---|---|---|---|
| fortran | 2 × AMD EPYC 9755 (2 × 128 cores, 512 threads, AVX-512) | 756 GB | 2 × RTX 6000 |
| haskell | same | 406 GB | 2 × RTX 6000 Ada |
| julia | same | 515 GB | 1 × RTX 6000 |

- Partitions: `cpu` (default, 7 days), `gpu` (3 days), `interactive` (8 h). All three nodes are in every partition.
- GPUs are only visible with `--gres=gpu:N`; the probe didn't request one, so `nvidia-smi` saw none.
- System compiler: GCC 14.2 (Debian). `module` is **not** defined in batch jobs: `env/modules.sh` loads EESSI first.
- Raw output: `cluster-specs/2026-11-23-36633/`.

## Known good (from our Practice 2, 14 Oct 2026)

EESSI 2023.06 with `OpenMPI/4.1.6-GCC-13.2.0` (`mpicc` and `mpirun` from `/cvmfs/software.eessi.io/versions/2023.06/...`), partition `cpu`. Pin the exact `module load` lines in `modules.sh` after the env probe (milestone M0).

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

## LibTorch

Record here: the LibTorch version and download URL (CPU, cxx11 ABI), where it is unpacked on SciTech, and the Slurm job that proved it runs on a compute node. Docs: `docs/IMPLEMENTATION.md` section 1.
