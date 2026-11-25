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

## LibTorch

Record here: the LibTorch version and download URL (CPU, cxx11 ABI), where it is unpacked on SciTech, and the Slurm job that proved it runs on a compute node. Docs: `docs/IMPLEMENTATION.md` section 1.
