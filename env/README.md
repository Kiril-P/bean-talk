# Environment

- `modules.sh`: modules to load before building. Pin exact versions here.
- `cluster-specs/`: output of `slurm/00_env_probe.sbatch` (`sinfo`, `lscpu`, `nvidia-smi`, `module avail`, compiler versions), one folder per probe run.
- Compiler flags live in `CMakeLists.txt`; note any changes here with the reason.

## Known good (from our Practice 2, 14 Oct 2026)

EESSI 2023.06 with `OpenMPI/4.1.6-GCC-13.2.0` (`mpicc` and `mpirun` from `/cvmfs/software.eessi.io/versions/2023.06/...`), partition `cpu`. Pin the exact `module load` lines in `modules.sh` after the env probe (milestone M0).

## LibTorch

Record here: the LibTorch version and download URL (CPU, cxx11 ABI), where it is unpacked on SciTech, and the Slurm job that proved it runs on a compute node. Docs: `docs/IMPLEMENTATION.md` section 1.
