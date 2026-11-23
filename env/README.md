# Environment

- `modules.sh`: modules to load before building. Pin exact versions here.
- `cluster-specs/`: output of `slurm/00_env_probe.sbatch` (`sinfo`, `lscpu`, `nvidia-smi`, `module avail`, compiler versions), one folder per probe run.
- Compiler flags live in `CMakeLists.txt`; note any changes here with the reason.
