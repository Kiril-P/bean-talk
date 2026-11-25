# Source on SciTech before building or running:  source env/modules.sh
#
# Based on what worked in our Practice 2 (EESSI 2023.06, OpenMPI 4.1.6 with GCC 13.2.0).
# VERIFY AT M0: run slurm/00_env_probe.sbatch, check the names against
# env/cluster-specs/*/module-avail.txt, then remove this note.
# CUDA and LibTorch lines are added once the GPU build and the LibTorch test job work.

source /cvmfs/software.eessi.io/versions/2023.06/init/bash
module load OpenMPI/4.1.6-GCC-13.2.0
module load CMake/3.27.6-GCCcore-13.2.0
