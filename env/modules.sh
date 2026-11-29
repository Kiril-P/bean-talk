# Source on SciTech before building or running:  source env/modules.sh
#
# Verified at M0 (29 Nov 2026, env probe job 40295): EESSI 2023.06 provides both modules
# below; they are the same toolchain as our Practice 2. EESSI has no CUDA module (the GPU
# build uses the system CUDA: see env/README.md).
#
# EESSI's init script reads unset variables, so a job script running with `set -u` exits
# while sourcing it (that is why job 36633 recorded nothing after `module avail`). Turn
# `-u` off around it and restore the caller's setting afterwards.

case $- in *u*) _bt_had_u=1; set +u ;; *) _bt_had_u=0 ;; esac
source /cvmfs/software.eessi.io/versions/2023.06/init/bash
module load OpenMPI/4.1.6-GCC-13.2.0
module load CMake/3.27.6-GCCcore-13.2.0
if [ "$_bt_had_u" = 1 ]; then set -u; fi
unset _bt_had_u
