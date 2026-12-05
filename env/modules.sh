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

# MPI transport (5 Dec 2026, jobs 42560 and 42565): Open MPI's default picks PSM3 over the
# nodes' irdma NIC, and MPI_Init sometimes hangs there for the whole job. Use the ob1 layer
# with shared memory inside a node and TCP between nodes, and PMIx's native security (the
# munge plugin isn't installed).
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp OMPI_MCA_mtl=^psm3,ofi PMIX_MCA_psec=native
# Between nodes (5 Dec 2026, probes 42826, 42828, 42839, 42841): by default Open MPI only
# progresses TCP every 10 ms (mpi_event_tick_rate), so every collective across nodes cost
# 10 ms even for 8 bytes. And the nodes' default route is a routed network (ping 0.6 ms),
# while a second network links them directly (ping 0.065 ms). So in a multi-node job,
# progress TCP every microsecond and leave the default-route network out when the node has
# another one. 2 ranks on 2 nodes, Allgather + Allgatherv: 10.0 -> 0.07 ms for 8 bytes,
# 9.7 -> 0.29 ms for 351 kB; bean_talk at scale 64 on 2 nodes: all-gather 2.13 -> 0.37 s
# per day, same hash. Single-node jobs (shared memory) are left as they were.
if [ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]; then
    export OMPI_MCA_mpi_event_tick_rate=1
    _bt_dev=$(ip -o -4 route show default 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "dev") { print $(i + 1); exit }}')
    _bt_net=$(ip -o -4 route show dev "$_bt_dev" proto kernel scope link 2>/dev/null | awk '{print $1; exit}')
    if [ -n "$_bt_net" ] && [ "$(ip -o -4 addr show scope global | wc -l)" -gt 1 ]; then
        export OMPI_MCA_btl_tcp_if_exclude="127.0.0.0/8,$_bt_net"
    fi
    unset _bt_dev _bt_net
fi
# Don't pin OpenMP threads (no OMP_PROC_BIND / OMP_PLACES): LibTorch ships its own OpenMP
# runtime, and with pinning on, the two runtimes leave all our threads on one core
# (probe 42583: 8 pinned threads 15.4 s, 8 unpinned 7.9 s, 1 thread 18.3 s). Slurm's
# cgroup already keeps each task on its own CPUs.
unset OMP_PROC_BIND OMP_PLACES
