# Why MPI was slow across two nodes, and the fix (SciTech, 5 Dec 2026)

The MPI scaling job 42611 spent 69 s of a 74 s day in the all-gather on 2 nodes. That is 169 ms per tick, against 4 ms on one node. These small probes (2 CPUs, or 8 for the real-code run) found out why.

`agbench.c` times one tick's exchange: an `MPI_Allgather` of the counts and an `MPI_Allgatherv` of the records, 200 times. It runs with one rank on each of two nodes.

| Setting | 8 B | 28 kB | 351 kB | Job |
|---|---:|---:|---:|---|
| `modules.sh` before the fix (ob1, TCP) | 10.0 ms | 10.0 ms | 9.7 ms | 42826 |
| `btl_tcp_if_include` = either network alone | 10.0 ms | 10.0 ms | 21.6–40.7 ms | 42828 |
| `mpi_event_tick_rate=1` | 0.63 ms | 1.8 ms | 9.8 ms | 42839 |
| `mpi_event_tick_rate=1` + the direct network only | 0.07 ms | 0.15 ms | 0.29 ms | 42839 |
| `modules.sh` after the fix | **0.05 ms** | **0.07 ms** | **0.26 ms** | 42846 |
| UCX over TCP | failed to start | | | 42839 |
| `slurm/61_netprobe.sbatch`, rerun from the committed script | 0.08 ms | 0.08 ms | 0.20 ms | 42946 |

- Ping between the nodes takes 0.065 ms on the direct network and 0.6 ms on the default-route network. So a flat 10 ms for any size is not the wire. It is Open MPI's event loop, which progresses TCP every 10 ms unless told otherwise (`mpi_event_tick_rate`, default -1).
- The fix in `env/modules.sh` applies only when the job has more than one node. It sets the tick to 1 µs and excludes loopback and the network of the node's default route (worked out with `ip route` at run time, so no address is written in the repo).

**Real code** (job 42841, `netfix-42841-timings.txt`): world scale 64, one day (205 ticks), `instinct.days = 0`, chunk 8, grid sensing, 4 threads per rank. All three runs end with weights hash `3af37e491da78f4a`.

| Run | All-gather | Whole day (all phases) |
|---|---:|---:|
| 1 node, 1 rank | 0.01 s | 8.0 s |
| 2 nodes, 1 rank each, before | 2.13 s | 7.0 s |
| 2 nodes, 1 rank each, fixed | 0.37 s | 5.3 s |
