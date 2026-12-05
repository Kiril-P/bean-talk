# EuroHPC scale-up plan

**What we would ask for, and why.** A EuroHPC *Benchmark* access call (CPU partition) to run Bean Talk where the research question gets an answer worth having. That means hundreds of independent maps per experimental arm, in worlds where information is valuable (section 6.4 of the [report](../report/REPORT.md)), and worlds of tens of thousands of learning agents. Our SciTech allocation (128 hardware threads per user) allows about 30 maps per arm at the smallest world, or one large world at a time.

## Why the code is ready to scale

- **Two MPI layers already in the code.** The many-maps layer (`parallel.maps`, `MPI_Comm_split`) runs independent maps with no communication between groups, so ensembles scale perfectly with nodes. Inside a map, MPI by bean spreads the networks and their training over ranks and nodes with one `MPI_Allgatherv` per tick.
- **Correctness doesn't depend on the machine.** Results are bit-identical on any thread and rank count (tests T2/T3), so a run on a EuroHPC system can be checked against a SciTech run of the same config.
- **No GPU dependence.** 97% of the time is per-bean PPO training on the CPU (LibTorch, 1 thread per chunk). This fits CPU partitions such as LUMI-C, MareNostrum 5 GPP or Discoverer.

## Measured basis for the estimate

<!-- MEASURED -->

## Resource estimate

<!-- ESTIMATE -->

## Risks and how we handle them

- **Serial part inside a map.** Resolution, feeding and births are replicated on every rank. At large ranks per map the all-gather and the replicated work bound the speedup (measured in the report, section 5). Mitigation: prefer more maps with fewer ranks each. Map strips with halo exchange (designed, IMPLEMENTATION.md 20.5) would cut the replicated sensing state.
- **Storage.** `comm.csv` every tick is about 4.6 M rows per day at scale 256. Ensemble runs log every 10th tick and keep only `days.csv` and checkpoints.
- **Portability.** LibTorch 2.5.1 CPU and Open MPI 4.1 or newer, plus `ATEN_CPU_CAPABILITY=default` for bit-identical maths. The build is CMake with no system-specific code.
