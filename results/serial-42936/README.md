# Serial baseline and per-phase profile (SciTech job 42936, commit 1ab04f0)

`slurm/60_serial_profile.sbatch`: the default world (scale 1: 50 beans, 6 predators, 26 ticks a day), the full 1,000-step instinct, then 20 days with nights, on one hardware thread of fortran with `build-mpi/bean_talk`. Per-phase seconds are from `timings.csv`; the log is `results/logs/bt-serial-profile-42936.out`. (The "Maximum resident set size" in the log is `srun`'s own, not the program's.)

| | Seconds | Share |
|---|---:|---:|
| Instinct (imitation, before day 0) | 204.7 | |
| 20 days, of which: | 17.4 | 100% |
| Night training (PPO) | 17.06 | **98.1%** |
| Decide (our forward pass and sampling) | 0.29 | 1.7% |
| Sensing, moves, resolution, predators, births, I/O | 0.04 | 0.2% |

The whole run took 3 min 43 s, and training (the instinct plus the nights) was 99.8% of it. 767 fed beans trained over the 20 nights: **22.2 ms per fed bean per night**, about 0.85 ms per tick of its day. The instinct costs about 0.16 ms per bean, imitation step and tick (204.7 s ÷ (50 × 1,000 × 26), counting its 4 practice days in the total). 35 beans were alive at the end; weights hash `8724468e845973b1`.

This replaces an earlier profile run on a development workstation (96.8% training, 358 s instinct), which an earlier draft of the report cited.
