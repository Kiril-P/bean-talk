# Memory per rank, before and after owned-only storage (SciTech job 42610)

`slurm/55_memory.sbatch bt-old/bean_talk build-mpi/bean_talk`: world scale 64 (3,135 starting beans, up to 10,450), the instinct with 1 imitation step and one day, 16 threads per rank, on 1, 2, 4 and 8 ranks (8 = 2 nodes). The peak resident memory of every rank is from `/usr/bin/time`. "Before" is the binary at 630af77, where every rank stored the weights, Adam state and day logs of all `max_beans` beans. "After" is 1ab04f0, where a rank stores them only for its own beans (slot = bean ÷ ranks).

| Ranks | Before: GiB per rank (max) | After: GiB per rank (max) | Before: total GiB | After: total GiB |
|---:|---:|---:|---:|---:|
| 1 | 17.4 | 17.4 | 17.4 | 17.4 |
| 2 | 17.4 | 9.5 | 34.7 | 19.0 |
| 4 | 17.4 | 5.5 | 69.5 | 22.1 |
| 8 | 17.4 | 3.6 | 139.0 | 28.5 |

Before, a rank needed 17.4 GiB on any rank count, so more ranks split the work but could never fit a bigger world. After, it is about 1.6 GiB that every rank keeps (snapshot, rewards, per-bean scratch) plus 15.8 GiB ÷ ranks, which fits all four points. All 8 runs end with the same weights hash (ce9e58e36d38cca9). Raw output: `memory.txt`.
