# 30 maps, talk vs no talk, in one MPI job (SciTech job 42561, commit 630af77)

`slurm/52_maps_talk.sbatch`: `parallel.maps = 30` splits 30 MPI ranks (4 OpenMP threads each, 120 CPUs on one node) into 30 groups. Map g uses seed g + 1. Default world (scale 1), 3 predators (`balance.trees_per_predator = 12`), 100 days, training on, grid sensing, `comm.csv` every tick. Then the same 30 maps with `comm.beans_talk = false` (`data/exp/a_no_comm.ini`), trained silent from the start. Each arm took 4 min 49 s of wall time (`sacct`), including a 1,000-step instinct per map (172 s).

## Outcomes (paired by map, 95% map bootstrap)

| Outcome | Talk | No talk | Talk − no talk |
|---|---:|---:|---:|
| Nights survived (of 100) | 81.4 | 73.6 | +7.8 [−6.0, +21.3] |
| Alive at day 100 | 18/30 | 14/30 | |
| Lifetime fruit delivered | 3,094 | 3,163 | −68 [−623, +494] |
| Fruit per bean-day | 0.984 | 0.985 | −0.001 [−0.006, +0.004] |
| Caught per 100 bean-days | 20.45 | 18.81 | +1.64 [−0.55, +3.95] |

**No benefit from talking.** Foraging per bean is identical, and the survival and catch differences are within noise. This matches the earlier colony studies ([EXPERIMENT_FINDINGS.md](../../docs/EXPERIMENT_FINDINGS.md)). `paired/` has the daily paired table and plot from `analysis/paired.py`.

## What the messages say (`message_info.txt`)

From `analysis/message_info.py` on the talking arm's `comm.csv`. It gives the mutual information in bits between the sender's 16-bit message and facts about the sender. The table uses the most informative single bit; the shuffled baseline is about 0.0001–0.0007.

| Fact about the sender | Days 0–9 (30 maps) | Days 90–99 (18 surviving maps) |
|---|---:|---:|
| In the City | 0.017 | 0.036 |
| Its action type | 0.002 | 0.015 |
| Sees a tree | 0.004 | 0.017 |
| Carrying fruit | 0.002 | 0.013 |
| Sees a predator | 0.001 | 0.005 |

The messages drift towards reflecting the sender's own state as the networks train. That shows the training reaches the message head. But it stays at hundredths of a bit, and listeners don't turn it into more fruit or fewer catches. Messages are about half ones (0.501), the same as untrained networks.

Raw run folders (with `comm.csv`) stay on the cluster in `results/runs/maps-*-42561`.
