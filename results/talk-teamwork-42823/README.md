# Talk × teamwork, 120 maps per cell, with predators (SciTech job 42823, commit 1ab04f0)

`slurm/56_talk_teamwork.sbatch`: the 30-map run (`results/maps-talk-42561`) hinted that talking colonies survive longer (+7.8 nights, not significant). This job asks whether that holds over 4× as many maps, and whether talking helps once the reward is mostly the colony's.

- 2 × 2 design: talk vs no talk (`data/exp/a_no_comm.ini`) × `reward.teamwork_weight` 0.5 (default) vs 0.9.
- 120 maps per cell, seeds 1–120. Talk and no talk share the seed, so they form a pair.
- Same world as 42561: scale 1, 3 predators (`balance.trees_per_predator = 12`), 100 days, training on, grid sensing, `comm.csv` every tick.
- Many-maps MPI layer: each `srun` step is 30 maps (30 ranks × 4 threads, 120 CPUs on one node), 16 steps in total.
- 1 h 12 min wall time for all 480 colonies, about 145 CPU-hours.

Seeds 1–30 at teamwork 0.5 reproduce the 42561 run exactly (same table), although the binary is three commits newer.

## Outcomes (`outcomes.md`, from `analysis/talk_outcomes.py`, 95% map bootstrap)

| Teamwork 0.5 (default) | Talk | No talk | Talk − no talk |
|---|---:|---:|---:|
| Nights survived (of 100) | 73.4 | 74.8 | −1.4 [−9.1, +6.1] |
| Alive at day 100 | 61/120 | 66/120 | −0.04 [−0.16, +0.08] |
| Lifetime fruit delivered | 2,801 | 3,094 | **−293 [−558, −24]** |
| Fruit per bean-day | 0.983 | 0.985 | −0.002 [−0.005, +0.000] |
| Caught per 100 bean-days | 20.0 | 19.6 | +0.4 [−0.9, +1.7] |

| Teamwork 0.9 | Talk | No talk | Talk − no talk |
|---|---:|---:|---:|
| Nights survived (of 100) | 67.0 | 72.7 | −5.7 [−12.9, +1.5] |
| Alive at day 100 | 54/120 | 61/120 | −0.06 [−0.18, +0.06] |
| Lifetime fruit delivered | 2,744 | 2,931 | −187 [−462, +82] |
| Fruit per bean-day | 0.981 | 0.983 | −0.002 [−0.005, +0.001] |
| Caught per 100 bean-days | 18.4 | 19.3 | −0.9 [−2.1, +0.2] |

Interaction (talk effect at 0.9 minus at 0.5): nights −4.3 [−14.4, +5.4], fruit per bean-day +0.000 [−0.003, +0.004]. No outcome's interval excludes zero.

**Reading.**
- **Talking doesn't help, with either reward.** The +7.8 nights from 30 maps was noise: with 120 maps it is −1.4.
- The only interval that excludes zero is **against** talking: talking colonies deliver 293 less fruit over their lives at teamwork 0.5. That comes from slightly smaller populations (`paired-tw05/outcomes.png`), not from foraging worse per bean, which is identical.
- Rewarding the colony more (0.9) doesn't make talk useful.

## What the messages say (`message_info-tw05.txt`, `message_info-tw09.txt`)

Mutual information (bits) between the best single message bit and a fact about the sender, from `analysis/message_info.py`. The shuffled baseline is 0.0001–0.0009.

| Fact | Days 0–9, tw 0.5 | Days 90–99, tw 0.5 (57 maps) | Days 0–9, tw 0.9 | Days 90–99, tw 0.9 (52 maps) |
|---|---:|---:|---:|---:|
| In the City | 0.017 | 0.036 | 0.017 | 0.033 |
| Sees a tree | 0.004 | 0.019 | 0.004 | 0.016 |
| Action type | 0.002 | 0.015 | 0.002 | 0.015 |
| Carrying fruit | 0.002 | 0.012 | 0.002 | 0.010 |
| Sees a predator | 0.001 | 0.005 | 0.001 | 0.003 |

Messages drift towards the sender's own state as training goes on, by the same amount under both rewards, and stay at hundredths of a bit.

## Files

- `runs/`: `days.csv` and `run.json` of all 480 colonies. `comm.csv` stays on the cluster in `results/runs/tw*-42823`.
- `paired-tw05/`, `paired-tw09/`: `analysis/paired.py` daily tables and plots.

```sh
python analysis/talk_outcomes.py results/talk-teamwork-42823/runs --prefix tw05 --prefix tw09
python analysis/paired.py --control results/talk-teamwork-42823/runs/tw05-notalk-s* \
    --treatment results/talk-teamwork-42823/runs/tw05-talk-s* --out <dir> --control-label notalk --treatment-label talk
```
