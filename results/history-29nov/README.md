# Training on the last 5 or 10 days (29 Nov, SciTech job 40455)

Test switch `ppo.history_days` (IMPLEMENTATION.md section 18): each bean trains on its own last N days instead of today only. Default 1 = the LOCKED rule; this is a test.

Same setup as `results/learning-29nov` (start world, 100 days, 1 core, 2 seeds). The controls come from there; `history_days` doesn't change them.

## In short
- **5 days stops PPO from wearing away the instinct, but it still doesn't beat beans that never train.** Without predators: 117 beans vs 101 for one-day PPO and 124 frozen.
- **First small sign of something learned:** with 5 days, fruit lost at day end (beans still carrying when the day ends) falls from 0.14 to 0.08 per bean, below frozen (0.11) and one-day PPO (0.19). It's only 2 seeds, so it isn't proven.
- **With 3 predators nothing improves**, and **talking still shows no benefit** (with talk 16 and 0 at the end, without talk 34 and 0).
- **It's expensive:** 5 days took 30–65 min per run, and 10 days ran out of its 1.5 h limit at about day 70.

## Results
**No predators**: beans, mean of days 80–99 (h10 is days 60–79, since it stopped about day 70):

| Setting | Beans | Lost at day end per bean |
|---|---|---|
| frozen (control) | 124 | 0.105 |
| PPO, today only (default) | 101 | 0.190 |
| PPO, today only, learning rate 0.0001 | 113 | 0.178 |
| **PPO, last 5 days** | **117** | **0.083** |
| PPO, last 10 days | ~110 | 0.121 |

**3 predators**, colony at the end:

| Setting | Result |
|---|---|
| frozen (control) | 24 (1 of 2 seeds died) |
| PPO, today only | 24 |
| PPO, last 5 days | 16 (1 of 2 died) |
| PPO, last 5 days, no talking | 34 (1 of 2 died) |
| PPO, last 5 days, food ranking | 58, both survived (same as food ranking without it) |

## What it means
More data per update clearly makes PPO less harmful. The fall in lost fruit is the first thing that looks like learning rather than drift. But colonies still don't grow beyond the frozen control, and predators still win. 5 days alone isn't enough.

Each folder has the run's `days.csv` and `run.json`; `summary-history.txt` comes from `python3 analysis/learning.py <folders> --block 20`. Script: `slurm/33_history_days.sbatch` at bf24567.
