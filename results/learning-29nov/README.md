# Do the beans learn? First sweeps on SciTech (29 Nov)

Start world, scale 1, one core per run, 100 days, 2 seeds per setting, on julia. Each folder holds one run's `days.csv` and `run.json` (its full config). The `summary-*.txt` files come from `python3 analysis/learning.py <folders> --block 20`.

| Sweep | Job | Commit | Script |
|---|---|---|---|
| 1: instinct with 200 imitation steps | 40322 | 7d4ab92 | `slurm/30_learning_sweep.sbatch` at that commit (folders `sweep1-*`) |
| 2: instinct with 1000 steps at 0.003 | 40341 | 7ef7f24 | `slurm/30_learning_sweep.sbatch` (folders `learn-*`) |
| Training variants, no predators | 40353, 40376 | 7ef7f24 binary | `slurm/31_training_variants.sbatch` (folders `var-*`) |

**How to read it.** "frozen" runs set `ppo.epochs = 0`: they have the same instinct, births and deaths, but nobody learns. They are the control. Without predators, **colony size is the measure**: each night the colony becomes exactly the fruit delivered that day (fed + births = store, at most 165). So fruit per bean always sits near 1, and a colony that grows is bringing home more.

## Results

**1. The sharper instinct works.** At 200 steps a bean chose the nearest visible tree only 18% of the time. A whole 9-bit ID only comes out right if every bit is almost certain. At 1000 steps it's 46%, and day 0 delivers 94 fruit (the scripted forager: about 100).

| Colony size, no predators (mean of days 80–99) | 200 steps | 1000 steps |
|---|---|---|
| frozen | 53 | 124 |
| trained (default PPO) | 51 | 101 |

With 3 predators (`trees_per_predator = 12`), colonies now survive all 100 days (frozen: about 38 beans). With 200 steps they died out around day 20. **With the default 6 predators, every colony died within about 10 days**, trained or not.

**2. PPO as specified makes the beans worse.** The more it changes the weights, the faster the colony shrinks.

| No predators, 1000-step instinct | Days 0–19 | Days 80–99 | Fruit lost at day end, per bean (days 80–99) |
|---|---|---|---|
| frozen (no learning) | 122 | 124 | 0.11 |
| default PPO (lr 3e-4, 4 epochs) | 119 | 101 | 0.19 |
| PPO, no entropy bonus | 116 | 97 | 0.24 |
| PPO, own reward only (w = 0) | 117 | 107 | 0.12 |
| PPO, lr 1e-3 | 104 | 83 | 0.24 |
| PPO, 16 epochs | 113 | 60 | 0.12 |
| PPO, lr 1e-3, 8 epochs, no entropy | 104 | 80 | 0.27 |
| PPO, lr 3e-3 | 74 | 15 | 0.29 |
| **food ranking + PPO** | 121 | **141** | 0.07 |
| **food ranking, frozen** | 128 | **144** | 0.05 |

With 3 predators, trained colonies end at 22–28 beans and frozen ones at about 38.

**3. The only improvement over time is selection, not learning.** Food ranking (`ranking.method = food`, an allowed extra) feeds and breeds the best deliverers first. The colony grows from about 121 to 144 beans and day-end losses halve. It does just as well with learning switched off.

**4. No communication yet.** Message bits are about 50% ones in every run (days 80–99): still random, as you'd expect while learning doesn't work.

**Cost:** the 1000-step instinct takes about 490 s per run on one julia core, before day 0. A 100-day run with no predators takes about 12 minutes in total.

## What this means

The model, the instinct and the HPC side work, and runs are repeatable. **The thing blocking "do they learn to cooperate by talking" is that the nightly PPO step doesn't learn anything useful yet:** it slowly erodes the instinct instead of improving it. Changing PPO numbers (rate, epochs, entropy, reward weight) only changes how fast that happens.

**Likely cause, for the team to check** (these are PINNED PPO rules in IMPLEMENTATION.md section 18, so this is not changed here):
- Each bean learns from **one 26-tick day** and normalises its advantages over that day alone. So every night's update has the same size whether or not the day held any information.
- The value head **starts untrained** (it's random, and the instinct doesn't train it), so the advantages are mostly noise for many nights.
- Each kid **inherits its parent's weights**, so these small random updates add up down a lineage like a random walk away from the instinct.

**Recommended next step (one):** add the value head to the instinct's imitation. It would learn the scripted forager's discounted returns from the practice days, so PPO starts with a sensible critic instead of a random one. This keeps PPO exactly as specified and changes only section 11.1 (the instinct, already a team-approved addition). It's cheap to test with the same `30` and `31` sweeps. If it isn't enough, the next things to discuss are the PINNED per-day advantage normalisation, and training on several days of logs instead of one.

**Predators:** at the default 6, colonies die within about 10 days whatever the brains do. The team should decide on predator pressure (`balance.trees_per_predator` is TUNABLE; 12 gives colonies that survive) before any science runs.
