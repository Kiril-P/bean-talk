# Do the beans learn? (29 Nov, SciTech)

## In short
- **The starting instinct works.** Beans forage from day 0 (94 fruit on day 0; without the instinct, 0).
- **Learning (PPO) doesn't work yet.** In every setting, trained beans do no better than beans that never train, and usually worse.
- **Talking doesn't help yet.** Messages are still random (about 50% ones), as you'd expect while nothing learns.
- **The only thing that improves colonies is selection** (`ranking.method = food`: the best deliverers are fed and breed first). It works just as well without learning.
- **Predators:** with the default 6, every colony dies within about 10 days. With 3 (`balance.trees_per_predator = 12`), colonies can last 100 days.

**What the team needs to decide:** how to change PPO (its rules are PINNED). See the end.

## Setup
Start world, 100 days, 1 core per run, 2 seeds per setting, on julia. **"Frozen" = `ppo.epochs = 0`**: same instinct, births and deaths, but no learning. It's the control, and learning means beating it. Without predators, **colony size** is the measure (each night the colony becomes the fruit delivered that day).

Each folder here has one run's `days.csv` and `run.json` (its full config). The `summary-*.txt` files come from `python3 analysis/learning.py <folders> --block 20`.

## Results
**No predators** (colony size, mean of days 80–99):

| Setting | Beans |
|---|---|
| frozen | 124 |
| PPO (default) | 101 |
| PPO, own reward only | 107 |
| PPO, 16 epochs | 60 |
| PPO, learning rate 0.001 / 0.003 | 83 / 15 |
| PPO + critic trained in the instinct | 115 |
| food ranking, frozen | **144** |
| food ranking + PPO | 141 |

**3 predators** (colony at the end; "died" = extinct before day 100):

| Setting | Result |
|---|---|
| frozen | 24 (1 of 2 seeds died) |
| PPO, no critic | 24 |
| PPO + critic | both died by day ~50 |
| PPO + critic, **no talking** | 18 (1 of 2 died) |
| PPO + critic + food ranking | **60, both survived** |

So training more or harder makes things worse, and no setting makes trained beans beat frozen ones.

## What was changed on the way
- Instinct imitation: 200 → **1000 steps** at rate 0.003. At 200 steps a bean picked the nearest tree only 18% of the time, because all 9 bits of a tree ID must be right; at 1000 it's 46%. Colony without predators: 53 → 124.
- New switch `instinct.train_value` (default **off**): also teach the critic in the instinct. Tested; no clear gain.

## Why PPO fails (best guess) and what to try
Each bean learns once a night from **one 26-tick day**, and its advantages are normalised over that day alone. So every update is the same size even when the day taught it nothing, and kids inherit these noisy changes, which add up down each family line.

**Recommended next step (needs the team, PINNED section 18):** train each bean on its **last few days** (for example 5), not just today. That gives 5× the data per update and much less noise, and it's still "each bean learns only from its own experience". A switch like `ppo.history_days` can be tested with the same sweep jobs (`slurm/30`–`32`).

Until learning works, the communication experiments (talk vs no talk, silencing) can't show anything.

| Sweep | Job | Script | Folders |
|---|---|---|---|
| 1: 200-step instinct | 40322 | `slurm/30_learning_sweep.sbatch` at 7d4ab92 | `sweep1-*` |
| 2: 1000-step instinct | 40341 | `slurm/30_learning_sweep.sbatch` | `learn-*` |
| Training variants | 40353, 40376 | `slurm/31_training_variants.sbatch` | `var-*` |
| Critic and talk | 40397 | `slurm/32_critic_and_talk.sbatch` | `crit-*` |
