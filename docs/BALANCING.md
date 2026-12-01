# Bean Talk: balancing rules

How the world's sizes are chosen so the loop stays balanced at any scale. The model is in [PROJECT.md](PROJECT.md) and the exact rules are in [IMPLEMENTATION.md](IMPLEMENTATION.md). This file owns every number that is **derived** rather than chosen.

The formulas live in three places that must agree: this file, [`analysis/balance.py`](../analysis/balance.py) and the C++ start-up code (test T1). If a formula changes, change all three in the same pull request.

## The idea

The world is one loop: fruit on the map → beans fed → kids → more foragers → trees emptied → beans unfed. To keep it balanced at any size, **we set a few knobs and derive everything else with formulas.** In the config, a derived value is written `auto`. Writing a number overrides it, and the calculator shows which checks that breaks:

```
python3 analysis/balance.py data/default.ini [overlays...] --scales 1 4 16 64 256
```

All distances are **Chebyshev** (max(|dx|, |dy|)) and movement is king steps (IMPLEMENTATION.md section 2), so the formulas use Chebyshev geometry. With the City at the centre of a W × W map:
- the average City-to-tree distance is **W/3**;
- the farthest cell is **W/2** away.

## Knobs we choose

| Knob | Config key | Start value | Meaning |
|---|---|---|---|
| Map width W | `world.width` | 64 | World size (the map is square) |
| Bean speed s | `beans.max_move` | 5 | King steps per tick |
| Sight V | `beans.sight_radius` | 8 | Cells (Chebyshev) |
| Mean fruit per tree F | `world.fruit_per_tree` | 5 | Daily total is T × F in both uniform and uneven worlds |
| Trips per day k | `balance.trips_per_day` | 3 | Round trips to an average tree a bean can make in a day |
| Tree spacing | `balance.tree_spacing` | 1.4 | Distance between trees, in sight radii |
| Talk over sight | `balance.talk_over_sight` | 1.5 | Talk range ÷ sight |
| Start fraction | `balance.start_fraction` | 0.3 | Starting beans ÷ population ceiling |
| Trees per predator | `balance.trees_per_predator` | 6 | Predator pressure (swept in the predator experiment) |
| Scale | `world.scale` | 1 | Multiplies map area, trees and starting beans |

These are starting values, to be tuned as we test (team decision, 25 Nov). Tuning is a config change plus a calculator run, not a design change.

## Derived values

| Quantity | Config key | Formula | Start world |
|---|---|---|---|
| **Ticks per day D** (= actions per day: one action and one signal per tick) | `time.ticks_per_day` | ⌈k × 2 × (W/3) ÷ s⌉ | **26** |
| Trees T | `world.tree_count` | round((W ÷ (spacing × V))²) | 33 |
| Population ceiling | — | T × F | 165 |
| Starting beans | `beans.start_count` | round(start fraction × T × F) | 50 |
| Predators | `predators.start_count` | max(1, round(T ÷ trees per predator)) | 6 |
| Talk range R | `comm.range` | ⌈talk over sight × V⌉ | 12 |
| Predator speed | `predators.max_move` | s + 1 | 6 |
| Eating time E | `predators.eat_ticks` | ⌈V ÷ s⌉ (just enough to run out of sight) | 2 |
| ID bits | — | 1 + ⌈log₂(max(T, T × F))⌉ (without the type bit: ⌈log₂(T + T × F)⌉) | 9 |
| Message bits B | `comm.message_bits` | ID bits + `ids.extra_bits` | 13 |
| Most MPI strips | — | ⌊W ÷ max(V, R, predator speed)⌋ (a strip must be at least as wide as anything a bean senses) | 5 |

With `world.scale` = k, the effective width is W × √k. Trees and starting beans follow from the formulas; a number written in their place is multiplied by k.

## Checks

The calculator fails a config that breaks one; the simulation refuses to start (IMPLEMENTATION.md section 3).

| Check | Rule | Why |
|---|---|---|
| Reach | D ≥ ⌈2 × (W/2) ÷ s⌉ | Every tree must be reachable and back in one day |
| Trips | 2 ≤ D × s ÷ (2 × W/3) ≤ 4 | Below 2, a bean can't feed itself and a kid, so the colony never grows. Above 4, one bean gathers plenty alone, so there is nothing to coordinate. At 2 or more, a full colony could carry at least twice the fruit there is, so trees empty during the day and "which trees still have fruit" is worth saying. |
| Sightings | V ≤ W ÷ √T ≤ 2V | Trees are usually out of sight, so tree knowledge has to come from memory and messages |
| Group tension | 3 ≤ F ≤ 6 | A group can't all eat from one tree, so it must split up or agree on the next one |
| Warnings | R > V | A warning reaches beyond sight |
| Chase | predator speed > s | Predators can catch up |
| Escape | E × s ≥ V | While a predator eats, a bean that runs at once gets out of its sight |
| Growth | start < T × F | The colony has room to grow |

## Scaled up

Map area, trees and beans × k; all checks pass.

| Scale | Map | Trees | Ticks per day | Max beans | Start beans | Predators | Message bits | Most strips |
|---|---|---|---|---|---|---|---|---|
| 1 | 64 | 33 | 26 | 165 | 50 | 6 | 13 | 5 |
| 4 | 128 | 131 | 52 | 655 | 196 | 22 | 15 | 10 |
| 16 | 256 | 522 | 103 | 2,610 | 783 | 87 | 17 | 21 |
| 64 | 512 | 2,090 | 205 | 10,450 | 3,135 | 348 | 19 | 42 |
| 256 | 1,024 | 8,359 | 410 | 41,795 | 12,538 | 1,393 | 21 | 85 |

## With one City, a bigger map needs longer days

Trees get further from home, so ticks per day grow with the map *width*.
- **For HPC this is fine.** The work per bean per tick stays the same, which is what weak scaling measures, so the results are clean when timed per tick and per night.
- **For learning it isn't.** A 410-tick day is a much harder problem than a 26-tick one, because memory and night training have to span the whole day.

**So the science runs use scale 1 to 4, and the larger scales are only for HPC measurements:** time per tick, time per night, and scaling. Those don't depend on how well beans learn.

How well the colony coordinates shows directly in its steady population. The ceiling means every fruit was collected every day; anything lower is fruit left on trees or lost to predators.

## Margins

The formulas assume an ideal bean: no wasted ticks. Real beans lose time to detours around predators, trips to trees that emptied, and waiting. A margin is only needed where that loss could break a check.

| Value | Margin? | Why |
|---|---|---|
| **Trips per day** | **Yes, built into k.** The minimum that works is 2; we target 3, which leaves about a third of each day for wasted time. | This is the one check a real bean can fall below unnoticed. `days.csv` logs achieved trips (`trips_mean`); if well-fed beans average below 2, raise k. |
| Reach | No | 26 ticks against 13 needed |
| Population ceiling | No | It's a hard bound, not an estimate |
| Sightings, group size, talk range | No | They are ranges, not thresholds |
| Escape (eating time) | **No, on purpose** | Tight by design: 2 ticks × 5 = 10 just beats sight 8, so only beans that react at once (seeing the attack or being warned) escape. That's what makes warnings worth sending. With eating time 1 the check fails (5 < 8): running alone can't get a bean out of sight. The calculator flags it, so that choice is made deliberately (`run.allow_unbalanced`). |
| MPI strips | No | A strip exactly as wide as anything a bean senses still only talks to its 2 neighbours |

## Changing the world

1. Change a knob in `[balance]` or a world value, in an overlay or `--set`; or override a derived value with a number.
2. Run `python3 analysis/balance.py data/default.ini <overlays> --scales 1 4 16 64 256`.
3. Every check must say `ok`. If one fails, the config is unbalanced: fix it, or record in the experiment's notes why the failure is intended and run with `--set run.allow_unbalanced=true`.
4. Changing `data/default.ini` itself needs a line in the decision log in [PROJECT.md](PROJECT.md).
