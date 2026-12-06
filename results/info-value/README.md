# How much could perfect tree messages be worth?

`analysis/info_value.cpp` runs the scripted forager (IMPLEMENTATION.md section 11.1) on 30 fresh maps for 5 days, twice from the same morning with the same draws:

- **sight**: it knows only the trees in its own sight, otherwise it walks to its favourite tree;
- **informed**: when no tree is in sight it is told the nearest tree that still has fruit, as if a perfect message reached every bean every tick.

Nothing learns, and the forager ignores predators in both arms. The gap is an upper bound on what tree messages could add to a colony that forages this way.

| World | Sight only | Informed | Gain per day [95% map bootstrap] | Caught per day |
|---|---:|---:|---:|---:|
| No predators | 101.6 | 101.4 | −0.2 [−4.2, +3.5] (−0.2%) | 0 → 0 |
| Uneven fruit, no predators | 97.3 | 94.5 | −2.8 [−6.4, +0.6] (−2.9%) | 0 → 0 |
| 3 predators | 75.7 | 88.6 | **+12.9 [+8.8, +16.8] (+17.1%)** | 7.3 → 4.6 |
| 6 predators (default) | 61.6 | 72.3 | **+10.7 [+5.6, +15.7] (+17.3%)** | 8.6 → 7.7 |

Fruit delivered per day, mean over 30 maps × 5 days.

**Reading.** Without predators, perfect information about trees is worth nothing: a bean finds a tree with fruit on its own about as fast as it could be told. With predators it is worth about 17%. Fewer beans are caught because they walk straight to a tree instead of searching, so they spend less time in the open. So a learned tree code could only ever pay off in the predator worlds, and there the ceiling is modest. Predator warnings were not tested here.

## Reproduce

Build the `info_value` target (BT_TORCH=ON), then:

```sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1
build/info_value --config data/default.ini --set predators.start_count=0 --seeds 30 --days 5 > nopred.csv
build/info_value --config data/default.ini --set predators.start_count=0 --set world.fruit_distribution=uneven --seeds 30 --days 5 > uneven-nopred.csv
build/info_value --config data/default.ini --set balance.trees_per_predator=12 --seeds 30 --days 5 > pred3.csv
build/info_value --config data/default.ini --seeds 30 --days 5 > pred6.csv
```

Columns: `seed,arm,day,beans_start,picked,delivered,lost_day_end,caught`.
