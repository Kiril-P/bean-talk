# Can long training produce useful food signals?

This study uses a 48 × 48 map with 16 trees, 19 starting beans, 64 fruit per day, eight-bit messages and zero predators. Each day, eight trees start with one fruit and eight with seven. Beans use the normal food rewards and four nightly PPO passes. They choose their own signals. No role, message meaning or communication reward is assigned.

Each map starts the intact and muted training arms from the same checkpoint. Muting zeros the wire while retaining the same weights, observations apart from message bits, network shape and training routine. The only fresh instance of the optimizer is at the start of training. Checkpoints store frozen morning states and are intended for evaluation. Full training trajectories store tick-level observations, actions, signals, delivered messages, and rewards for replay and later analysis.

## Staging

Eight pilot seeds run for 100 nights. Advance if at least six pairs survive, the median surviving muted colony delivers at most 90% of all fruit over the final 20 days, and at least six muted colonies exhibit at least one opportunity per held-out day at the median. An opportunity is a noncarrying bean hearing a sender that could see a currently rich tree one tick earlier, while the tree remains rich and farther from the receiver than its sight range. A rich tree has more than four fruit left. The gate also checks available storage against the pilot archive size.

The full study uses 30 fresh pairs for up to 2,000 nights, with checks at 0, 100, 500, 1,000 and 2,000. At each living intact checkpoint we compare real, muted and shuffled inputs on the same ten fresh layouts and matched random draws with frozen weights. The separately trained muted cohort also has ten muted evaluation trials per layout. In addition, the same checkpoint is tested on its training layout for diagnostics.

## Decision rule

The primary result is the mean extra fruit per day with intact messages versus each control at night 2,000, plus how those gaps changed from night zero on the same surviving maps. To claim useful learned messages, the lower bounds of the map-level 95% bootstrap intervals should exceed zero for both controls and for both changes. Report the survivor denominators and withhold the general conclusion if fewer than 20 intact colonies reach that checkpoint. The paired lifetime food, survival and starvation summaries include all 30 map pairs. Bootstrap intervals use maps as the independent units.

The study tests communication in this combined environment. It provides no isolated estimates of the effects of predator removal, channel size, colony size or uneven fruit.

## Reproduce

Build the LibTorch release target and run `python3 analysis/food_study.py smoke build/natural_study OUTPUT REVISION` from the checkout. The pilot and full stages use the same command with `pilot` or `full`. Use the Slurm script for cluster jobs and make the full job depend on a successful pilot. A completed map is published only after both arms pass validation, and each archived file is indexed with SHA-256.
