# Do longer-lived colonies develop useful communication around uneven food?

Each of 30 new maps (seeds 401–430) starts two colonies with the same geometry, learned foraging instinct and weights, 50 beans and three predators. The original colony starts each day with five fruit on each of 33 trees. The experimental colony starts with nine on 16 trees, one on 16 trees, and five on the remaining tree. The deterministic placement changes each morning. Both have 165 fruit. Fruit is visible at ordinary sight range; five fruit gives the same sensory input in both worlds. The ordinary trainer gives each surviving, fed bean one actual day of its own experience. Messages have no assigned meanings or special rewards.

## What counts as evidence

Train for 300 nights or until extinction. At nights 0, 10, 30, 100, 200 and 300, evaluate each living colony with learning frozen. Use ten trials on each of the home and unfamiliar layout conditions, with intact, muted and shuffled messages. All channel variants in a trial see the same initial world.

The primary test on night 200 measures how much the advantage of real over shuffled messages on unfamiliar layouts has grown since night zero, in fruit per starting bean. Compare that change between the uneven and uniform colonies on the same maps. To examine additional time, compare each ecology's night-100 gap with its night-200 and night-300 gaps on maps surviving both checkpoints. Report map counts, colony extinction, predator catches and paired uncertainty. A later colony includes descendants; longer follow-up combines experience, reproduction and selection. Staying alive long enough to reach a checkpoint can select a distinctive group of colonies.

## Replaying a run and reusing experience

Each completed map has a uniform and uneven subdirectory. Each contains the daily colony outcomes, config, code and executable identities, SHA-256 index, frozen evaluations, and a compressed trajectory with every daylight decision in the training colony. Dusk and night records identify terminal actions, feeding, starvation and births. Bean slots can be reused after death; join records by map, ecology, life number, day and tick. During offline analysis, keep training and test splits separate by map. Exact observations and sampled policy probabilities support later imitation or offline learning experiments. Reusing an old policy's actions requires a suitable offline method; the ordinary on-policy PPO update expects freshly sampled trajectories.

To play a day locally, export a self-contained HTML replay. Open the file, select a bean, and scrub through its actions and messages.

```sh
python3 analysis/view_long_day.py /path/to/trajectory.bin.gz --day 0 --out day-0.html
```

For a quick archive census use:

```sh
python3 analysis/read_trajectory.py /path/to/trajectory.bin.gz --summary
```

For frozen evaluations, the checkpoint, settings, random seeds and control identify an exact replay. To export every decision in the shuffled-message replay of held-out trial 1 after 100 nights on uneven map 401, run this from the recorded checkout with its original executable:

```sh
build/natural_study replay-trace /path/to/checkpoints/day-100-copies-1.bin \
  /path/to/new-trial.bin.gz 401 300 1 10 heldout 1 shuffle world.fruit_distribution=uneven
```

Later checkpoints restore a frozen policy for evaluation. To reconstruct the original training path including the optimizer updates, start at day zero with the recorded executable and settings. The previous 100-night study stored snapshots, outcomes and encounter samples; archived snapshots support replay within their original version. Historical decision streams generated later must be labeled as reconstructed.

## Cluster jobs

Submit with `bash slurm/queue_long.sh` from a clean checkout, with a new private STUDY_ROOT and matching LIBTORCH installation. Job 41 builds and tests the source, runs both ecologies, independently rebuilds their complete trajectories from day zero, checks stock parity and estimates storage. Job 42 runs four concurrent array tasks, each processing seven or eight independent map pairs. Job 43 validates all map pairs and writes the final report. Jobs run only after successful prerequisites. Interrupted attempts stay private until the complete pair passes validation.
