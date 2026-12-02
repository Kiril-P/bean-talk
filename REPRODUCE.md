# Reproduce the Bean Talk experiments

Start with the [findings](docs/EXPERIMENT_FINDINGS.md) and [per-map tables](results/communication-studies/). The commands here run from the repository root on the `matteo` branch. Use the source revisions in the table for exact historical reruns. Changes in LibTorch, compiler or machine can change individual trajectories.

## Build with training enabled

Use CPU LibTorch 2.5.1 on SciTech. Install it following [the environment instructions](env/README.md), then load the cluster modules with `source env/modules.sh`. On a local machine, set `Torch_DIR` to the directory containing `TorchConfig.cmake`. For a compatible Python PyTorch install, that directory is inside the package at `share/cmake/Torch`.

```sh
export Torch_DIR="${Torch_DIR:-${LIBTORCH:-$HOME/libtorch}/share/cmake/Torch}"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DBT_TORCH=ON -DBT_OPENMP=OFF -DTorch_DIR="$Torch_DIR"
cmake --build build -j 4
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ctest --test-dir build --output-on-failure
python3 tests/test_natural_validation.py
```

Add `-DBT_OPENMP=ON` where the compiler supports it. The studies here use CPU training, with independent maps run in parallel on SciTech. On the local Apple build with LibTorch 2.12.1, the imitation test `T8_instinct` has an existing batch-size reproducibility failure. It passed on SciTech in job 41328. Use the pinned SciTech environment for comparisons with the historical results. Submit simulation runs through Slurm on the cluster.

## Start with a matched one-map experiment

First run the three-night smoke. It checks matching starts, real and muted traffic, homeward movement, archive integrity and evaluation coverage.

```sh
mkdir -p results/runs
out=$(mktemp -d "$PWD/results/runs/return-smoke.XXXXXX")
python3 analysis/food_study.py return-smoke build/natural_study "$out" "$(git rev-parse HEAD)"
```

Then try changing one variable. This example uses six message bits in both cohorts. `nights=3` is a quick check, and `nights=100` gives a pilot-length run. Each pair starts from the same imitation checkpoint. Use new output directories when changing a setting.

```sh
out=$(mktemp -d "$PWD/results/runs/custom-food.XXXXXX")
map=797 nights=3 workers=1 trials=2
build/natural_study food-init "$out/sunrise.bin" unused "$map" "$nights" "$workers" "$trials" comm.message_bits=6
build/natural_study food-train-home "$out/sunrise.bin" "$out/intact" "$map" "$nights" "$workers" "$trials" comm.message_bits=6
build/natural_study food-muted-home "$out/sunrise.bin" "$out/muted" "$map" "$nights" "$workers" "$trials" comm.message_bits=6

# Checkpoint replay with the exact original horizon and config.
build/natural_study food-replay-home "$out/intact/checkpoints/day-${nights}-copies-1.bin" \
  "$out/replay" "$map" "$nights" "$workers" "$trials" comm.message_bits=6
```

A colony extinct before the final checkpoint can replay an earlier live checkpoint listed in `checkpoints.csv`. Keep the initial checkpoint and arm directories on the same filesystem so the runner can hard-link the shared start. Repeat with the eight-bit setting on the same map IDs to compare message sizes. For a uniform-food comparison, use `world.fruit_distribution=uniform` in every command. See [the configuration](data/default.ini) for keys and [the balance rules](docs/BALANCING.md) for valid worlds. To let the policy choose how to return, use `food-train`, `food-muted` and `food-replay`.

Inspect `resolved.txt` for the effective config, `days.csv` for growth, deliveries and causes of death, and `evaluations.csv` for frozen home and held-out comparisons. `food-opportunities.csv` records opportunities and, with automatic return, pickups from previously unseen trees for each replay channel. A separately trained muted cohort evaluates only silence. The intact cohort's checkpoint evaluates all three channels.

To inspect the decisions and world state of a real training day:

```sh
python3 analysis/read_trajectory.py "$out/intact/trajectory.bin.gz" --summary
python3 analysis/read_trajectory.py "$out/intact/trajectory.bin.gz" --compact > "$out/intact/trace.jsonl"
```

The [trajectory format](docs/TRAINING_TRAJECTORY.md) explains how to reconstruct episodes and use the exact observations, decisions, behavior-policy probabilities, rewards and lineage for future offline analysis. Omit `--compact` for the full arrays. The predator studies also support full tick-level frozen replay through `replay-trace`. Food checkpoints support the paired CSV replay above.

## Run the standard food study on SciTech

From a dedicated clean checkout, choose a new output directory on a shared filesystem with enough quota. The script builds into that directory, checks the pilot and records the exact revision and binary hash for the full stage. `LIBTORCH` may point to a different absolute install directory.

```sh
export LIBTORCH="$HOME/libtorch"
mkdir -p "$HOME/bean-talk-studies"
out=$(mktemp -d "$HOME/bean-talk-studies/return.XXXXXX")
pilot=$(sbatch --parsable --output="$out/pilot-%j.log" \
  slurm/45_food_communication.sbatch "$out" return-pilot)
sbatch --dependency="afterok:${pilot%%;*}" --time=06:00:00 --output="$out/full-%j.log" \
  slurm/45_food_communication.sbatch "$out" return-full
```

Adjust the full job's time limit to your allocation. The historical full job stopped after one hour. If interrupted, submit the same full command with the same output directory, source and binary, adding `--recover` after the stage. Recovery reuses validated complete arms and starts incomplete arms from sunrise zero. The full job checks the gate and available space before running. The historic pilot forecast roughly 57 GB including its storage margin. Use `pilot` and `full` for the study where beans choose their return movement. Choose a separate output directory for that pair of stages.

The automatic-return pilot has eight maps and four arms per map. The full stage has 30 fresh pairs with automatic return in both arms. Both use a fixed preset and fail validation if it changes. Use the one-map commands above for custom settings. See [the full protocol](docs/FOOD_COMMUNICATION.md) for the pilot criteria, map eligibility and planned tests.

## Match a historical result to its inputs

| Study | Source revision | Job and entry point |
| --- | --- | --- |
| Cluster environment | See the probe reports | [Environment probes](env/cluster-specs/) from `slurm/00_env_probe.sbatch` |
| Old toy-model presentation runs | `fa9a072` | Job 36634, `data/toy_runs.ini` and `slurm/01_toy_language.sbatch` at that revision |
| Early foraging sweeps | See the per-run `run.json` | [Original sweep report](results/learning-29nov/README.md) |
| First night and fixed-cohort rollout batches | `68505d5`, `45bbc2c` | `slurm/34_first_night.sbatch` and `slurm/35_rollout_batches.sbatch` |
| Two-choice training | `8df868a` | 40873, `slurm/36_two_choice.sbatch`. Locally run `python3 analysis/communication_control.py OUTPUT --learning-rate 0.003 --discount 0` with NumPy and PyTorch. Omit the options for the original settings. The delayed control's config and scores are archived separately. |
| Frozen colony channels and lifetime survival | `d9e553c`, `fbff6d7` | 40869–40872 and 40882/40894. Scripts `slurm/46_communication_trial.sbatch` (historically 35) and `slurm/37_communication_survival.sbatch`. |
| Natural 1/4/16-rollout scaling | `f72fb77` | 40926–40929, [`slurm/queue_natural.sh` protocol](docs/NATURAL_COMMUNICATION.md) |
| Uniform vs uneven fruit | `781c54b` | 41040–41042, [`slurm/queue_long.sh` protocol](docs/LONG_COLONIES.md) |
| Midday plus nightly vs nightly | `9218e4a` | 41043–41044, [`slurm/queue_long.sh midday` protocol](docs/MIDDAY_STUDY.md) |
| Predator-free food | `0db1d44` | 41156 and 41159, `slurm/45_food_communication.sbatch` stages `pilot` and `full` |
| Automatic return | `4da7b5b` for simulation, `8a1ad13` for the corrected pilot gate, `68963cb` for recovery | 41326, 41352 and 41505, `slurm/45_food_communication.sbatch` stages `return-pilot` and `return-full` |

For the experimental preset use the corresponding script or design doc above. The standard simulator writes a full configuration to `run.json` in its output directory. Long studies use a manifest, resolved configuration and SHA-256 index per completed arm or map. The branch includes the small tables for analysis. Large checkpoints and trajectories can be regenerated with the corresponding runner.
