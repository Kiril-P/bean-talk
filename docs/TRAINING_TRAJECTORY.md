# Reusing the colony trajectories

Each long-study map and ecology directory contains `trajectory.bin.gz`. It records every decision in the one-copy training colony, starting on its first morning after foraging practice. The first, last and intervening ticks use the same simulator step as normal training, including decisions made on the tick a predator catches a bean. The ordinary executable and the short multi-copy study keep this recorder off.

Read all decisions with Python's standard library. The summary option checks the complete archive and prints one set of totals per day.

```sh
python3 analysis/read_trajectory.py /path/to/trajectory.bin.gz --summary
python3 analysis/read_trajectory.py /path/to/trajectory.bin.gz > decisions-and-worlds.jsonl
```

```python
from analysis.read_trajectory import records

for item in records("trajectory.bin.gz"):
    if item["kind"] == "decision":
        observation = item["observation"]
        action = item["action"]
        sample = item["signal"]
        reward = item["reward"]
```

`records` holds one tick at a time. Exhaust it to verify the completion counts and gzip checksum. `compact=True` discards neural arrays and detailed geometry after checking numeric finiteness. It retains trees on each morning's tick zero. Full mode preserves binary32 observations and policy outputs exactly when converting them to Python floats. Rewards use binary64. The archive is little-endian v1 with the uncompressed signature `BTTRACE1`. Every frame has a one-byte tag, a little-endian uint32 payload length and that many bytes. The paired writer and reader specify the field order in `src/io/training_trace.hpp` and `analysis/read_trajectory.py`.

| Record | What it contains |
| --- | --- |
| `header` | Format version, training map seed, shape, observation layout, world width and source/config provenance. Match it to the directory's manifest, resolved configuration and checkpoint index. |
| `tick` | Zero-based day and tick, RNG seed used by this rollout, number alive before movement. Tree coordinates, stocks before/after harvest. Predator coordinates/eating timers before/after movement and chased bean slot (−1 for none). Tree and predator list positions are their world indices. The city is at `(width//2, width//2)`. |
| `decision` | One row for each bean alive at tick start, sorted by slot. Exact observation, sampled categorical action and target bits, sampled signal, actual channel messages, behavior-policy probabilities, value, recurrent state after this observation, positions/carrying before and after the step, individual pickups, city deliveries, catch, final training reward and episode boundary. |
| `dusk` | Starting population, catches, total pickups, deliveries, fruit lost at day end and daylight survivors. All final rewards include the simulator's end-of-day adjustment. |
| `night` | Ranked lists of fed and starved beans and every newborn's parent. Each identity contains the reusable slot `bean` plus the unique `life` birth number. Birth entries contain `parent` and `parent_life` as well. A frozen evaluation ends at dusk. |
| `end` | Certified totals for days, ticks and individual decisions. A partial write or invalid checksum raises an error during decoding. |

## Building episodes and reading a message

Use `(map, ecology, day, life)` for a learning episode. Bean slots can be reassigned to newborns at night. A surviving bean retains its birth number and may start another episode the next day. Within each episode order transitions by tick, starting with zero recurrent memory. At step t+1 the input memory is t's `memory_after`. `terminal` is true on a catch or the last tick of a day. There is no next decision for that episode. At dusk outside survivors return to the city and drop any fruit they still carry. At sunrise every message and recurrent state is reset.

The observation contains three blocks of slots followed by three values for the bean's own state. The header gives the actual slot counts and bit widths. Slots are ordered exactly as consumed by the network. Missing slots are all zero.

| Slot | Values in order |
| --- | --- |
| Tree | Present, encoded tree ID (MSB first), x displacement/sight, y displacement/sight, Chebyshev distance/sight, fruit divided by the configured mean fruit per tree. Rich trees can exceed 1. |
| Predator | Present, x displacement/sight, y displacement/sight, distance/sight, currently eating. |
| Heard bean | Present, encoded bean ID, x displacement/talk range, y displacement/talk range, distance/talk range, actual message bits. |
| Own state | Carrying, in city, distance to city divided by half the map width. |

`heard` decodes the messages directly from the exact observation and identifies the sending bean by slot and life. A bean's `signal` is its sampled output this tick. `broadcast` gives its effective outgoing message after channel rules and interventions. Another bean may hear it on the **next** tick, if the sender survives and is selected as a neighbor. `wire_before` is the acting bean's own current message in the world snapshot as this tick begins. On the final tick of a frozen day the simulator skips the intervention because no later decision receives that broadcast.

Action codes are 0 for go home, 1 for stay, and 2 for go to. The target bits are sampled on every decision. They decode into `target_id`, a tree (`target_kind=0`) or bean (`target_kind=1`) and `target_index` when valid. `target_kind=-1` means the target was unused or invalid. `action_prob` gives the three categorical probabilities. `target_prob` and `signal_prob` give the probability of one for each corresponding Bernoulli bit. `value` is the unmodified behavior-policy value estimate.

For offline learning, select the intended population explicitly. The simulator's ordinary night update trains only on the day's **fed** lives. Join a day's decision rows to its night by `(day, life)` to reproduce that selection. Starved and caught beans remain in the archive for other research. A catch tick has a recorded action, zero interaction reward and `caught=true`, even when the bean picked a fruit on the same tick. The last tick of a surviving bean already includes any penalty for carrying fruit outside at dusk. For unchanged PPO, use the matching code and resolved parameters for head masking, clipping, advantage computation and optimizer order.

## Replaying a frozen counterfactual day

The archived checkpoint and resolved configuration can reproduce every evaluated frozen day with full decision data. From the same source/build environment, supply the map's original run horizon and configuration overrides from its manifest. `TRIALS` must include the requested 1-based trial. The checkpoint name carries its training night and copy count. Choose `home` or `heldout` and `intact`, `mute` or `shuffle`.

```sh
build/natural_study replay-trace CHECKPOINT OUTPUT.bin.gz MAP NIGHTS WORKERS TRIALS heldout 1 mute [key=value ...]
```

Outputs use a fresh filename. The frozen trace carries its checkpoint, layout, trial and channel in provenance. Its header seed identifies the training map and each tick's `roll_seed` identifies the replay stream. Use `evaluations.csv` (or its gzip equivalent) for the corresponding geometry seed and stored comparison. Run `python3 tests/trace_replay.py ECOLOGY_DIRECTORY` to reproduce the latest surviving held-out checkpoint's first trial across the three channels and check the traces against the archived food, catch and listening totals. Intermediate training mornings can be reconstructed by replaying the original training run from its starting weights with the recorded binary and configuration. Frozen checkpoints alone do not contain the optimizer state needed to resume training mid-run.
