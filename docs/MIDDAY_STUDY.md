# Does learning during the day help beans discover useful messages?

Thirty fresh maps (seeds 501–530) each start two colonies from the same saved morning. Both have 50 starting beans, three predators, ordinary rewards and uneven fruit that redistributes at sunrise. Using this one environment isolates the training schedule. The ordinary simulator and the earlier uniform-versus-uneven study have their own entry points.

## Two schedules and what they measure

- **Nightly.** A bean that eats at dusk makes four passes through its own complete 26-tick day.
- **Midday plus night.** After tick 13 (13 completed decisions), every living bean makes two passes over its own first 13 decisions. It can act with the updated weights from decision 14. The midpoint estimates the remaining value from the actual next observation; it cannot use subsequent rewards. At dusk, each fed bean makes three passes through the entire 26-tick day. Its reward history spans the midpoint, so later food can still affect an earlier message. The dusk update uses the probability of the sampled decision and the value prediction recorded when the bean actually acted. During ordinary play the recurrent memory continues across the midpoint.

For a fed bean these schedules each present 104 tick samples to the optimizer. The midpoint group makes five optimizer steps rather than four, gives earlier decisions more passes, and includes beans alive at midday that later die or starve. These properties belong to this particular comparison. The per-day update ledger and survival counts report the actual exposure. No cross-bean policy, direct reward for signaling, or forced roles are introduced.

## Outcomes fixed before the run

Follow each colony for up to 300 nights or extinction. At nights 0, 10, 30, 100, 200 and 300, evaluate each living colony with fixed weights. Pair ten trials per layout (training and unfamiliar) across intact, muted and shuffled messages. The primary comparison at night 100 asks whether midday training increased the benefit of intact messages over shuffled messages on unfamiliar maps, measured in fruit per starting bean. Subtract the initial gap for each colony before comparing the two schedules on shared surviving maps. Also report uncertainty across maps, eligible map counts, later checkpoints, predator catches and whole-colony outcomes including extinction. Improved food totals by themselves cannot identify communication.

## Cluster and archive

Run `bash slurm/queue_long.sh midday` from the exact clean study checkout with a new private STUDY_ROOT and matching LIBTORCH. The first job builds and tests the source, runs a short paired rehearsal, replays its saved observations and decisions, checks the study report and estimates disk use. The second runs four map workers inside one Slurm allocation, then produces the report only if all workers succeed. Each worker writes isolated map attempts, manifests, checkpoint and trajectory checksums. The full training and frozen replay formats are described in [TRAINING_TRAJECTORY.md](TRAINING_TRAJECTORY.md).
