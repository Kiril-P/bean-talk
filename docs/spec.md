# Bean Talk: project spec

Source: "Bean Talk: HPC Project Spec & Plan", Nov 22, 2026. Open points are listed in [decisions.md](decisions.md).

## Summary

We simulate a grid world where beans gather fruit and bring it to a shared City while predators hunt them, and we test whether the beans develop a shared signalling language.

Bean and predator behaviour is hand-coded. Each agent also carries an inherited genome that decides which bit-message it sends in each situation. A kid is a clone of its parent with small mutations, so over many days a shared code can emerge with no one designing it.

- **Primary question:** does a consistent, useful language emerge (for example, one bit pattern that reliably means "predator" or "food")?
- **Secondary question:** does communication change survival compared with a no-communication control?

## World and time

A W × H grid holding three kinds of location. Every number is a config parameter.

| Location | Rule | Open |
|---|---|---|
| City (safe house) | Walled block (e.g. 5 × 5). Beans spawn here and can't be eaten inside. Fruit is dropped into the shared store automatically when a carrying bean enters. | Position (G7); talking inside (G3) |
| Trees | Placed by a tree-density parameter. Each holds up to F fruit, starts full, refills to F at the end of every day. | F and density (G6) |
| Evil Lair | Predators' City: they spawn here, deliver kills here and are fed here at day end. | Position (G7) |

Each tick an agent moves up to 5 cells; a day is 30 ticks. Feeding, death and reproduction happen only at day end.

**One tick, in order:**

1. Every agent reads the frozen snapshot from the previous tick, never the current one.
2. Every bean and predator picks exactly one move action and writes one message to the communication array. All at once: no agent priority, no seeing into the future.
3. Moves are applied together. Conflicts (two beans wanting the last fruit, a predator and a bean on the same cell) are resolved by a seeded lottery, never by agent ID order.
4. Fruit pickups, City/Lair deliveries and predator catches are applied; the new state becomes the next snapshot.

The double-buffered snapshot makes the model parallel-friendly. All randomness comes from a counter-based RNG keyed on `(seed, agent ID, tick)`, so a run gives identical results on 1 core or 64. That is the correctness test for the parallel versions.

## Beans

Movement rules are fixed; only the genome (what a bean says, and so how it reads others) is inherited and mutates.

**Vision:** sees trees, fruit and predators within sight radius V, with no memory. The only way to learn about distant food or danger is to hear about it.

**Move actions (one per tick):** go to visible tree · go home · flee from a point · move toward a speaker · wander · do nothing.

**Rule order (first that applies wins):**

1. Predator in sight → flee (or go home if the City is closer).
2. Carrying fruit → go home.
3. Fruit tree in sight → go to it.
4. Heard a message → react as the genome says (approach the speaker, flee from the speaker, or ignore).
5. Otherwise → wander.

**Genome:** one B-bit code per situation: sees food, sees predator, carrying, nothing to report. Each tick the bean broadcasts the code for its current situation. To read a heard message it finds its own code closest in Hamming distance and assumes the speaker means that situation: "food" → approach, "predator" → flee, anything else → ignore. Two beans only understand each other if their codes have converged, which is the emergence we measure. A kid copies its parent's codes and flips each bit with probability μ.

**Carry capacity:** default 1 fruit (G4). A bean leaves the City by choosing any outward move.

## Predators

Patrol trees and live by the same eat-or-starve rules as beans, giving predator–prey cycles.

**Rule order:**

1. Bean in sight (radius Vp) → chase it.
2. Carrying a kill → return to the Lair.
3. Otherwise → patrol: pick a tree (nearest, or seeded random) and circle within a few cells of it.

**Catch:** a predator ending its move on a bean's cell eats it (adjacent is the alternative, G8). The kill is one food for the Lair; any fruit the bean carried is lost. Beans inside the City are never caught.

**Life cycle:** fed at day end from kills delivered to the Lair, same rules as the City. Starve if not enough, at most one kid per day with surplus, kids clone the genome with mutation.

**Predator language:** in phases where predators talk, they carry the same kind of genome with situations such as "sees bean" and "nothing". Eavesdropping on beans is open (G2).

**Starting numbers:** open (G5, placeholder 50 beans / 5 predators).

## Communication

Every agent owns one fixed-length B-bit message slot in a shared communication array, rewritten once per tick and read from the previous tick's snapshot.

- **Message size B:** default 8, sweep 2 / 4 / 8 / 16 (G1).
- **Who hears whom:** each agent hears the closest N speakers (N = 2) within max range R. Equal distances are broken by a per-tick seeded hash, not by ID.
- **Shouting is costly:** sending any non-zero message makes a bean easier for predators to find (eavesdropping vs larger detection radius is G2).
- **Warnings save others:** if a bean flees because of a heard "predator" message and survives the next few ticks, the speaker gets warning credit, which can feed into the ranking.
- **Logging:** sampled per tick: (situation, message sent) per speaker and (message heard, reaction) per listener. Raw data for the language metrics.

## Day end: feeding, death, reproduction

All food is shared. The City spends its store bean by bean down a ranking: hunger kills from the bottom, births come from the top.

1. Beans still outside the City get no food tonight and start tomorrow outside.
2. Rank the beans inside the City.
3. Feed one food per bean, top-down. When the store runs out, every unfed bean dies.
4. Reproduce with surplus: top-down, each fed bean may have at most one kid per day. The kid spawns in the City as a mutated clone. Kid cost: 1 extra food (G9).
5. Leftover food kept or spoils (G9). Trees refill to F.
6. The Lair runs the same steps for predators.

**Ranking (plug-in, T1):**

- Random (control)
- Food brought that day
- Communication-chain score:

  score(x) = Σ_{d=0..D} γ^d · Σ_{y ∈ contacts_d(x)} food(y), γ = 0.9

  contacts_d(x) are the unique beans d hops away in that day's talk graph. Counting each bean once and capping D (e.g. 3) stops beans gaming the score. Example: X → Y → Z bringing 0, 1, 4 gives 0 + 0.9 × 1 + 0.81 × 4 = 4.14.

## Science experiments

Four phases, each over many seeds, judged mainly on language metrics, survival second.

| Phase | Beans talk | Predators talk | What it tells us |
|---|---|---|---|
| A. No communication | No | No | Control: survival with vision alone |
| B. Beans only | Yes | No | Does a prey language emerge and help? |
| C. Predators only | No | Yes | Do hunters coordinate? |
| D. Both | Yes | Yes | Arms race; eavesdropping variant if kept |

**Language metrics (Python, from logs):**

- **Consistency:** share of beans whose "predator" (or "food") code is within Hamming distance 1 of the population's most common code. Should rise over days.
- **Informativeness:** mutual information between a speaker's situation and its message.
- **Usefulness:** how often a listener reacts correctly.
- **Ablation:** replay a late-generation population with scrambled messages; if survival drops, the language was doing real work.

**Survival metrics:** bean and predator population per day, food delivered per day, time to extinction.

**Sensitivity sweeps:** B, N, R, μ.

## HPC design

C++ agent model split across MPI ranks by map region, OpenMP threads over agents in each region, CUDA port of the per-tick kernel as a side experiment.

- **Why it parallelises:** every agent decides from the frozen snapshot, so the decide step has no data races. Each agent only needs the world within max(sight, talk range, 5 moves).
- **MPI (map split):** strips, one per rank (blocks as a variant). Halo exchange of border cells and agents each tick; beans crossing a border migrate; day-end feeding gathers to the rank owning the City. E.g. 2 nodes × 4 ranks × 8 threads, to measure intra- and inter-node communication separately.
- **MPI (sweeps):** independent seeds packed into Slurm job arrays.
- **OpenMP:** parallel for over agents in the decide step, plus tree refill and statistics reductions.
- **CUDA:** port the decide kernel (vision + neighbour search + rules) to one GPU, compare with OpenMP on a full node. A negative result is fine.

| Requirement | Plan |
|---|---|
| Baseline | Serial build: 1 rank, 1 thread, fixed map and agent count |
| Two HPC approaches | MPI + OpenMP |
| Additional technology | CUDA tick kernel |
| Multi-node | 2 nodes via `srun` |
| Scaling | Strong scaling 1 → 2 → 4 … → all cores on 1 then 2 nodes; weak scaling (map grows with ranks); ranks × threads mixes |
| Sensitivity | Problem size, decomposition (strips vs blocks), B, N, R |
| Profiling | Per-phase timers (decide, resolve, halo, migration, day end), MPI time, `perf`, Nsight Systems, `sacct` |
| Optimization | Replace O(n²) neighbour search with a uniform cell grid; weighted strips for load imbalance around the City if time allows |
| Reproducibility | Counter-based RNG, `REPRODUCE.md`, pinned modules, git tags |

**Expected bottlenecks:** neighbour search, and load imbalance (beans cluster around the City, so its rank does more work). Profiling confirms or rejects; both go in the report.

**Technology matrix (fill with real observations):**

| Technology | Tested | In final app | Role |
|---|---|---|---|
| Slurm | | | All compute jobs, job arrays for sweeps |
| OpenMP | | | Threads over agents |
| MPI | | | Map split across ranks/nodes |
| CUDA | | TBD | Decide-kernel port vs OpenMP |
| Profilers | | n/a | perf, timers, Nsight Systems |

**Output:** per-day CSV statistics plus sampled snapshots and logs. Python makes plots now and animated replays later; nothing interactive runs on the cluster. The "visual game" version comes after the course and reuses the same snapshots.
