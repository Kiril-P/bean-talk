# Bean Talk: implementation spec

**This is the build contract.** It states exactly how the simulation works, so that five people (and their agents) build the same thing. If you are writing code, this file wins over your own judgement: do not "improve" a rule while implementing it. If a rule seems wrong or is missing, stop and raise it with the team; the change process is in [WHAT_CAN_CHANGE.md](WHAT_CAN_CHANGE.md).

- *Why* the model is like this: [PROJECT.md](PROJECT.md).
- How sizes are derived: [BALANCING.md](BALANCING.md).
- Which rules are locked, pinned, tunable or open: [WHAT_CAN_CHANGE.md](WHAT_CAN_CHANGE.md).

Words used precisely: **must** = required; **must not** = forbidden; **may** = allowed but optional. Numbers in `code` are config keys (`section.key`).

Start-world numbers used as examples throughout: map 64 × 64, 33 trees, 5 fruit each, ceiling 165 beans, 50 starting beans, 6 predators, 26 ticks per day, id_bits 9, message bits 13, 138 network inputs.

---

## 1. Toolchain and build

| Item | Rule |
|---|---|
| Language | C++17 for the simulation. Python 3 for analysis, the balance calculator and the PyTorch prototype. |
| Build | CMake ≥ 3.18. Options: `BT_OPENMP` (default ON), `BT_MPI`, `BT_TORCH`, `BT_CUDA`, `BT_NATIVE` (default OFF). |
| Compiler flags | Release: `-O3 -ffp-contract=off`. **Never** `-ffast-math` or any flag that reorders floating-point maths. `-march=native` only with `BT_NATIVE=ON`, and then only when compiling on a compute node inside a Slurm job (the login node CPU may differ). |
| One binary | The serial, OpenMP and MPI runs that are compared for determinism must use **the same binary**: serial = 1 rank with `OMP_NUM_THREADS=1`. |
| Cluster modules | Known good from our Practice 2: EESSI 2023.06, `OpenMPI/4.1.6-GCC-13.2.0`. Pin the exact modules in `env/modules.sh` after the env probe. |
| LibTorch | Prebuilt C++ LibTorch, CPU build, cxx11 ABI, unpacked in a home directory. The exact version is whichever passes the SciTech test job; record it in `env/README.md`. |
| RNG library | Random123 (header-only, `philox4x32_10`), vendored in `third_party/random123/`. |
| Command line | `bean_talk --config <file> [--config <file> ...] [--set section.key=value ...] [--out <dir>] [--print-config]` |

## 2. Geometry

- The map is a square grid of `world.width` × `world.width` cells. Cell coordinates are integers (x, y) with 0 ≤ x, y < W. **There is no wrap-around**: moves are clamped to the map.
- **The City** is the single cell (⌊W/2⌋, ⌊W/2⌋).
- **All distances are Chebyshev distances:** dist(a, b) = max(|ax − bx|, |ay − by|). This one metric is used for sensing, talk range, pick and catch reach, loneliness, patrol rings and balancing. Do not use Euclidean distance anywhere in the simulation.
- **Movement is king steps:** one step changes x and y by at most 1 each (8 directions). A step toward a target cell (tx, ty) is (x + sign(tx − x), y + sign(ty − y)). This is deterministic, so no tie rule is needed. A move of `max_move` is up to that many steps.
- Any number of beans may share a cell. Trees and beans never block movement.

## 3. Config

- Files are INI. They are loaded in order: `data/default.ini`, then each `--config` overlay, then each `--set`. A later value replaces an earlier one.
- A value `auto` is derived at start-up with exactly the formulas in [BALANCING.md](BALANCING.md), which `analysis/balance.py` also implements. The C++ and the Python must give the same numbers; test T1 checks this.
- `--print-config` prints every key with every `auto` resolved, and exits.
- A run must refuse to start if the resolved config breaks a balance check, unless `--set run.allow_unbalanced=true` is given. That flag is recorded in `run.json`.
- No simulation number may be hard-coded in C++. Locked behaviour (for example "one catch per attack") is code, not config; only the numbers are config.

## 4. IDs

- **Trees:** index 0 … T − 1, assigned after placement in row-major order (by y, then x).
- **Beans:** index 0 … max_beans − 1, where max_beans = T × F. A bean's index is its slot in every per-bean array.
- **Predators:** index 0 … predator count − 1. Predator IDs are internal only; beans never see them.
- **Free IDs:** a dead bean's index becomes free **at night** (section 17), never during the day. A newborn takes the **lowest free index**. Kids are created in birth order (section 17), so ID assignment is deterministic.
- **Birth number:** every bean also gets a never-reused 64-bit counter at birth. It is used for logs and lineage only, never by beans and never by the RNG.
- **ID bits** (what beans see and say): with `ids.type_bit = true`, id_bits = 1 + ⌈log₂(max(T, max_beans))⌉. Value = (type << index_bits) | index, with type 0 = tree and 1 = bean. With `type_bit = false`, id_bits = ⌈log₂(T + max_beans)⌉; value = tree index for trees, T + bean index for beans.
- Bits are always written **most significant bit first**, in inputs, actions and messages.
- **Message bits** B = `comm.message_bits` if set to a number, otherwise id_bits + `ids.extra_bits`.

## 5. Random numbers

All randomness comes from **Philox4x32-10**, used as a counter-based generator.

- **Key:** the 64-bit `run.seed`, split into two 32-bit words (low, high).
- **Counter:** four 32-bit words (entity, global_tick, purpose, draw_index). global_tick = day × D + tick, with ticks 0 … D − 1. At night, use global_tick = (day + 1) × D − 1 ("the last tick of the day").
- One Philox call returns four 32-bit words. **Uniform double in [0, 1):** u = (((uint64)w0 << 32 | w1) >> 11) × 2⁻⁵³. One call gives one uniform; words w2 and w3 are unused. For the next uniform, increase `draw_index`.
- **Entity** is the bean, tree or predator index the draw belongs to, or `WORLD = 0xFFFFFFFF` for world-level draws.
- **Never** use `rand()`, `std::random_device`, `<random>` engines, LibTorch's RNG or anything else, and never let a draw depend on thread, rank or loop order.

**Purpose codes** (a fixed enum; add new ones only at the end):

| Code | Purpose | Entity | draw_index |
|---|---|---|---|
| 1 | INIT_WEIGHTS | bean index | flat parameter index (section 11) |
| 2 | TREE_PLACEMENT | WORLD | 2 per attempt (x, then y) |
| 3 | ACTION_TYPE | bean | 0 |
| 4 | TARGET_BITS | bean | bit position |
| 5 | SIGNAL_BITS | bean | bit position |
| 6 | LISTEN_DRAW | listening bean | pick number |
| 7 | PRED_TARGET_TIE | predator | pick number |
| 8 | PRED_PATROL | predator | patrol count k |
| 9 | PICK_LOTTERY | tree | pick number |
| 10 | CATCH_PICK | predator | 0 |
| 11 | CATCH_CONFLICT | bean | 0 |
| 12 | RANKING | WORLD | shuffle position |
| 13 | SCRAMBLE | bean | bit position |
| 14 | INSTINCT_TREE | WORLD | shuffle position (section 11.1) |
| 15 | TREE_FRUIT_REFILL | WORLD | shuffle position, keyed by layout seed and morning day index (section 14) |

**Standard procedures:**
- **Pick m from a list** (lotteries and draws): sort the candidates by index, then run a partial Fisher–Yates: for i = 0 … m − 1, j = i + ⌊u_i × (n − i)⌋, swap(i, j); the picks are positions 0 … m − 1 in that order.
- **Shuffle** (ranking): a full Fisher–Yates over the list sorted by index, for i = n − 1 down to 1: j = ⌊u × (i + 1)⌋, swap(i, j), with draw_index = i.
- **Bernoulli(p):** bit = 1 if u < p.
- **Categorical(p₀ … p_k):** walk the cumulative sum in index order (double precision); the result is the first index where u < cumulative sum (the last index if rounding leaves u above the total).

## 6. World set-up

1. Resolve the config (section 3).
2. **Trees:** place T trees on distinct cells, each at Chebyshev distance ≥ `world.tree_min_city_distance` from the City and not on the outer edge (1 ≤ x, y ≤ W − 2). Draw x = ⌊u × W⌋ and y = ⌊u × W⌋ with TREE_PLACEMENT draws; reject cells that break a rule or are taken, and keep drawing. Then sort the trees row-major and assign indices. Allocate the first morning’s fruit according to section 14.
3. **Lairs:** walk the outer edge clockwise from (0, 0): along the top (x = 0 … W − 1, y = 0), down the right side, back along the bottom, up the left side. That is 4(W − 1) cells. Lair i sits at edge position ⌊(i + 0.5) × 4(W − 1) ÷ L⌋, where L = `world.lair_count`.
4. **Predators:** predator j starts at lair j mod L, not eating, with no patrol tree.
5. **Beans:** `beans.start_count` beans with indices 0 … P₀ − 1, all in the City, not carrying, each with its **own** randomly initialised network (section 11), zero Adam state and zero memory. Then, if `instinct.days` > 0, each starting bean learns the instinct (section 11.1); the world itself is unchanged by it.
6. Messages all zero. Day 0, tick 0.

## 7. State

Per bean (struct-of-arrays, indexed by bean index): alive, x, y, in_city (= position is the City cell), carrying (0/1), message (B bits), memory h (M floats), network weights, Adam m and v, Adam step count, birth number, the day log (section 16), and today's delivery and message counts (for logs and rankings).

Per tree: x, y, fruit, emptied (fruit reached 0 today).

Per predator: x, y, eating (ticks left), patrol tree (or none), patrol ticks left, ring index, patrol count k.

**Double buffer:** the snapshot S_t is read-only during tick t. Every decision in tick t reads S_t. All writes go to S_{t+1}. No agent ever sees a value written in the same tick.

## 8. One tick, step by step

For tick t of day d, in this exact order:

1. **Sense** (beans): build each alive bean's input vector from S_t (sections 9 and 10).
2. **Decide** (beans): run each bean's network forward one step (section 11), updating its memory h, and sample the action type, target bits and signal bits (section 12).
3. **Decide** (predators): run each predator's behaviour tree on S_t (section 15).
4. **Move:** apply every bean's and predator's move from its S_t position (section 13). A bean following a bean walks toward that bean's **S_t** position.
5. **City deliveries:** every bean whose new position is the City cell and is carrying delivers: carrying = 0, colony store += 1, own reward += `reward.delivery`, deliveries today += 1.
6. **Pickups:** every bean whose action was "go to tree X", whose new position is within `beans.pick_radius` of tree X, which is not carrying, and where tree X is not emptied, is a claimant on X. If claimants ≤ fruit, all pick. Otherwise pick `fruit` winners with a PICK_LOTTERY draw (entity = tree X) over the claimants sorted by index. Winners: carrying = 1, own reward += `reward.pickup`; tree fruit decreases by the number of winners.
7. **Catches** (section 15.3): resolved on the new positions after steps 5 and 6. A bean caught here dies at once; any fruit it holds is lost.
8. **Trees:** every tree whose fruit is 0 is marked emptied. An emptied tree is invisible and can't be picked until night.
9. **Messages:** each surviving bean's sampled signal bits become its message in S_{t+1}. If `comm.beans_talk = false`, all messages are zero. Ablation (section 19) is applied here.
10. **Rewards:** for every bean alive at the end of the tick, r_t = (1 − w) × own_t + w × (deliveries by all beans this tick ÷ beans alive at the start of the tick), with w = `reward.teamwork_weight`.
11. **Log:** append to each surviving bean's day log (section 16) and to the sampled communication log (section 21).
12. S_{t+1} becomes the snapshot.

**After the last tick (t = D − 1):** every bean outside the City that is carrying gets r_{D−1} += (1 − w) × `reward.lost_at_day_end`, and its fruit is lost (counted as lost at day end). Every bean outside is moved to the City. Then the night runs (section 17).

## 9. Sensing

Everything is read from S_t. "Visible" means within the given Chebyshev radius.

- **Trees:** trees that are not emptied, within `beans.sight_radius`, sorted by (distance, tree index); take the first `beans.visible_trees` (3).
- **Predators:** predators within `beans.sight_radius`, sorted by (distance, predator index); take the first `beans.visible_predators` (3). Beans in the City still see predators.
- **Heard beans, one rule everywhere** (inside or outside the City, same cell or not): other alive beans within `comm.range` (R), sorted by distance; take the nearest `beans.heard_beans` (N = 3).
  - **Ties at the cut-off:** if the beans at the cut-off distance are more than the places left, fill the places with **Pick m** (section 5) using LISTEN_DRAW draws (entity = the listener), over those tied beans sorted by index.
  - Input slot order: by distance; tied beans in their draw order.
  - A bean in the City hears beans outside, and the other way round, whenever they are among its nearest.
- `parallel.sensing = naive` checks every pair (the baseline). `parallel.sensing = grid` must give **identical** results (test T3). How it does it (4 Dec, `src/world/cells.hpp`, `src/comm/hearing.cpp`):
  - Every map cell lists the alive beans (and predators) standing on it, sorted by index, rebuilt from S_t each tick by a counting sort; trees are indexed by cell once. Cells are single map cells, so Chebyshev distances are exact.
  - Trees and predators: read the (2V + 1)² cells around the bean, then sort by (distance, index) as above.
  - Heard beans: count beans ring by ring (distance 0, 1, … R) until N are reached; that ring's distance is the cut-off. Nearer beans are taken by (distance, index). The cut-off ring is copied and given to Pick m when it holds at most 4,096 beans; above that (thousands of beans in the City at dawn) Pick m runs on the virtual list: each drawn position is found by binary search over the ring's sorted cell lists. Same draws, same result.
  - Predators' chase (loneliest visible bean) and catches read the cells around the predator the same way (the catch grid is built from S_{t+1} after the move).
  - Measured 4 Dec: identical `comm.csv`, `days.csv` and weights hash against naive at scale 1, 16, 64 and 256; at scale 256 one day's sensing drops from 93 s to 2.7 s, predators from 47 s to 0.16 s and catches from 34 s to 1.5 s (32 threads).

## 10. Network input encoding

A float vector of length I, built in this exact order:

| Block | Per slot, in order | Floats per slot | Slots |
|---|---|---|---|
| Trees | present, ID bits (id_bits, MSB first), dx/V, dy/V, dist/V, fruit/F | 5 + id_bits | 3 |
| Predators | present, dx/V, dy/V, dist/V, eating (1 if eating > 0) | 5 | 3 |
| Heard beans | present, ID bits, dx/R, dy/R, dist/R, message bits (B, MSB first) | 4 + id_bits + B | 3 |
| Own state | carrying, in_city, dist_to_City ÷ (W/2) | 3 | 1 |

- dx = other.x − self.x and dy = other.y − self.y, as floats.
- An empty slot is all zeros, including "present".
- Bits are 0.0 or 1.0.
- **Not given:** time of day, direction to the City, own ID.
- Start world: I = 3 × 14 + 3 × 5 + 3 × 26 + 3 = **138**.

## 11. Network

Per bean, float32, PyTorch conventions (Linear weight shape [out, in]):

```
e  = tanh(W_enc x + b_enc)                       # H = brain.hidden_units
r  = σ(W_ir e + b_ir + W_hr h + b_hr)            # GRU, M = brain.memory_units
z  = σ(W_iz e + b_iz + W_hz h + b_hz)
n  = tanh(W_in e + b_in + r ⊙ (W_hn h + b_hn))
h' = (1 − z) ⊙ n + z ⊙ h
type   = softmax(W_type h' + b_type)             # 3: go home, stay, go to
target = σ(W_tgt h' + b_tgt)                     # id_bits Bernoulli probabilities
signal = σ(W_sig h' + b_sig)                     # B Bernoulli probabilities
value  = W_val h' + b_val                        # 1, the critic
```

- **Flat parameter order** (used for initialisation, checksums, MPI transfer and the LibTorch layout): W_enc, b_enc, W_ih (rows r, z, n stacked as in PyTorch `GRUCell.weight_ih`), W_hh (same stacking), b_ih, b_hh, W_type, b_type, W_tgt, b_tgt, W_sig, b_sig, W_val, b_val. Each matrix is row-major. Start world: **35,546 parameters**.
- **Initialisation** (starting beans only): every parameter p with flat index i is uniform in [−1/√fan_in, 1/√fan_in] from an INIT_WEIGHTS draw (entity = bean, draw_index = i). fan_in is the layer's input size; the GRU uses M, as PyTorch does.
- **Memory** h is zeros every morning and carried from tick to tick through the day.
- **Daytime forward pass:** our own C++ code (and CUDA when `brain.forward = cuda`), float32, every dot product summed in index order j = 0 … n − 1 by a single thread. It must not call LibTorch. It must match the LibTorch and PyTorch forward to within 1e-5 absolute (test T4).

### 11.1 The starting instinct (`instinct.*`)

**Why:** a randomly initialised bean picks a fresh random target every tick, so it never keeps walking to one tree for the ~4 ticks it takes to reach it. Day 0 delivers almost no fruit, nearly every bean starves the first night, and PPO never gets a fed bean to learn from. The instinct gives the starting beans a basic foraging habit, the way animals are born with one, and then the normal rules take over. Measured on the start world (29 Nov): day 0 delivers 47 fruit with the instinct and 0–4 without.

**What it is.** After section 6 step 5, if `instinct.days` = K > 0:

1. **Practice world:** a copy of the world with the same tree positions and starting beans, uniform tree stock for both experimental ecologies, **no predators and no messages** (every message is zero, `beans_talk` off). The real world is not touched.
2. **Favourite trees:** shuffle the tree indices 0 … T − 1 (Shuffle, section 5) with INSTINCT_TREE draws, entity WORLD, global tick `PRACTICE_TICK0`. Starting bean b's favourite is the tree at position b mod T.
3. **K practice days.** Each runs the normal tick (section 8) and day-end step, except that the decision of step 2 is made by the **scripted forager** from what the bean sensed this tick:
   - carrying → go home;
   - else, if a tree is in its first tree slot (the nearest visible tree, which has fruit) → go to that tree;
   - else → go to its favourite tree.
   It never stays and never signals (signal bits 0). Practice tick t of practice day k uses global tick `PRACTICE_TICK0` + k × D + t, with `PRACTICE_TICK0` = 2³¹, so practice draws never share a counter with the real run. Between practice days only the morning reset (section 17 step 7) runs: no ranking, feeding, training, births or deaths. Each starting bean's inputs, forager types, forager target bits and rewards r_t (section 8 step 10, with the day-end clawback) are logged per practice day.
4. **Imitation (behaviour cloning):** every starting bean, on its own logs only, takes `instinct.steps` steps. Step s uses practice day s mod K: rerun the whole day from zero memory with gradients on (as in section 18), loss = −mean over the day's ticks of [log π(type) + [type = go to] × Σ log Bernoulli(target bits)]. **The signal bits are not in the loss.** With `instinct.train_value = true`, the loss also has `ppo.value_coef` × mean over the ticks of (V_t − G_t)², where G_t = Σ_{k≥0} γ^k r_{t+k} is that practice day's discounted return (γ = `ppo.discount`, nothing after the last tick, summed in double from the last tick back): the critic starts out predicting what a forager earns, so PPO's first advantages are not noise. Then the bean's gradient clipping (`ppo.max_grad_norm`) and our Adam (section 18) with step size `instinct.learning_rate`, from a fresh, temporary Adam state. Chunks, padding and masking are exactly as in section 18, so a bean's result doesn't depend on its chunk (T5).
5. The bean keeps the imitated weights. Its PPO Adam state and step count stay **zero**. Day 0 starts as section 6 set it up.

**What it does not teach** (this is on purpose, so the research question stays open): nothing about **predators** (there are none in practice, so those input weights get no gradient and keep their random values), nothing about **messages** (all heard messages are zero, so those input weights keep their random values too, and the signal head isn't trained), and nothing about following other beans. The experiments with and without communication start from the same instinct. `instinct.days = 0` turns it off: starting beans keep their random weights, as before 29 Nov.

## 12. Action sampling and decoding

Per bean per tick, with `brain.sample_actions = true`:

1. Sample the type: Categorical(type) with an ACTION_TYPE draw.
2. Sample all id_bits target bits, always, each Bernoulli with a TARGET_BITS draw (draw_index = bit position).
3. Sample all B signal bits, always, each Bernoulli with a SIGNAL_BITS draw.

With `sample_actions = false` (evaluation only): type = arg-max (lowest index on ties), bits = 1 if p ≥ 0.5.

**Decoding the target** (used only when type = go to):
- If it decodes to a tree: valid if index < T. A tree that emptied today is still a valid target; the bean walks there and finds nothing.
- If it decodes to a bean: valid if index < max_beans, that bean is alive, and it isn't the bean itself.
- An invalid target means the bean stays.

## 13. Movement

| Who and what | Moves | Stops early when |
|---|---|---|
| Bean, go home | Up to `beans.max_move` king steps toward the City cell | It is on the City cell |
| Bean, go to tree X | Toward tree X's cell | It is within `beans.pick_radius` of X |
| Bean, go to bean Y | Toward Y's S_t cell | It is on that cell |
| Bean, stay | None | — |
| Predator | Up to `predators.max_move` king steps toward its target cell (section 15) | It reaches the target cell |

- A bean is **in the City** exactly when its position is the City cell after moving. Passing through the City cell mid-move doesn't count.
- **Predators never enter the City cell.** If a predator's step toward its target would land on it, the predator turns that step 45° clockwise (as seen on the map, with y growing downward), or, if that cell is off the map, 45° anticlockwise, and carries on with the rest of its move. With neither possible it ends its move where it is. (Skipping the step and stopping, the first version of this rule, froze any predator whose path crossed the City: PR #4.)
- Leaving the City is any move off the City cell; it is never a separate action.

## 14. Trees

- By default (`world.fruit_distribution=uniform`), every tree starts each day with F fruit. The optional `uneven` experiment keeps the same T × F total and tree positions. Shuffle the sorted tree indices with TREE_FRUIT_REFILL using the layout seed and morning day (0 on the first morning). In adjacent pairs, give the first tree 1 fruit and the second 2F − 1. An unpaired last tree receives F. With 33 trees and F = 5, that gives 16 trees with 1, 16 with 9, and one with 5.
- A visible tree reports remaining fruit divided by the common mean F in both ecologies. With F = 5, stocks of 1, 5 and 9 give inputs of 0.2, 1 and 1.8. Rich trees can exceed the range seen during uniform instinct practice. Only trees within sight contribute input. A held-out replay places trees using the layout seed and allocates stock using that seed and the checkpoint day. All replay channels and donor rolls use the same starting stock.
- Picking is step 6 of the tick.
- When fruit reaches 0 the tree is emptied: invisible to sensing, not pickable, but still a valid "go to" target.
- At night restore each tree for the following morning using the allocation above and clear its emptied flag.

## 15. Predators

### 15.1 Behaviour tree (decide step, from S_t; first match wins)

1. **Eating:** if eating > 0, then eating −= 1 and stay. No chase target this tick.
2. **Chase:** candidates are alive beans not in the City within `predators.sight_radius`. If there are any, pick the bean with:
   1. the fewest other not-in-City beans within `predators.loneliness_radius` of it (the loneliest), then
   2. the shortest distance to the predator, then
   3. a Pick 1 with a PRED_TARGET_TIE draw over the remaining tie, sorted by index.

   The chosen bean is this tick's chase target; move toward its S_t cell.
3. **Patrol:**
   1. If there is no patrol tree, or it is emptied, or patrol ticks left = 0: pick a new patrol tree uniformly from the not-emptied trees (sorted by index) with a PRED_PATROL draw (draw_index = k, then k += 1), and set patrol ticks left = `predators.patrol_ticks`. If no tree is left, stay.
   2. If the predator is further than `predators.patrol_radius` from the tree, move toward the tree.
   3. Otherwise **circle**. The ring is the cells at Chebyshev distance exactly `patrol_radius` from the tree, inside the map and not the City, listed clockwise from the top-left corner (x − r, y − r), along the top edge first. On the first circling tick, set the ring index to the nearest ring cell (first in list order on ties). The first circling tick is the first one after picking a patrol tree, after chasing a bean, or after walking toward the tree (step 2); so a predator never resumes from a ring position it left. Each circling tick: ring index += `predators.max_move` (wrapping), move to that cell, and patrol ticks left −= 1.

### 15.2 Lifetime

Predators never feed, reproduce or die. Their number is fixed for the run. At night they keep their position and patrol state; eating is reset to 0.

### 15.3 Catches (tick step 7)

1. For each predator that is not eating, its reach = alive beans not in the City within `predators.catch_radius` (1) of its new position.
2. Its choice: its chase target from this tick if that bean is in reach; otherwise, if the reach isn't empty, Pick 1 with a CATCH_PICK draw over the reach sorted by index.
3. **Conflicts:** if several predators chose the same bean, the winner is Pick 1 with a CATCH_CONFLICT draw (entity = that bean) over those predators sorted by index. Losers catch nothing this tick.
4. Each winner catches its bean, which dies at once (no further reward, removed from its rank's training). Then eating = `predators.eat_ticks`. With 2, a predator that catches at tick t stays at ticks t + 1 and t + 2 and acts again at t + 3.

**Each predator catches at most one bean per tick, and each bean is caught by at most one predator.**

## 16. Rewards and the day log

- **Own reward** in a tick is the sum of: pickup (+0.5) if the bean picked, and delivery (+0.5) if it delivered. The day-end clawback (−0.5) is added to the last tick (section 8).
- **Reward** r_t = (1 − w) × own_t + w × (colony deliveries in tick t ÷ beans alive at the start of tick t).
- **The day log** holds one entry per tick for each bean alive at the end of the tick: the input vector x_t, the sampled type, target bits and signal bits, and r_t. A bean that dies loses its log.
- Logs are cleared after the night.

## 17. Night

In this exact order, after the last tick's day-end step:

1. **Store** = fruit delivered today. The store starts at 0 every morning; nothing carries over.
2. **Rank** the alive beans (`ranking.method`):
   - `random`: Shuffle with RANKING draws over the beans sorted by index.
   - `food`: the random order above, then a stable sort by deliveries today, highest first.
   - `talk`: the same, sorted by ticks with a non-zero message today, highest first.
   - `chain`: the same, sorted by chain score, highest first. score(x) = Σ_{d=0..chain_depth} γ^d × Σ_{y ∈ contacts_d(x)} deliveries(y), with γ = `ranking.chain_gamma`. contacts_0(x) = {x}. contacts_1(x) = beans that heard x at least once today. contacts_d = beans first reached at hop d (each bean counts once, at its shortest hop). A contact's term is weighted by log(1 + times it heard its predecessor).
3. **Feed:** going down the ranking, the first min(store, n) beans eat 1 food each. Every other bean **dies (starved)**. store −= fed.
4. **Free IDs:** the indices of beans caught today and starved tonight become free.
5. **Train:** every fed bean runs PPO on its day log (section 18).
6. **Births:** while store > 0, go down the fed beans in ranking order, cycling back to the top as often as needed. Each step makes one kid of that parent: the lowest free index, an exact copy of the parent's **just-trained** weights, zero Adam state and step count, a new birth number, in the City. store −= 1. If no bean was fed, nobody is born and the run ends (extinction, logged).
7. **Reset for the morning:**
   - trees refill according to section 14;
   - every bean is in the City, not carrying, with zero memory;
   - messages are zero;
   - predators keep their position and patrol state, with eating = 0;
   - day logs are cleared;
   - day += 1.

The population can never exceed max_beans = T × F.

## 18. Training (PPO, nightly, per bean)

The separately invoked [midday experiment](MIDDAY_STUDY.md) compares this reference update with a split schedule. Frozen checkpoints evaluate decisions with learning disabled.

Each fed bean trains **only on its own day log**, with its own weights and its own Adam state. Nothing is shared or summed across beans.

**Old values:** with the weights before training, rerun the network over the whole day (memory from zero), with gradients off, giving logp_old_t and V_old_t. The daytime C++ forward pass is **not** reused here, so the small float differences between it and LibTorch don't matter.

**Log-probability** of what the bean did at tick t:
- log π(type)
- \+ [type = go to] × Σ over target bits of log Bernoulli
- \+ [beans_talk] × Σ over signal bits of log Bernoulli

**Entropy:** H(type) + Σ H(target bits) + [beans_talk] × Σ H(signal bits).

**Advantages (GAE):** δ_t = r_t + γ V_old_{t+1} − V_old_t, with V_old_D = 0 (the day is the episode). A_t = Σ_k (γλ)^k δ_{t+k}. Returns R_t = A_t + V_old_t. Then normalise A over the bean's day: (A − mean) ÷ (population std + 1e-8).

**For each of `ppo.epochs` epochs:**
1. Rerun the whole day with gradients on, memory from zero, which is backpropagation through time.
2. ratio_t = exp(logp_t − logp_old_t).
3. L_clip = −mean_t min(ratio_t × A_t, clip(ratio_t, 1 − ε, 1 + ε) × A_t).
4. L_V = mean_t (V_t − R_t)².
5. L_H = −mean_t entropy_t.
6. loss = L_clip + `value_coef` × L_V + `entropy_coef` × L_H.
7. Backward. Clip the bean's gradient to global norm `max_grad_norm`, over this bean's parameters only.
8. Adam step with the bean's own m, v and step count; bias correction uses this bean's step count.

**LibTorch rules:**
- `torch::set_num_threads(1)`. LibTorch never creates its own parallelism; our OpenMP threads and MPI ranks do.
- Beans are trained in chunks of `ppo.train_chunk`. A rank's fed beans are sorted by index and cut into consecutive chunks. Each chunk stacks its beans' weights into batched tensors ([chunk, out, in]) and uses batched matrix multiplication (`bmm`). The last chunk is padded with masked dummy beans whose loss is zero.
- Each bean's loss is computed and reduced **separately**: means are over that bean's ticks only. The chunk backward pass runs on the sum of the beans' losses; a bean's gradient then depends only on its own loss.
- **Adam and gradient clipping are written by us**, on the stacked tensors, per bean. Do not use `torch::optim`, because its step count is shared across the tensor and clipping would mix beans.
- **Requirement (test T5): a bean's trained weights must be bit-identical whether it trains alone or in any chunk.** If LibTorch can't guarantee this on SciTech, train with chunk size 1 until it can; correctness beats speed.
  - *How it is met (29 Nov, measured with LibTorch 2.5.1 on SciTech and GCC 13):* the batched products are a broadcast multiply and a sum over the input dimension, not `bmm` (which picks its kernel by batch size), and LibTorch runs its plain kernels, `ATEN_CPU_CAPABILITY=default` (its SIMD kernels treat a tensor's tail differently, so results depend on the chunk's size). The trainer refuses to start without that variable. This keeps chunks of 32 at about 2.3× the speed of chunks of 1 (`env/README.md`).
- Weights live in our own per-bean arrays between nights. They are copied into chunk tensors for training and back out afterwards.

## 19. Experiments

All experiments are config switches. The Slurm job array index chooses the seed.

| Experiment | Keys |
|---|---|
| A, no communication | `--config data/exp/a_no_comm.ini` (`comm.beans_talk = false`) |
| B, communication | default |
| Silencing | `comm.ablation = silence`, `comm.ablation_from_day = K`. From day K on, every message is zero, but beans still sample signals and the log-prob still counts them. |
| Scrambling | `comm.ablation = scramble`, same K. From day K on, every message is replaced by random bits (SCRAMBLE draws, entity = speaker). |
| Teamwork weight | `reward.teamwork_weight` ∈ {0, 0.5, 0.9} |
| Predator pressure | `predators.start_count = 0`, or `balance.trees_per_predator` ∈ {12, 6, 3} |
| Message size | `comm.message_bits` ∈ {id_bits − 4, auto, id_bits + 8} |
| Type bit | `ids.type_bit = false` |
| Ranking | `ranking.method = food` (extra) |
| Scaling (HPC only) | `world.scale` ∈ {1, 4, 16, 64, 256}; fewer days, time per tick and per night |

Training continues during ablation days. The analysis compares the days before and after K.

**Seeds:** 10 per setting while developing, 30 for the figures in the report.

## 20. Parallel design

### 20.1 Determinism (the correctness test)

With the same binary and config, `days.csv` and the final weights hash must be **bit-identical** for:
- 1 rank × 1 thread;
- 1 rank × 4 threads;
- 2 ranks × 2 threads;
- 4 ranks × 1 thread.

How the code makes this hold:
- Every draw is keyed as in section 5.
- Every output value is computed by one owner in a fixed order.
- Any floating-point reduction that reaches an output (statistics, rewards) is summed **in bean-index order**, never as an OpenMP or MPI reduction tree.
- Integer counts may use any reduction.
- CUDA runs are exempt: GPU maths is repeatable on one GPU, but it isn't bit-identical to the CPU, so GPU and CPU results are compared statistically.

### 20.2 Serial baseline (M2)

Everything above in one process. `parallel.sensing = naive` is the baseline that the optimisation is measured against.

### 20.3 OpenMP (M3)

- `#pragma omp parallel for` over the rank's own beans for sense, decide (the forward pass) and move. Each iteration writes only its own bean's slots.
- Over predators for decide and move.
- Over trees for pickups: each tree's lottery is independent.
- Over training chunks at night, with `schedule(dynamic, 1)`. Each thread runs LibTorch with 1 internal thread. The starting instinct's imitation chunks run the same way.
- Over predators for their catch choice (each predator's choice and its CATCH_PICK draw are its own); the conflict lottery and births stay serial: they're small, and they're Amdahl's serial part, so time them separately.
- The thread count is read once at start-up (`omp_get_max_threads()`, so `OMP_NUM_THREADS`) before LibTorch is set to one thread, and every parallel region names it (`src/core/parallel.hpp`).

### 20.4 MPI by bean (M4: `parallel.decomposition = agents`)

- **Ownership:** bean index i belongs to rank i mod P (cyclic, so reused low indices spread evenly).
- **Replicated on every rank:** the whole snapshot (all beans' public state: alive, x, y, in_city, carrying, message), trees, predators, the colony store and the ranking. Every rank computes these identically.
- **Owned only (5 Dec):** a rank stores the weights, the Adam state and step counts, and the big day logs (inputs, target bits, signal bits, also for the instinct's practice days) only for its own beans: bean b at slot b ÷ P on rank b mod P. So these shrink as 1/P; with one rank the slot is the bean and nothing changes. Rewards, action types, log lengths and memory stay per bean on every rank (small, and the rewards feed `days.csv`). The study modes copy by bean index and refuse more than one rank per map.
- **Each tick:**
  1. Each rank senses, decides and moves **its own** beans from the replicated S_t.
  2. **MPI_Allgatherv** of one fixed-size record per own bean: index, new x, new y, action type, decoded target, signal bits. Every rank then has every bean's decision.
  3. Every rank runs steps 5 to 11 of the tick (deliveries, pickups, catches, trees, messages, rewards) **replicated**, and predators decide and move replicated. Every rank reaches the same S_{t+1}.
  4. Each rank keeps day logs only for its own beans.
- **Night:** feeding, ranking, free IDs and births are replicated. Training: each rank trains its own fed beans. Births: when a kid's owner rank differs from its parent's, the parent's owner sends the weights with point-to-point MPI, with messages ordered by kid index. Adam state is zeroed, not sent.
- **Outputs:** rank 0 writes the files. The weights hash is built from per-bean hashes gathered to rank 0 and combined in bean-index order.
- **How it is built (4 Dec, `src/mpi/comm.cpp`):** the decision record is 28 bytes (index, new cell, type, decoded target, target bits as a value, signal bits packed into 32 bits, so `comm.message_bits` ≤ 32). Counts go round with `MPI_Allgather`, the records with `MPI_Allgatherv`. Rewards and log lengths are computed replicated for every bean; inputs, sampled bits and memory are kept only for owned beans. Starting weights are drawn only by their owner. Births post `MPI_Isend`/`MPI_Irecv` in birth order with one tag (MPI's non-overtaking rule pairs each kid with its parent) and wait once. The per-bean hashes are summed with `MPI_Allreduce` (each slot has one owner, so the sum is exact). Each phase's time in `timings.csv` is the slowest rank's (`MPI_Allreduce` max). `comm.csv`, traces and the study modes need one rank per map. An MPI build starts MPI only when a launcher started it (`srun` with PMIx, `mpirun`, or PMI in the environment); run plainly (the tests, `--print-config`) it is one process, because Open MPI's singleton start hangs inside a Slurm job.
- **Many maps in one job (`parallel.maps` = G):** the job's ranks are split with `MPI_Comm_split` into G equal groups; group g runs its own map with seed `run.seed` + g, with MPI by bean inside the group, and its rank 0 writes that map's folder. Groups never talk to each other. This is how the science runs use the cluster (for example 30 maps × 4 threads in one job).

### 20.5 Map strips (phase 2: `parallel.decomposition = strips`)

Horizontal strips of rows, one per rank. The rank whose strip holds a bean owns it. Each tick, ranks exchange a halo of width max(V, R, predator speed) rows of bean public state with their neighbours (point-to-point, as in Practice 2) and migrate beans that crossed, **with** weights, Adam state, memory and the day log. At most W ÷ halo strips (5 in the start world, so strips are for scaled worlds). Night training stays split by bean. The output must be bit-identical to `agents`. The rest of the design is up to the owner, as long as it follows this section and 20.1.

### 20.6 CUDA (`brain.forward = cuda`)

Our own kernel for the daytime forward pass of all of a rank's beans, from the same weight layout (section 11). It must match the CPU forward within 1e-5 (test T4). Kernel design is up to the owner. A second kernel for sensing may follow.

## 21. Output

Each run writes to `results/runs/<run.name>-s<seed>-<git short sha>-<SLURM_JOB_ID or "local">/`:

| File | Contents |
|---|---|
| `run.json` | The fully resolved config (every `auto` filled in), git sha, dirty flag, ranks, threads, host names, LibTorch version, start and end time, whether `allow_unbalanced` was used, and the instinct (`seconds` it took, fruit delivered on each practice day) |
| `days.csv` | One row per day: `day, beans_start, caught, fruit_picked, fruit_delivered, fruit_lost_day_end, fed, starved, births, beans_end, trips_mean, reward_mean, message_ones_frac, weights_hash` (the hash is empty unless `output.checksum_every_day`) |
| `comm.csv` | Every `output.comm_log_every` ticks, one row per alive bean: `day, tick, bean, x, y, carrying, in_city, nearest_tree (−1 if none), nearest_tree_fruit, predators_seen, action_type, target_id, target_valid, message_hex, heard_ids` (heard_ids separated by `;`) |
| `timings.csv` | `day, phase, seconds` for phases sense, decide, move, allgather, resolve, predators, rank_feed, train, births, io, the maximum over ranks |
| `final_weights_hash.txt` | The weights hash at the end of the run |

- trips_mean = fruit delivered ÷ beans_start: the achieved trips per bean per day ([BALANCING.md](BALANCING.md)).
- **Weights hash:** FNV-1a 64 over each alive bean's parameters as float32 bytes in flat order, one hash per bean; the run hash is FNV-1a 64 over (bean index, bean hash) pairs in index order.
- `results/runs/` is not committed. Curated CSVs and figures for the report go in `results/`, named after the experiment and git sha.

## 22. Tests

| Test | Checks | Required from |
|---|---|---|
| T1 Config | `--print-config` derived values equal `analysis/balance.py` for default, debug and every overlay | M2 |
| T2 Determinism | The four runs in 20.1 on the debug config give identical `days.csv` (including the hash column) and final hash (`tests/t2_determinism.sh`, run by `slurm/04_build_mpi.sbatch`) | T2a/b at M3, T2c/d at M4 |
| T3 Sensing | naive and grid give identical runs (in `tests/t2_determinism.sh`, plus the scale 16–256 comparisons in 9) | M3 |
| T4 Forward | C++ forward (and CUDA) vs the PyTorch prototype vectors: max absolute difference ≤ 1e-5 | M2 (CUDA at its milestone) |
| T5 Chunk independence | A bean trained alone, in a chunk of 32, and in the padded last chunk ends with identical weights | M2 |
| T6 Training | One LibTorch PPO night on prototype vectors: weights within 1e-5 of the PyTorch prototype | M2 |
| T7 Balance | Every config in `data/` passes `analysis/balance.py` | Always |
| T8 Instinct | The scripted forager delivers fruit on practice days; a bean's imitated weights are identical alone and in a chunk; with the instinct, day 0 of the start world delivers more fruit than without it | M2 |

Tests live in `tests/`. Prototype vectors live in `tests/vectors/`, generated by `prototype/make_vectors.py`.

## 23. Code layout

| Path | Contents |
|---|---|
| `src/core/` | Config loading and `auto` resolution, Philox wrapper and purpose codes, IDs and bit encoding, hashing |
| `src/world/` | Grid geometry, City, trees and placement, lairs, snapshot double buffer, tick driver |
| `src/agents/` | Bean sensing, input encoding, action decoding, movement; predator behaviour tree; catches |
| `src/comm/` | Message array, the hearing rule (naive and grid) |
| `src/nn/` | Weight layout and initialisation, our forward pass, LibTorch training (PPO, our Adam and clipping), the chunking |
| `src/mpi/` | Agents decomposition (all-gather, weight transfer for births); strips later |
| `src/cuda/` | Forward kernel |
| `src/io/` | `run.json`, CSV writers, timers |
| `third_party/random123/` | Vendored Random123 headers |
| `tests/` | T1–T8 |
| `prototype/` | The PyTorch prototype: same network, inputs and PPO (sections 10 to 18) in Python, for checking that learning works and for the test vectors. It doesn't have to match the C++ run for run. |
| `analysis/` | `balance.py`, metrics and plots from the CSVs |
| `slurm/` | One numbered script per job, for example `01_libtorch_probe.sbatch`, `10_serial_baseline.sbatch` |

## 24. Build order and acceptance

| Milestone | Done when | Proposed owner |
|---|---|---|
| M0, 27 Nov | Env probe ran; LibTorch test job compiled and ran on a compute node; modules and LibTorch version pinned in `env/`; the PyTorch prototype shows learning (fruit per bean rises over days, compared with an untrained population) | Everyone |
| M2 serial, 1 Dec | The whole simulation runs serially with LibTorch training; T1, T4, T5, T6, T7 pass; serial timing job on SciTech | Ali |
| M3 OpenMP, 4 Dec | T2a/b and T3 pass; thread-scaling job on 1 node; cell grid measured against naive | Declan |
| M4 MPI, 8 Dec | Agents decomposition; T2c/d pass; 1-vs-2-node runs; per-phase profiling | Matteo |
| CUDA, 10 Dec | Forward kernel; T4 on GPU; GPU vs full OpenMP node | Kiril |
| Science, 12 Dec | Section 19 experiments run as job arrays; metrics and plots | Javi |
| Final, 15 Dec | Report and EuroHPC plan in one PDF, slides (5-minute presentation), README, `REPRODUCE.md` | Everyone |
| Phase 2 | Strips decomposition (20.5), then the fully hand-written C++ training (PROJECT.md section 11) | After the above works |

### Experimental nightly experience scaling (30 Nov 2026)

The separately invoked [natural communication study](NATURAL_COMMUNICATION.md) compares one ordinary day with four or sixteen copies per nightly update. Only the designated day's ecology continues. The ordinary simulator retains its one-day rule. This experiment was authorized for a CPU cluster study with naturally chosen signals and ordinary rewards.
