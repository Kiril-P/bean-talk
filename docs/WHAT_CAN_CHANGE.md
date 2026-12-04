# What can change, and how

Every rule in Bean Talk has one of four labels. Check the label before changing anything, in code, config or docs. Agents working in this repo must follow this file exactly: **never change a LOCKED or PINNED rule on your own initiative, even if it looks like an improvement.** Raise it with the team instead.

| Label | Meaning | Who can change it | How |
|---|---|---|---|
| 🔒 **LOCKED** | A team decision from the 25 Nov design session. It defines the project. | The whole team, together | Team agreement, then in one pull request: update PROJECT.md (decision log), IMPLEMENTATION.md, this file and the config |
| 📌 **PINNED** | Fixed during the wrap-up so everyone builds the same thing. Not debated, but must not drift. | The owner of that part, with the team told before merging | A pull request that updates IMPLEMENTATION.md, this file and the code together, and says why in the description |
| 🎛️ **TUNABLE** | A number in `data/*.ini`. Meant to be adjusted while testing. | Anyone | In an overlay or `--set` for experiments: freely, as long as `analysis/balance.py` passes. In `data/default.ini`: a pull request with a line in the PROJECT.md decision log. |
| ❓ **OPEN** | Not decided yet. The default in force is listed. | The team | Decide, then relabel it here and log it in PROJECT.md |

**Guardrails that apply to every change:**
- **Memory and communication are the point.** Any change that weakens a bean's memory or its communication must be flagged to the team, even if the rule is TUNABLE.
- **HPC first.** Never make the work lighter: no smaller networks, no dropped parallel technology, no shortcuts that reduce compute to save effort.
- **Determinism.** No change may break the bit-identical test (IMPLEMENTATION.md section 20.1).
- **Balance.** Every committed config must pass `python3 analysis/balance.py`.

---

## 🔒 LOCKED

### Question and approach
- The research question: **can agents learn to cooperate via communication?** Not language emergence, not exploration.
- HPC first: as many neural-network agents as possible, with our own OpenMP, MPI (multi-node) and CUDA code, run with Slurm.
- C++ for the simulation. All-Python is ruled out.
- Communication is rewarded **only indirectly**: never a reward for talking itself.

### World
- One City, a single cell, in the centre. Beans in it can't be caught.
- Beans leave and enter the City any number of times a day; leaving is never its own action.
- Several beans may share any cell.
- Trees hold limited fruit, disappear when emptied, and refill at night.
- A bean doesn't know a tree emptied unless it sees it or is told.
- Small world first, but nothing in the code may assume the small world.
- **Balancing by formula:** a few knobs, everything else derived (`auto`) and checked. Ticks per day are derived, not fixed.

### IDs and messages
- Every tree and bean has an ID, used both in the code and by the beans.
- Dead beans' IDs are reused (lowest first, at night).
- One ID space with a type bit (tree/bean). Removing the bit is an experiment only.
- A message can hold any ID: message bits = ID bits + spare bits, derived. Bit counts are not tied to powers of two.
- **One hearing rule everywhere** (inside or outside the City, same cell or not): the nearest 3 within talk range, ties filled by a seeded draw per listener.

### Beans
- One **recurrent** neural network per bean. **The memory layer is core and must never be removed.**
- Inputs: nearest 3 trees (ID, position, fruit), nearest 3 predators (position, eating), nearest 3 beans with their messages (one list), carrying, in the City, distance to the City.
- **Not inputs:** time of day, direction to the City.
- Outputs every tick: one action **and** one signal.
- Actions: **go home, stay, go to X** (tree or bean, by ID, anywhere, even unseen). No flee, no wander.
- Movement for each action is deterministic.
- Carry capacity 1. A bean outside at day end is teleported home and its fruit is lost.

### Learning and reward
- Training happens only at night, in the City. The optional [midday timing experiment](MIDDAY_STUDY.md) varies this rule in its own training entry point.
- Night order: **feed → train → births**.
- PPO with a recurrent actor-critic. Each bean trains only on its own day.
- Kids are an **exact copy** of the parent's just-trained network.
- Reward = (1 − w) × own + w × colony share. Own = **+0.5 pickup, +0.5 delivery, −0.5 if still holding at day end.**
- Teamwork weight w: default 0.5; w = 0 / 0.5 / 0.9 is a core experiment.
- Networks: our own forward pass by day; LibTorch only for night gradients. A fully hand-written C++ training version comes later, once this works.

### Night
- All food is shared. Ranking: **random** (the main setting). Food brought is the one comparison if time allows.
- Shortage kills from the bottom of the ranking. Surplus makes kids from the top, cycling round, with **no limit** per bean. If a cap is ever added, leftover food spoils.

### Predators
- A fixed number, a deterministic behaviour tree, no network, no feeding, no births, no deaths.
- Spawn at lairs on the map edge, with no home logic.
- Faster than beans; same sight as beans; chase the **loneliest** visible bean, otherwise patrol trees.
- A catch takes **exactly one** bean within 1 cell, then the predator stops to eat.

### Parallel
- MPI: **by bean first**, map strips second.
- Bit-identical results across serial, OpenMP and MPI runs of the same binary.

---

## 📌 PINNED

Fixed in the wrap-up for consistency. The full detail is in IMPLEMENTATION.md, in the section given.

| Rule | Value | Section |
|---|---|---|
| Distance metric | Chebyshev, everywhere | 2 |
| Movement | King steps toward the target; clamped at map edges; no wrap | 2, 13 |
| Map shape | Square (height = width) | 2 |
| City position | (⌊W/2⌋, ⌊W/2⌋) | 2 |
| "In the City" | Ends its move on the City cell; passing through doesn't count | 13 |
| Predators and the City | Never step onto the City cell; a step that would turns 45° clockwise, else anticlockwise (changed in PR #4) | 13 |
| Config layering | default → overlays → `--set`; `auto` resolved at start-up; refuse unbalanced configs unless `run.allow_unbalanced` | 3 |
| ID numbering | Trees row-major after placement; type bit = most significant bit; bits MSB first everywhere | 4 |
| RNG | Philox4x32-10 (Random123); counter (entity, global tick, purpose, draw index); the purpose codes table; the Pick-m, Shuffle, Bernoulli and Categorical procedures | 5 |
| Tree placement | Uniform with rejection; ≥ 3 from the City; not on the map edge | 6 |
| Lair placement | Evenly spaced clockwise round the edge from (0, 0) | 6 |
| Starting beans | Each with its own random weights (PyTorch-style uniform init from the RNG), then the starting instinct: practice beside a scripted forager with no predators and no messages, and copy it; the critic may also learn the forager's returns; signal bits are not trained (added 29 Nov) | 6, 11, 11.1 |
| Tick order | The 12 steps of section 8: deliveries before pickups before catches | 8 |
| Pickups | Only from the bean's target tree, within 1 cell; lottery when claimants exceed fruit | 8 |
| Sensing order | (distance, index) for trees and predators; draw order for tied beans | 9 |
| Input encoding | Exact layout and normalisation; empty slot = zeros with present = 0 | 10 |
| Network | tanh encoder → GRU cell → 4 heads (type softmax, target bits, signal bits, value); the flat parameter order | 11 |
| Sampling | Target and signal bits always sampled; target used only for "go to" | 12 |
| Invalid target | The bean stays | 12 |
| Following a bean | Walk to its snapshot cell | 13 |
| Predator details | Tie order (loneliness, distance, draw); patrol ring clockwise, restarted from the nearest ring cell after a new tree, a chase or a walk (PR #4); eating counter; catch-conflict lottery | 15 |
| PPO details | GAE with V = 0 at day end; per-bean advantage normalisation; per-bean gradient clipping; our own Adam with per-bean step counts; old log-probs recomputed at night by LibTorch | 18 |
| LibTorch use | 1 internal thread; chunks; a bean's result must not depend on its chunk (test T5) | 18 |
| Kid optimiser | Adam state zeroed; weights copied | 17 |
| MPI ownership | Bean i on rank i mod P; resolution replicated on every rank; one all-gather per tick | 20.4 |
| Float reductions | Any that reach an output are summed in bean-index order | 20.1 |
| Compiler | `-O3 -ffp-contract=off`, never `-ffast-math`; the same binary for determinism comparisons | 1 |
| Outputs | Folder naming, `run.json`, `days.csv`, `comm.csv`, `timings.csv`, FNV-1a weights hash | 21 |
| Tests | T1–T8 and when each is required (T8, the instinct, added 29 Nov) | 22 |
| Code layout | Section 23 | 23 |

---

## 🎛️ TUNABLE

Every number in `data/default.ini` not marked LOCKED or PINNED there. The main ones:

| Group | Keys |
|---|---|
| Balance knobs | `balance.trips_per_day`, `tree_spacing`, `talk_over_sight`, `start_fraction`, `trees_per_predator` |
| World | `world.width`, `fruit_per_tree`, `lair_count`, `scale` |
| Speeds and senses | `beans.max_move`, `sight_radius`; `predators.sight_radius`, `loneliness_radius`, `patrol_ticks` |
| Derived values | Anything `auto` may be overridden with a number, as long as the balance checks pass or the run is marked `allow_unbalanced` |
| Network size | `brain.hidden_units`, `memory_units` (growing is fine; **shrinking needs the team**, because it makes the work lighter) |
| PPO | `ppo.*`: epochs, clip, learning rate, Adam settings, discount, GAE λ, coefficients, grad norm, chunk size |
| Reward | `reward.teamwork_weight` (the experiment sweeps it) |
| Starting instinct | `instinct.days` (0 = off), `instinct.steps`, `instinct.learning_rate`, `instinct.train_value` |
| Experiment switches | `world.fruit_distribution` (uniform or uneven), `comm.beans_talk`, `comm.ablation`, `ablation_from_day`, `comm.message_bits`, `ids.type_bit`, `ids.extra_bits`, `ranking.method` |
| Run and output | `run.*`, `output.*`, `parallel.sensing`, `parallel.maps` (independent maps per MPI job, added 4 Dec), `brain.forward`, `brain.sample_actions` (false is for evaluation only) |

These are **starting values, to be tuned as we test** (team decision, 25 Nov). Record the values used in each experiment; `run.json` does this automatically.

---

## ❓ OPEN

| Question | Default in force |
|---|---|
| Science only at scale 1 to 4? | Yes |
| Training numbers (learning rate, epochs, network size) | `data/default.ini` values |
| Eating time 1 instead of 2 (1 fails the escape check, so it would need `allow_unbalanced`) | 2 |
| Cluster specs; does LibTorch run on SciTech? | Found out at M0 |
| Official assignment brief and dates | To get |
| Professor's OK on the neural-network model | Assumed; to confirm |
| Strips design beyond IMPLEMENTATION.md section 20.5 | The phase-2 owner decides, within 20.1 and 20.5 |
| CUDA kernel design | The owner decides, within section 20.6 |
| The fully hand-written C++ training version | Phase 2, after the LibTorch version works |

### Experimental nightly experience scaling (30 Nov 2026)

The separately invoked [natural communication study](NATURAL_COMMUNICATION.md) compares one ordinary day with four or sixteen copies per nightly update. Only the designated day's ecology continues. The ordinary simulator retains its one-day rule. This experiment was authorized for a CPU cluster study with naturally chosen signals and ordinary rewards.
