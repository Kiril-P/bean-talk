# Bean Talk: project reference

What we are building and **why**. Last updated 25 Nov 2026, at the end of the design session.

**The documents, and what each one owns:**

| Document | Owns |
|---|---|
| **PROJECT.md** (this file) | The question, the model in plain words, the reasons, requirements, the decision log, the plan |
| [IMPLEMENTATION.md](IMPLEMENTATION.md) | The exact rules to build: geometry, tick order, network, training, RNG, MPI, outputs, tests. **Code follows this file.** |
| [BALANCING.md](BALANCING.md) | The formulas that derive the world's sizes, and the checks |
| [WHAT_CAN_CHANGE.md](WHAT_CAN_CHANGE.md) | What is locked, pinned, tunable or open, and how to change each |

If two documents disagree, IMPLEMENTATION.md wins for how and this file wins for why. Report the disagreement so it gets fixed.

---

## 1. The project in one paragraph

Beans live on a small grid around a single City. They gather fruit from a few trees and bring it home to a shared store, while fixed, scripted predators hunt them. Every bean is driven by **its own recurrent neural network** (it has memory). Each tick the network chooses one action (go home, stay, or go to a tree or a bean by ID) and one signal, which it writes into a shared communication array. Every night in the City, each fed bean trains its network on its day with PPO, and newborns start as exact copies of their parent's trained network. We test **whether beans learn to cooperate through communication**, and we use HPC (our own OpenMP, MPI across nodes and CUDA code, run with Slurm) to run as many neural-network agents, for as long and over as many runs, as the cluster allows.

## 2. Research question

**Can agents learn to cooperate via communication?**

- **Cooperation** means beans act in ways that raise the colony's food and survival, not just their own: sharing out the few trees, not all rushing one tree, avoiding the tree a predator guards, moving in groups.
- **Via communication** means the messages cause it: silence or scramble the messages and the cooperation should drop.
- Predators are the fixed pressure. They are not a variable we study; they are what gives communication something to be about.

**Not the question:** "do beans create a unified language?", "can they invent a word for danger?" or "can they explore?". Whether messages converge to shared codes is supporting evidence at most.

## 3. HPC comes first

This is an HPC course project. The point is to show that HPC makes this experiment possible.

- The goal is **scalability: as many neural-network agents as possible**, using **our own** OpenMP, MPI over multiple nodes and CUDA code, run through Slurm. The project must apply what the course taught (Practice 2: serial vs OpenMP vs MPI vs hybrid, halo exchange, checksums, scaling) to this application.
- We never simplify the model, shrink the networks or drop a parallel technology to make the work lighter.
- When a design choice is open, we pick the option that scales to more agents and more compute.
- Problem size is always a config value. We start with a small world and may make it bigger and more complex later; nothing may assume the small world.

**Why the workload needs HPC.** The start-world network has 138 inputs, a 64-unit encoder, a 64-unit memory (GRU) and four output heads: 35,546 weights. That's about 70,000 floating-point operations per bean per tick to run, and several times that per logged tick to train with PPO at night. At scale 64 (10,450 beans, 205 ticks a day), one 1,000-day run is over 10¹⁴ operations, which is days on one core. The science then needs many runs (communication on/off, predator pressure, teamwork weight, message size, 30 seeds each).

**Where the course material shows up:**

| Course topic | In Bean Talk |
|---|---|
| Serial baseline, checksum validation | Serial run; bit-identical `days.csv` and weights hash across every parallel run |
| OpenMP | Sensing, the daytime forward pass and moves for every bean; night-training chunks |
| MPI collectives | Beans split by ID across ranks; positions and decisions shared each tick with an all-gather |
| MPI halo exchange (Practice 2 stencil) | Map strips (phase 2) |
| Hybrid MPI + OpenMP | Ranks × threads sweeps on 2 nodes |
| Load balance, Amdahl | Beans crowd the City; the replicated resolution step and the nightly feeding are the serial part |
| CUDA | Our own forward-pass kernel |
| Strong and weak scaling, profiling, optimisation | Fixed world on more cores; the density-constant growing world; per-phase timers, `perf`, Nsight; cell-grid sensing as the before/after optimisation |
| Slurm, job arrays | Every run and every seed sweep |

## 4. The model in plain words

The exact rules are in [IMPLEMENTATION.md](IMPLEMENTATION.md); sizes are in [BALANCING.md](BALANCING.md).

**World.** A square grid, 64 × 64 to start. All distances are Chebyshev and beans move in king steps (8 directions). The **City** is one cell in the centre: beans are born there, live there and drop fruit there; inside it they can't be eaten. Beans leave and enter any number of times a day, and several beans may share any cell. There are **33 trees with IDs** (derived), each starting the day with **5 fruit**. An emptied tree disappears until night, and a bean heading for one finds nothing and isn't told. **Predator lairs** sit on the map edge.

**Time.** Each tick, every bean chooses one action and one signal, all at once, from a frozen snapshot of the previous tick. Conflicts are settled by seeded lotteries, never by ID or loop order. Ticks per day are derived from the map size: **26** in the start world (a bean can make about 3 trips to an average tree a day).

**IDs.** Every tree and bean has an ID, used both by the code (the bean's array slot) and by the beans themselves. The first bit says tree or bean. Dead beans' IDs are reused by newborns at night (lowest first), so within a day an ID always means the same bean. The message size is derived so that any ID fits in a message, with 4 spare bits: 13 bits in the start world.

**A bean's brain.** One recurrent network per bean. **Memory is core:** communication and coordination can't emerge without it. Each tick it senses:
- the nearest 3 trees (ID, position, fruit);
- the nearest 3 predators (position, whether it's eating);
- the nearest 3 beans with **their current messages** (ID, position, message), under one hearing rule that applies everywhere, City included;
- its own state (carrying, in the City, distance to the City).

It outputs one action and one signal. The actions are **go home, stay, go to X** (a tree or a bean, by ID, anywhere, even unseen). There is no flee and no wander: to escape, a bean goes home or goes to something far from the predator.

**Carrying.** One fruit at a time, picked automatically at the target tree and dropped automatically in the City. A bean still outside at day end is teleported home, and its fruit is lost.

**Reward and learning.** A bean earns +0.5 for picking a fruit, +0.5 for delivering it, and −0.5 if it is still holding it at day end. Its reward is a mix of that and the colony's deliveries: reward = (1 − w) × own + w × colony share, with teamwork weight w = 0.5. Talking earns nothing by itself; communication only pays off through the food it leads to. Networks only run forward during the day. **Every night, each fed bean trains its own network with PPO on its own day**, then extra food makes kids, which are exact copies of their parent's trained network.

**Night.** All food is shared (the "communist" City). Beans are put in a **random order**. Down that order, each eats 1 food; when food runs out, the rest starve. Fed beans train. Every leftover food makes one kid, going down the order again and cycling round, with no limit per bean. The population can never exceed trees × fruit (165).

**Predators.** A fixed number (6), a deterministic behaviour tree, no network, never fed, never born, never die. They are faster than beans (6 vs 5) and see as far (8). They chase the **loneliest** visible bean, otherwise circle a tree. A catch takes **exactly one** bean within 1 cell; then the predator stops to eat for 2 ticks, so the rest of a group can escape. Beans in the City are safe.

## 5. Experiments and metrics

| Experiment | What changes | What it shows | Status |
|---|---|---|---|
| **A. No communication** | Messages off | What beans learn with sight and memory alone | Core |
| **B. Communication** | Messages on | Does cooperation through communication appear? | Core |
| **Silencing / scrambling** | From day K, messages zeroed or randomised | If food and survival drop, communication was doing the cooperating | Core |
| **Predator pressure** | No predators up to many | Does communication change because of predators? | Core |
| **Teamwork weight** | w = 0 / 0.5 / 0.9 | Does a shared reward make cooperation through communication appear? | Core |
| Message size | Too small to name an ID / default / more spare bits | Does being able to name trees and beans matter? | Sweep |
| Type bit | With / without the tree-or-bean bit | Can beans learn by themselves which IDs are trees? | Extra |
| Ranking | Random vs food brought | Does selection on top of learning change the result? | Extra |

**Metrics** (Python, from the CSVs):
- **Outcome:** food delivered per bean per day, survival, population against the ceiling.
- **Causal test:** the change under silencing and scrambling.
- **Mechanism:** mutual information between what a speaker senses and what it sends (does a message carry a tree ID?); whether listeners go where a message names; how beans spread over trees; how often they move in groups.
- **Descriptive:** whether message codes converge across the population (secondary).
- **Balance check:** achieved trips per bean per day.

Science runs use scale 1 to 4. Larger scales are for HPC timing only (BALANCING.md).

## 6. HPC design

Details in IMPLEMENTATION.md section 20.

- **C++ throughout.** All-Python is ruled out.
- **Networks, for now:** our own forward pass by day (C++ with OpenMP, and a CUDA kernel). LibTorch only computes gradients at night: 1 internal thread, fixed-size chunks of beans, spread by our OpenMP threads and MPI ranks, with our own Adam and clipping per bean. **Once this works and we are happy with it, we will build a second, fully hand-written C++ version** of the training (phase 2).
- **MPI:** first **by bean** (bean i on rank i mod P; one all-gather per tick; resolution replicated on every rank). Then **map strips** with halo exchange as the phase-2 comparison and optimisation. By bean alone already meets the multi-node requirement.
- **Determinism:** the same binary gives bit-identical results on 1 thread, 4 threads, 2 ranks × 2 threads and 4 ranks. GPU runs are compared statistically.
- **Expected bottlenecks:** the network forward pass and night training (compute); naive all-pairs sensing (fixed by the cell grid); the per-tick all-gather as beans grow; the replicated resolution and nightly feeding (the serial part).

## 7. Course requirements and deliverables

From Ali's plan, the 24 Nov check-in brief and our Practice 2. **Check this against the official assignment brief** and put the brief in `docs/`.

| Requirement | Our plan | Status (25 Nov) |
|---|---|---|
| Realistic application | Cooperation through communication, one neural network per agent | Designed |
| Serial baseline through Slurm | Serial C++ (M2) | Not started |
| Two HPC approaches | MPI + OpenMP, our own code | Designed |
| Additional technology | CUDA forward kernel | Designed |
| Multi-node | 2 nodes via `srun` | Designed |
| Strong and weak scaling | Fixed world on more cores; `world.scale` 1 → 256 | Designed |
| Sensitivity analysis | Problem size, decomposition, B, N, R, network size, w | Designed |
| Profiling and bottlenecks | Per-phase timers, `perf`, Nsight, `sacct` | Designed |
| At least one optimisation with evidence | Cell-grid sensing vs naive; strips vs by-bean; batched kernels | Designed |
| Reproducibility | Philox RNG, `REPRODUCE.md`, pinned modules, git sha in every run | Designed; env probe job written |
| Technology matrix | Slurm, OpenMP, MPI, CUDA, LibTorch, profilers: tested / in final app / role | To fill in with real observations |

**Final submission, 15 Dec:** report (5 to 7 pages, with the technology matrix, profiling and optimisation evidence), EuroHPC scale-up plan (1 to 2 pages, resource estimate from measured scaling), 5 slides for a 5-minute live presentation (problem, architecture and technologies, scaling, bottleneck and optimisation, lessons and EuroHPC), README and `REPRODUCE.md`. The report, the EuroHPC plan and any appendices are submitted as one PDF with the repository link; the repository must be accessible to the instructor. There is no video.

## 8. Decision log

All team decisions from the 25 Nov design session, plus the handwritten and Ali's decisions still in force. Rules pinned during the wrap-up (not discussed, but fixed so everyone builds the same thing) are listed in [WHAT_CAN_CHANGE.md](WHAT_CAN_CHANGE.md), not here.

| Date | Decision | Source |
|---|---|---|
| Nov (notes) | Each tick an agent chooses 1 action and 1 communication update | Handwritten |
| Nov (notes) | 5 cells per tick; feeding, deaths and births at night | Handwritten |
| Nov (notes) | All agents act on the previous tick's state, with no priority between beans | Handwritten |
| Nov (notes) | Communist City: shared food, automatic drop-off, nobody owns food | Handwritten |
| Nov (notes) | A ranking always exists; shortage kills from the bottom; surplus makes kids from the top and goes round again | Handwritten |
| Nov (notes) | Asexual duplication; the kid starts as a clone of the parent | Handwritten |
| Nov (notes) | Communication is a fixed-length bit array whose meaning is not predefined | Handwritten |
| 22 Nov | Seeded lotteries for conflicts; counter-based RNG; double-buffered snapshot | Ali's spec |
| 22 Nov | Ranking is a config plug-in | Ali's spec |
| 25 Nov | The question is cooperation through communication | Team |
| 25 Nov | HPC first: maximise networks and scalability with our own OpenMP, MPI and CUDA; never make the work lighter | Team |
| 25 Nov | C++ throughout; all-Python ruled out | Team |
| 25 Nov | One recurrent neural network per bean; **memory is core** (flag anything that weakens memory or communication) | Team |
| 25 Nov | Training only at night in the City, with PPO and a recurrent actor-critic; night order is feed, train, births | Team |
| 25 Nov | Kids are an exact copy of the parent's trained network | Team |
| 25 Nov | Networks: our own forward pass by day, LibTorch for night training; a fully hand-written C++ training version later, once this works | Team |
| 25 Nov | Small world first (64 × 64, few trees, modest population); everything general so it can grow | Team |
| 25 Nov | Balancing: a few knobs, everything else derived by formula and checked (`analysis/balance.py`); ticks per day are derived | Team |
| 25 Nov | Knob values (k = 3 trips, spacing 1.4, talk 1.5 × sight, start 30%, 6 trees per predator, F = 5) are starting values, tuned as we test | Team |
| 25 Nov | One City, a single cell; beans leave and enter any number of times a day; several beans may share a cell | Team |
| 25 Nov | Trees have limited fruit, disappear when emptied and refill at night; a bean doesn't know a tree emptied unless it sees it or is told | Team |
| 25 Nov | Every tree and bean has an ID used both in the code and by the beans; dead beans' IDs are reused; one ID space with a type bit | Team |
| 25 Nov | Message size = ID bits + spare bits, derived from the config, so any ID fits; not tied to powers of two | Team |
| 25 Nov | Actions: go home, stay, go to X (tree or bean, by ID, anywhere); no flee, no wander; movement is deterministic | Team |
| 25 Nov | Inputs: nearest 3 trees, 3 predators (with "eating"), 3 beans with their messages (one list); carrying, in the City, distance to the City; no time of day, no direction to the City | Team |
| 25 Nov | One hearing rule everywhere (City included): nearest 3 within range, ties filled by a seeded draw per listener | Team |
| 25 Nov | Every tick the network outputs one action and one signal | Team |
| 25 Nov | Carry 1 fruit; a bean outside at day end is teleported home and its fruit is lost | Team |
| 25 Nov | Reward = (1 − w) × own + w × colony share; own = +0.5 pickup, +0.5 delivery, −0.5 if still holding at day end; communication rewarded only indirectly | Team |
| 25 Nov | Teamwork weight w = 0.5 by default; w = 0 / 0.5 / 0.9 is a core experiment | Team |
| 25 Nov | Ranking is random; food brought is the one comparison if time allows | Team |
| 25 Nov | No limit on kids per bean per night; if a cap is ever added, leftover food spoils | Team |
| 25 Nov | Predators: fixed number, deterministic behaviour tree, no network, feeding, births or deaths; edge lairs; faster than beans, same sight; chase the loneliest bean | Team |
| 25 Nov | A catch takes one bean within 1 cell, then the predator eats for 2 ticks (1 may be tried) | Team |
| 25 Nov | MPI: by bean first, map strips second | Team |
| 28 Nov | PINNED fix: a predator whose step would land on the City turns it 45° (clockwise first) instead of stopping, which froze predators whose path crossed the City | PR #4 review (Kiril, Ali) |
| 28 Nov | PINNED fix: a predator restarts circling from its nearest ring cell after a chase or a walk, so it never jumps further than its speed | PR #4 review (Kiril, Ali) |
| 29 Nov | Starting beans get an instinct before day 0: they practise beside a scripted forager (nearest tree, else a favourite tree; carry it home) with no predators and no messages, and copy it. Random brains never walk to one tree long enough to reach it, so day 0 fed almost nobody and nothing could learn (day 0: 0–4 fruit without, 47 with). The instinct teaches nothing about predators or talking, and both experiments start from it | Ali (proposal, team to confirm) |
| 29 Nov | TUNABLE: `instinct.steps` 200 → 1000 and `instinct.learning_rate` 0.001 → 0.003. With 200 steps a bean picked the nearest tree only 18% of the time (each of the 9 target bits must be nearly certain for the whole ID to come out right); with 1000 it is 46% and day 0 delivers 94 fruit instead of 54 (the scripted forager: ~100). 3000 steps or a rate of 0.01 add nothing. Cost: ~6 min per run start on one core | Ali |
| 29 Nov | New switch `instinct.train_value` (default false): the instinct can also train the critic on the scripted forager's discounted returns, to test whether a random critic is why PPO erodes the instinct. Tested (job 40397): no clear gain (flat colony without predators, but no better than the frozen control with them), so it stays off. PPO itself (section 18) is unchanged | Ali |
| 1 Dec 2026 | Compare the normal overnight update with a separate midday-plus-night training schedule on matched uneven-fruit maps. Both use the same rewards, without assigned message meanings. | [Midday experiment](MIDDAY_STUDY.md) |
| 4 Dec 2026 | Parallel layer built on Matteo's branch: OpenMP over beans, predators and training chunks; the cell grid for sensing, chases and catches (identical results); MPI by bean with an all-gather of 28-byte decisions; `parallel.maps` splits one MPI job into independent maps (`MPI_Comm_split`). No rule of the model changed. | Ali |
| 4 Dec 2026 | Value of information (`analysis/info_value.cpp`): a scripted colony told the nearest tree with fruit delivers the same as one using its own sight without predators (−0.2%, 30 maps) and 17% more with 3 or 6 predators. Food messages can't help a predator-free colony. | Ali |
| 5 Dec 2026 | Memory per rank now shrinks with the rank count: weights, Adam state and the big day logs are kept only for a rank's own beans (slot = bean ÷ ranks). Before, every rank held them for all `max_beans` (about 18 GB per rank at scale 64 on any rank count), so more ranks could split the work but never fit a bigger world. Results are unchanged (same hash on one rank; T2/T3 across ranks). | Ali |
| 1 Dec 2026 | The optional uneven-fruit experiment keeps the daily food supply and the starting foraging instinct fixed. With 33 trees, 16 start with 1 fruit, 16 with 9 and one with 5; their assignments change each morning. The default colony has 5 on each tree. | Natural communication experiment |

**Dropped:** Ali's fixed five-rule movement, the four-situation genome with Hamming decoding, predator feeding and births, the predators-talk phases, the walled 5 × 5 City, the 200 × 200 map with many trees; the "no talking in the City" rule; the separate City listening ring.

## 9. Open questions

| # | Question | Default in force until decided |
|---|---|---|
| Q1 | Science runs at scale 1 to 4 only, with larger scales for HPC timing? | Yes (BALANCING.md) |
| Q2 | Training numbers (learning rate, epochs, network size) | The values in `data/default.ini`; tuned on the debug config |
| Q3 | Eating time 1 instead of 2? | 2 |
| Q4 | Cluster specs, and does LibTorch run on SciTech? | To find out at M0 (env probe, LibTorch test job) |
| Q5 | Official assignment brief and remaining milestone dates | To get; put the brief in `docs/` |
| Q6 | Is the neural-network model fine with the professor? | Assumed yes; send a short message to confirm |

## 10. How we got here

1. **Handwritten notes (Nov):** agents choose an action and a message each tick; communist City; a ranking that rewards communication chains. The goal was cooperation through communication.
2. **Ali's spec (22 Nov)** kept the world and the HPC design, but replaced agent choice with five fixed movement rules plus an evolving message code decoded by Hamming distance. Only the message labels could evolve, so agents had no say in what they did.
3. **Check-in deck (24 Nov)** followed the spec: "can they invent their own word for danger?". The Python toy even showed talking beans surviving worse (48 vs 68 alive), because listeners couldn't learn to use what they heard.
4. **Design session (25 Nov)** went back to the original question and settled the design above.

**Out of date and not to be built from:** the check-in deck in `presentation/` (a separate, self-contained folder). Ali's 22 Nov spec, the old decisions table and the Python toy environment were removed on 25 Nov; they are in git history.

## 11. Plan to 15 December

Owners are a proposal until the team confirms. Acceptance criteria per milestone are in IMPLEMENTATION.md section 24.

| By | Work | Proposed owner |
|---|---|---|
| 27 Nov (M0) | Env probe; LibTorch test job on SciTech; pin modules; the PyTorch prototype learns on the small world; message to the professor | Everyone |
| 1 Dec (M2) | Serial C++: the whole simulation with LibTorch training; tests T1, T4–T7 | Ali |
| 4 Dec (M3) | OpenMP and the cell grid; T2a/b, T3; thread scaling | Declan |
| 8 Dec (M4) | MPI by bean; T2c/d; 1-vs-2-node runs; profiling | Matteo |
| 10 Dec | CUDA forward kernel vs a full OpenMP node | Kiril |
| 12 Dec | Science runs and metrics | Javi |
| 15 Dec | Report and EuroHPC plan in one PDF, slides, README, `REPRODUCE.md` | Everyone |
| Phase 2 | Map strips; fully hand-written C++ training | After the above works |

## Team

| Name | GitHub |
|---|---|
| Kiril Petrovski | @Kiril-P |
| Ali | @Allaawii |
| Declan | @Declamski |
| Javi Cruz | @javocruz |
| Matteo | @Inventure72 |

### Experimental nightly experience scaling (30 Nov 2026)

The separately invoked [natural communication study](NATURAL_COMMUNICATION.md) compares one ordinary day with four or sixteen copies per nightly update. Only the designated day's ecology continues. The ordinary simulator retains its one-day rule. This experiment was authorized for a CPU cluster study with naturally chosen signals and ordinary rewards.
