# Decisions and open questions

None of these block coding: until answered, the code uses the placeholder (see `data/default.ini`). When one is decided, fill in **Answer** and update the config.

## For the teacher

| # | Question | Options | Placeholder | Answer |
|---|---|---|---|---|
| T1 | Which ranking decides who gets fed first and who starves? | Random / food brought / communication-chain score | Random | |
| T2 | Is a hand-coded-rules model with inherited, mutating message codes acceptable as our "realistic application"? | Yes / needs changes | Yes | |
| T3 | Does a 2-node map split plus job-array sweeps satisfy the multi-node requirement? | Yes / needs more | Yes | |
| T4 | How much GPU time can we use for the CUDA experiment? | Hours per week / per job | Short jobs, 1 GPU | |

## For the group: simulation rules

| # | Question | Options | Placeholder | Answer |
|---|---|---|---|---|
| G1 | How many bits is each message? | 2, 4, 7, 8, 16 | 8, plus a sweep | |
| G2 | Can predators hear bean messages (eavesdropping)? | Yes / visibility bonus only / only in an extra phase | Visibility bonus | |
| G3 | Can beans talk while inside the City? | Yes / no | Yes | |
| G4 | How many fruit can a bean carry? | 1 or more | 1 | |
| G5 | How many beans and predators at the start? | Any | 50 / 5 | |
| G6 | Map size, tree density and fruit per tree F? | Any | Tuned on first runs | |
| G7 | Where do the City and the Evil Lair sit? | Centre / edge / random | City centre, Lair on edge | |
| G8 | Does a predator catch on the same cell or an adjacent one? | Same / adjacent | Same cell | |
| G9 | What does a kid cost, and does leftover food spoil? | 1 extra food or more; spoil / keep | 1 extra, spoils | |
| G10 | What mutation rate μ? | Per-bit flip probability | 0.01, tuned | |
| G11 | Do listeners decode by nearest code or a separate listen table? | Hamming-nearest / listen table | Hamming-nearest | |
| G12 | Must a bean's four codes be different from each other? Without a rule, two situations can share a code and whole lineages inherit the confusion (21 of 52 beans by day 60 in the toy). | No rule / all distinct / at least 2 bits apart | At least 2 bits apart; random and mutated genomes are redrawn until they comply | |

## Information we still need

| # | Question | Answer |
|---|---|---|
| I1 | SciTech cluster specs: cores per node, RAM, GPU model, partitions, module versions | Probe job 36633 (`env/cluster-specs/2026-11-23-36633/`): 3 nodes (fortran, haskell, julia), each 2 × AMD EPYC 9755 (256 cores, 512 threads), 400–750 GB RAM, RTX 6000 GPUs (2, 2, 1). Partitions `cpu` (default, 7 days), `gpu` (3 days), `interactive` (8 h); account `students`. No `module` command; system GCC 14.2.0, `mpicc` present, `nvcc` not on the default PATH. |
| I2 | Repo name, and should commits show only our names as authors? | `bean-talk`; yes, team members only |
| I3 | Remaining milestone and final submission dates | |
