# Tests

The tests T1–T8 and when each must pass are defined in `docs/IMPLEMENTATION.md` section 22. `vectors/` holds the reference data written by `prototype/make_vectors.py`.

Run them all with `ctest --test-dir build --output-on-failure` after building (ctest sets `ATEN_CPU_CAPABILITY=default` and `OMP_NUM_THREADS=1` itself; on SciTech use `slurm/03_build_and_test.sbatch`) (the Python ones need Python 3 on the path; T1 and T7 need only the standard library).

| CTest name | File | Checks | State |
|---|---|---|---|
| `core` | `test_core.cpp` | Philox against Random123's known answers, uniform, Pick m, Shuffle, IDs, FNV-1a | passes |
| `T4_forward` | `test_forward.cpp` | Our C++ forward vs `vectors/forward.txt`, a whole day with memory, ≤ 1e-5 | passes (max diff ~1e-7) |
| `world` | `test_world.cpp` | Tree and lair placement, patrol ring, hearing ties, movement, catch conflicts, day/night invariants | passes |
| `T1_config` | `t1_config.py` | `--print-config` derived values and balance checks == `analysis/balance.py`, every config | passes |
| `T7_balance` | `t7_balance.py` | Every config in `data/` passes `balance.py` | passes |
| `paired_outcomes` | `paired_outcomes.py` | `analysis/paired.py` on synthetic runs: seed pairing, daily metrics, refusal of mixed commits, truncated runs and inconsistent configs | passes |
| `science_jobs` | `science_jobs.py` | Every task of the science job arrays (`slurm/33_comm.sbatch`) gives a config `bean_talk` accepts; each seed runs once per condition; conditions differ only in the experiment's key | passes |
| `repeatable` | `repeatable.py` | Same binary and config twice: identical `days.csv`, `comm.csv`, final hash (the serial half of T2) | passes |
| `T6_training` | `test_train.cpp` | One LibTorch PPO night vs `vectors/ppo_night.txt`, ≤ 1e-5 | passes (max diff ~5e-7), with `BT_TORCH` |
| `T5_chunks` | `test_chunk.cpp` | A bean's weights bit-identical alone, in a chunk of 32 and in the padded last chunk | passes, with `BT_TORCH` and `ATEN_CPU_CAPABILITY=default` |
| `T8_instinct` | `test_instinct.cpp` | The scripted forager delivers on practice days; imitated weights bit-identical in chunks of 1, 32 and 7; day 0 delivers more with the instinct than without | with `BT_TORCH` and `ATEN_CPU_CAPABILITY=default` |
| T2a–d, T3 | (M3, M4) | Threads and ranks bit-identical; naive vs grid sensing | later milestones |

`bench_train.cpp` is not a test: it times one training night (`bench_train <beans> <chunk>`).

`libtorch_probe/` is not a test of the simulation: it is the M0 probe built by `slurm/01_libtorch_probe.sbatch`.
