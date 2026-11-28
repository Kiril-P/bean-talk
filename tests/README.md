# Tests

The tests T1–T7 and when each must pass are defined in `docs/IMPLEMENTATION.md` section 22. `vectors/` holds the reference data written by `prototype/make_vectors.py`.

Run them all with `ctest --test-dir build --output-on-failure` after building (the Python ones need Python 3 on the path; T1 and T7 need only the standard library).

| CTest name | File | Checks | State |
|---|---|---|---|
| `core` | `test_core.cpp` | Philox against Random123's known answers, uniform, Pick m, Shuffle, IDs, FNV-1a | passes |
| `T4_forward` | `test_forward.cpp` | Our C++ forward vs `vectors/forward.txt`, a whole day with memory, ≤ 1e-5 | passes (max diff ~1e-7) |
| `world` | `test_world.cpp` | Tree and lair placement, patrol ring, hearing ties, movement, catch conflicts, day/night invariants | passes |
| `T1_config` | `t1_config.py` | `--print-config` derived values and balance checks == `analysis/balance.py`, every config | passes |
| `T7_balance` | `t7_balance.py` | Every config in `data/` passes `balance.py` | passes |
| `repeatable` | `repeatable.py` | Same binary and config twice: identical `days.csv`, `comm.csv`, final hash (the serial half of T2) | passes |
| T5, T6 | (to write with `src/nn/train_torch.cpp`) | Chunk independence; one LibTorch PPO night vs `vectors/ppo_night.txt` | need LibTorch (SciTech) |
| T2a–d, T3 | (M3, M4) | Threads and ranks bit-identical; naive vs grid sensing | later milestones |

`libtorch_probe/` is not a test of the simulation: it is the M0 probe built by `slurm/01_libtorch_probe.sbatch`.
