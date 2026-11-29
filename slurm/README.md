# Slurm jobs

One sbatch script per experiment, numbered in the order we need them. Always submit from the repo root so relative paths work. Logs go to `results/runs/`.

| Script | Purpose |
|---|---|
| `00_env_probe.sbatch` | Record cluster specs into `env/cluster-specs/` |
| `01_libtorch_probe.sbatch` | Build and run `tests/libtorch_probe/` on a compute node: LibTorch version, repeatability and the T5 chunk question. Unpack LibTorch in `~/libtorch` first (instructions in the script); record the result in `env/README.md` |
| `02_gpu_probe.sbatch` | `nvidia-smi` and the CUDA modules on a `gpu` node with `--gres=gpu:1` (the 00 probe had no GPU) |
| `03_build_and_test.sbatch` | Build with LibTorch and OpenMP on a compute node and run every test; leaves the binary in `build/` for the run scripts |
| `10_serial_baseline.sbatch` | M2 serial baseline on 1 core: the debug config, plus one training night for 32 and 165 beans |
| `30_learning_sweep.sbatch` | Do the beans learn? 12 one-core runs of 100 days: no / fewer predators × trained / frozen (`ppo.epochs = 0`) / trained without the entropy bonus × 2 seeds; summarise with `analysis/learning.py` |
| `31_training_variants.sbatch` | Which training settings let beans learn? 12 one-core runs of 100 days without predators: PPO learning rate, epochs, own-only reward, food ranking, a stronger combination × 2 seeds |
| `32_critic_and_talk.sbatch` | Does the critic trained in the instinct make PPO learn, and does talking help? 12 one-core runs of 100 days with 3 predators: frozen / no critic / critic / critic without talk / critic with food ranking, plus critic without predators × 2 seeds |
| `33_history_days.sbatch` | Does PPO learn when each bean trains on its own last 5 or 10 days (`ppo.history_days`), and does talking then help? 12 one-core runs of 100 days: no predators with 5 / 10 days / today only at learning rate 0.0001; 3 predators with 5 days, with and without talk, and with food ranking × 2 seeds |

Numbering: `0x` setup and probes, `1x` baselines and timing, `2x` scaling, `3x` science experiments (job arrays, array index = seed). Experiments are chosen with `--config data/exp/...` and `--set` (docs/IMPLEMENTATION.md section 19).
