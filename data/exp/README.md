# Experiment overlays

One overlay per experiment, layered on top of `data/default.ini`:

```sh
bean_talk --config data/default.ini --config data/exp/a_no_comm.ini --set run.seed=7
```

Sweeps (teamwork weight, predator count, message bits, ...) use `--set` from the Slurm job array instead of one file per value. The full experiment list and the exact keys each one changes are in `docs/IMPLEMENTATION.md` section 19. Every overlay must pass `python3 analysis/balance.py data/default.ini data/exp/<file>.ini`.
