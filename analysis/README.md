# Analysis

Python scripts that turn simulation CSVs into plots and metrics (docs/PROJECT.md section 5: cooperation outcome, silencing, mechanism, balance check), plus `balance.py`, the balance calculator (docs/BALANCING.md; standard library only). Nothing here runs on the cluster's compute nodes.

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r analysis/requirements.txt
```

## Paired outcomes (`paired.py`)

Compares two conditions over matched seeds (standard library; matplotlib only for the plot). Runs are paired by `run.seed`, and the script refuses runs that are truncated, from different commits (or a dirty tree), or whose config differs in anything but the declared experiment setting. It writes `daily.csv`, `summary.txt` and `outcomes.png` (survival, food per bean, population against the ceiling).

```sh
# frozen network (control) vs PPO training
python3 analysis/paired.py --control results/runs/frozen-s* --treatment results/runs/train-s* \
    --out results/paired-train --control-label frozen --treatment-label train

# communication off (data/exp/a_no_comm.ini, comm.beans_talk = false) vs on
python3 analysis/paired.py --control results/runs/notalk-s* --treatment results/runs/talk-s* \
    --out results/paired-talk --control-label notalk --treatment-label talk
```

Fruit per bean is compared only on days when both runs of a pair are alive; extinct runs stay in survival and population as 0 beans. `--allow-mixed-commits` overrides the commit check (recorded in the summary); `--no-plot` skips the figure. Test: `tests/paired_outcomes.py`.
