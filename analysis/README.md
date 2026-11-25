# Analysis

Python scripts that turn simulation CSVs into plots and metrics (docs/PROJECT.md section 5: cooperation outcome, silencing, mechanism, balance check), plus `balance.py`, the balance calculator (docs/BALANCING.md; standard library only). Nothing here runs on the cluster's compute nodes.

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r analysis/requirements.txt
```
