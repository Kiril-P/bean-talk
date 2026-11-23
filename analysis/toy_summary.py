"""Summarise a toy language job array (slurm/01_toy_language.sbatch).

  python3 analysis/toy_summary.py results/runs/toy-lang-<jobid> [--plot results/toy] [--js presentation/results.js]

Prints one row per experiment: mean +- sd over seeds of the last `--tail` days of
predator-code agreement, intelligibility, beans, predators, food delivered and catches,
plus refounds (toy extinctions) and the message-scramble ablation where it ran.
--js writes the same numbers as window.RESULTS for the deck.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

KEYS = ["agree_pred", "agree_food", "intel", "beans", "preds", "delivered", "catches"]


def tail_mean(rec, k, tail):
    v = np.asarray(rec[k][-tail:], dtype=float)
    return float(np.nanmean(v))


def summarise(run_dir, tail):
    runs = defaultdict(list)
    for fn in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        with open(fn) as f:
            r = json.load(f)
        runs[r["experiment"]].append(r)
    out, order = {}, []
    for name, rs in runs.items():
        e = dict(n=len(rs), params=rs[0]["params"])
        for k in KEYS:
            vals = [tail_mean(r["main"], k, tail) for r in rs]
            e[k] = dict(mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        e["intel_day0"] = float(np.mean([r["main"]["intel"][0] for r in rs]))
        e["agree_day0"] = float(np.mean([r["main"]["agree_pred"][0] for r in rs]))
        e["refounds"] = int(sum(r["main"]["refounds"] for r in rs))
        e["wall_s"] = float(np.mean([r["meta"]["wall_s"] for r in rs]))
        e["series"] = {k: np.nanmean(np.array([r["main"][k] for r in rs], dtype=float), axis=0).round(4).tolist()
                       for k in ("agree_pred", "intel", "beans")}
        if "ablation" in rs[0]:
            ab = {}
            for lab in ("real", "scrambled"):
                ab[lab] = {k: float(np.mean([np.nanmean(r["ablation"][lab][k]) for r in rs]))
                           for k in ("beans", "catches", "delivered")}
            # paired per seed: scrambled minus real, mean beans over the ablation window
            d = [np.mean(r["ablation"]["scrambled"]["beans"]) - np.mean(r["ablation"]["real"]["beans"]) for r in rs]
            ab["beans_diff"] = dict(mean=float(np.mean(d)), sd=float(np.std(d, ddof=1)) if len(d) > 1 else 0.0,
                                    lower_in=int(sum(x < 0 for x in d)), n=len(d))
            e["ablation"] = ab
        out[name] = e
        order.append(name)
    meta = runs[order[0]][0]["meta"] if order else {}
    return dict(run_dir=os.path.normpath(run_dir), tail_days=tail, job=meta.get("slurm_job"),
                git=meta.get("git"), host=meta.get("host"), experiments=out)


def table(S):
    print(f"job {S['job']}  git {S['git']}  (means over seeds of the last {S['tail_days']} days)")
    hdr = f"{'experiment':16}{'n':>3}{'agree':>13}{'intel':>13}{'beans':>12}{'preds':>10}{'food/day':>10}{'catch/day':>10}{'refound':>8}"
    print(hdr)
    for name, e in S["experiments"].items():
        f = lambda k, p=2: f"{e[k]['mean']:.{p}f}±{e[k]['sd']:.{p}f}"
        print(f"{name:16}{e['n']:>3}{f('agree_pred'):>13}{f('intel'):>13}{f('beans', 0):>12}{f('preds', 1):>10}"
              f"{e['delivered']['mean']:>10.1f}{e['catches']['mean']:>10.1f}{e['refounds']:>8}")
    for name, e in S["experiments"].items():
        print(f"  day-0 baseline {name}: agree {e['agree_day0']:.2f} intel {e['intel_day0']:.2f}")
        if "ablation" in e:
            a = e["ablation"]
            print(f"  ablation ({name}): beans real {a['real']['beans']:.1f} vs scrambled {a['scrambled']['beans']:.1f}; "
                  f"catches/day {a['real']['catches']:.2f} vs {a['scrambled']['catches']:.2f}; "
                  f"scrambled lower in {a['beans_diff']['lower_in']}/{a['beans_diff']['n']} seeds")


def plot(S, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    E = S["experiments"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for name in E:
        for i, k in enumerate(("agree_pred", "intel", "beans")):
            ax[i].plot(E[name]["series"][k], label=name, lw=1.2)
    for a, t in zip(ax, ("Agreement on the predator code", "Intelligibility (food + predator)", "Beans alive")):
        a.set_title(t); a.set_xlabel("day")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    p = os.path.join(out, f"toy-lang-{S['job']}.png")
    fig.savefig(p, dpi=130)
    print("plot", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--tail", type=int, default=50)
    ap.add_argument("--json")
    ap.add_argument("--js")
    ap.add_argument("--plot")
    a = ap.parse_args()
    S = summarise(a.run_dir, a.tail)
    table(S)
    slim = dict(S, experiments={k: {kk: vv for kk, vv in v.items() if kk != "series"} for k, v in S["experiments"].items()})
    if a.json:
        os.makedirs(os.path.dirname(a.json), exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(slim, f, indent=1)
    if a.js:
        with open(a.js, "w") as f:
            f.write("// Generated by analysis/toy_summary.py from a cluster job array. Do not edit by hand.\n")
            f.write("window.RESULTS = " + json.dumps(slim, indent=1) + ";\n")
    if a.plot:
        plot(S, a.plot)
