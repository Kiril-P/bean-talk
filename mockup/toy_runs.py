"""Batch runner for the toy prototype: one (experiment, seed) run per call.

Used by slurm/01_toy_language.sbatch as a job array. Experiments and their
parameters come from an INI file (data/toy_runs.ini); the simulation rules
are exactly mockup/toy_sim.py, only its parameters are set from the config.

  python3 mockup/toy_runs.py data/toy_runs.ini --count         # number of tasks
  python3 mockup/toy_runs.py data/toy_runs.ini --task 3 --out results/runs/x
  python3 mockup/toy_runs.py data/toy_runs.ini --task 0 --out /tmp/t --days 5   # quick test

Per day it records: beans and predators alive, food delivered, catches,
code agreement for "predator" and "food" (toy_sim.consistency), and
intelligibility: the share of (speaker, listener) pairs where the listener
decodes the speaker's "food" or "predator" code as the same situation.
Agreement can rise from inheritance alone; intelligibility is what talking needs.
"""
import argparse
import configparser
import copy
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_sim  # noqa: E402
from toy_sim import FOOD, PRED, TICKS_PER_DAY, consistency  # noqa: E402

POPCOUNT = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)


def intelligibility(genomes, sits=(FOOD, PRED)):
    """Share of ordered pairs (speaker != listener) where the listener's Hamming-nearest
    own code to the speaker's code for situation s is its own code for s. Ties go to the
    lowest index, as np.argmin does in toy_sim."""
    n = len(genomes)
    if n < 2:
        return float("nan")
    G = np.asarray(genomes, dtype=np.int64)
    out = []
    for s in sits:
        d = POPCOUNT[G[:, s][:, None, None] ^ G[None, :, :]]   # [speaker, listener, own code]
        ok = d.argmin(axis=2) == s
        np.fill_diagonal(ok, False)
        out.append(ok.sum() / (n * (n - 1)))
    return float(np.mean(out))


class RunWorld(toy_sim.World):
    """toy_sim.World plus per-day counters and an optional message scramble (ablation)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.scramble = False
        self._catches = 0
        self.daylog = []          # (food delivered, catches) per finished day

    def listen(self, i, snap):
        heard = super().listen(i, snap)
        if self.scramble:         # listeners still hear someone, but the bits are noise
            heard = [(sx, sy, int(self.rng.integers(0, 2 ** toy_sim.BITS))) for sx, sy, _ in heard]
        return heard

    def day_end(self):
        self._catches += sum(1 for e in self.events if e[0] == "catch")
        self.daylog.append((int(self.store), self._catches))
        self._catches = 0
        super().day_end()

    def step(self):
        super().step()
        if self.tick != 0:        # day did not end in this step (day_end counted its own tick)
            self._catches += sum(1 for e in self.events if e[0] == "catch")


def load(path):
    cp = configparser.ConfigParser(inline_comment_prefixes=(";",))
    cp.read(path)
    base = dict(cp["defaults"])
    exps = []
    for name in cp.sections():
        if name == "defaults":
            continue
        p = dict(base)
        p.update({k: v for k, v in cp[name].items()})
        exps.append((name, dict(days=int(p["days"]), seeds=int(p["seeds"]), beans=int(p["beans"]),
                                preds=int(p["preds"]), beans_talk=p["beans_talk"].lower() == "true",
                                bits=int(p["bits"]), mu=float(p["mu"]), ranking=p["ranking"],
                                ablate_days=int(p["ablate_days"]))))
    return exps


def run_days(w, days, refound_beans=30):
    rec = dict(beans=[], preds=[], agree_pred=[], agree_food=[], intel=[], refounds=0)
    for _ in range(days):
        alive = [b for b in w.beans if b["alive"]]
        rec["beans"].append(len(alive))
        rec["preds"].append(sum(p["alive"] for p in w.preds))
        rec["agree_pred"].append(consistency(alive, PRED))
        rec["agree_food"].append(consistency(alive, FOOD))
        rec["intel"].append(intelligibility([b["genome"] for b in alive]))
        if len(alive) < 4:        # toy rule from toy_sim.evolve: refound from the City
            w.beans = [w.new_bean(w.random_genome()) for _ in range(refound_beans)]
            rec["refounds"] += 1
        for _ in range(TICKS_PER_DAY):
            w.step()
    start = len(w.daylog) - days
    rec["delivered"] = [d for d, _ in w.daylog[start:]]
    rec["catches"] = [c for _, c in w.daylog[start:]]
    return rec


def git_commit():
    for f in ("COMMIT",):
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", f)
        if os.path.exists(p):
            return open(p).read().strip()
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--task", type=int)
    ap.add_argument("--out")
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--days", type=int, help="override days (quick tests)")
    a = ap.parse_args()

    exps = load(a.config)
    tasks = [(name, p, s) for name, p in exps for s in range(p["seeds"])]
    if a.count:
        print(len(tasks))
        return
    if a.task >= len(tasks):
        print(f"task {a.task} >= {len(tasks)} tasks, nothing to do")
        return
    name, p, s = tasks[a.task]
    if a.days:
        p = dict(p, days=a.days, ablate_days=min(p["ablate_days"], a.days))
    seed = 1000 + s

    toy_sim.MU, toy_sim.BITS = p["mu"], p["bits"]
    t0 = time.time()
    w = RunWorld(seed=seed, n_beans=p["beans"], n_preds=p["preds"],
                 beans_talk=p["beans_talk"], ranking=p["ranking"])
    rec = run_days(w, p["days"])
    out = dict(experiment=name, seed=seed, params=p, main=rec)
    if p["ablate_days"] > 0:
        out["ablation"] = {}
        for label, scr in (("real", False), ("scrambled", True)):
            wc = copy.deepcopy(w)
            wc.scramble = scr
            out["ablation"][label] = run_days(wc, p["ablate_days"])
    out["meta"] = dict(git=git_commit(), host=platform.node(), python=platform.python_version(),
                       numpy=np.__version__, wall_s=round(time.time() - t0, 2),
                       slurm_job=os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID"),
                       slurm_task=os.environ.get("SLURM_ARRAY_TASK_ID"))
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, f"{name}_seed{seed}.json")
    with open(fn, "w") as f:
        json.dump(out, f)
    m = rec
    print(f"{name} seed {seed}: agree(pred) {m['agree_pred'][-1]:.2f} intel {m['intel'][-1]:.2f} "
          f"beans {m['beans'][-1]} preds {m['preds'][-1]} refounds {m['refounds']} "
          f"wall {out['meta']['wall_s']} s -> {fn}")


if __name__ == "__main__":
    main()
