"""Colony outcomes of talk vs no-talk arms over many maps, paired by seed.

Reads run folders (days.csv) named <prefix>-talk-s<seed>-... and <prefix>-notalk-s<seed>-...
and prints, per arm and as paired differences with a 95% map bootstrap:

- nights survived: days the colony ran (an extinct colony scores the days it lasted, out of
  run.days);
- alive at the last day;
- lifetime fruit delivered;
- fruit per bean-day: a map's fruit delivered / its beans alive at the start of each day,
  averaged over maps;
- caught per 100 bean-days, the same way.

With two prefixes (for example tw05 and tw09) it also prints the interaction: how much the
talk effect changes between them, paired by seed.

    python analysis/talk_outcomes.py results/talk-teamwork-42823/runs --prefix tw05 --prefix tw09
"""
import argparse
import csv
import glob
import os
import random
import re


def load(folder):
    rows = list(csv.DictReader(open(os.path.join(folder, "days.csv"), newline="")))
    beans = sum(int(r["beans_start"]) for r in rows)
    return {
        "nights": len(rows),
        "alive": 1.0 if rows and int(rows[-1]["beans_end"]) > 0 and len(rows) == DAYS else 0.0,
        "fruit": sum(int(r["fruit_delivered"]) for r in rows),
        "per_bean": sum(int(r["fruit_delivered"]) for r in rows) / beans,
        "caught": 100.0 * sum(int(r["caught"]) for r in rows) / beans,
    }


def arm(root, prefix, name):
    runs = {}
    for d in glob.glob(os.path.join(root, f"{prefix}-{name}-s*")):
        m = re.match(rf"{re.escape(prefix)}-{name}-s(\d+)-", os.path.basename(d))
        if m and os.path.exists(os.path.join(d, "days.csv")):
            runs[int(m.group(1))] = load(d)
    return runs


def mean(runs, seeds, key):
    return sum(runs[s][key] for s in seeds) / len(seeds)


METRICS = [
    ("Nights survived", lambda r, s: mean(r, s, "nights")),
    ("Alive at the last day", lambda r, s: mean(r, s, "alive")),
    ("Lifetime fruit delivered", lambda r, s: mean(r, s, "fruit")),
    ("Fruit per bean-day", lambda r, s: mean(r, s, "per_bean")),
    ("Caught per 100 bean-days", lambda r, s: mean(r, s, "caught")),
]


def boot(stat, seeds, reps=10000, rng=random.Random(1)):
    vals = sorted(stat([rng.choice(seeds) for _ in seeds]) for _ in range(reps))
    return vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--prefix", action="append", required=True)
    ap.add_argument("--days", type=int, default=100)
    a = ap.parse_args()
    global DAYS
    DAYS = a.days
    effects = {}
    for p in a.prefix:
        talk, silent = arm(a.root, p, "talk"), arm(a.root, p, "notalk")
        seeds = sorted(set(talk) & set(silent))
        print(f"\n## {p}: {len(seeds)} paired maps (talk {len(talk)}, no talk {len(silent)})")
        if not seeds:
            raise SystemExit(f"error: no paired runs for {p} under {a.root}")
        print("| Outcome | Talk | No talk | Talk - no talk [95% map bootstrap] |")
        print("|---|---:|---:|---:|")
        for name, f in METRICS:
            d = lambda s, f=f: f(talk, s) - f(silent, s)
            lo, hi = boot(d, seeds)
            print(f"| {name} | {f(talk, seeds):.3f} | {f(silent, seeds):.3f} | "
                  f"{d(seeds):+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        effects[p] = (talk, silent, seeds)
    if len(a.prefix) == 2:
        (t0, s0, k0), (t1, s1, k1) = effects[a.prefix[0]], effects[a.prefix[1]]
        seeds = sorted(set(k0) & set(k1))
        print(f"\n## Interaction: talk effect at {a.prefix[1]} minus at {a.prefix[0]}, "
              f"{len(seeds)} maps")
        print("| Outcome | Difference of differences [95% map bootstrap] |")
        print("|---|---:|")
        for name, f in METRICS:
            d = lambda s, f=f: (f(t1, s) - f(s1, s)) - (f(t0, s) - f(s0, s))
            lo, hi = boot(d, seeds)
            print(f"| {name} | {d(seeds):+.3f} [{lo:+.3f}, {hi:+.3f}] |")


DAYS = 100
if __name__ == "__main__":
    main()
