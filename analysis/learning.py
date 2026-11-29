"""Do the beans learn? Summarise runs' days.csv files in blocks of days.

For each run name (all seeds together) and each block of days it prints, averaged over
the seeds' days that were still alive:
  fruit/bean   fruit delivered / beans at the start of the day (trips_mean)
  caught/bean  beans caught / beans at the start of the day
  lost/bean    fruit still held at day end / beans at the start of the day
  beans        beans at the start of the day
and how many seeds were still alive in that block. Learning shows as fruit/bean rising
(and caught/bean falling) for "train" runs and not for their "frozen" control.

    python3 analysis/learning.py results/runs/learn-*  [--block 10]
"""

import argparse
import collections
import csv
import os
import re


def run_name(folder):
    # <run.name>-s<seed>-<sha>-<job>
    m = re.match(r"(.+)-s\d+-[^-]+-[^-]+$", os.path.basename(folder.rstrip("/")))
    return m.group(1) if m else os.path.basename(folder)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run folders (with days.csv)")
    ap.add_argument("--block", type=int, default=10, help="days per block")
    args = ap.parse_args()

    # name -> block -> list of (fruit/bean, caught/bean, lost/bean, beans) per run-day
    data = collections.defaultdict(lambda: collections.defaultdict(list))
    seeds = collections.defaultdict(int)
    last_day = {}
    for folder in args.runs:
        path = os.path.join(folder, "days.csv")
        if not os.path.exists(path):
            continue
        name = run_name(folder)
        seeds[name] += 1
        with open(path) as f:
            rows = list(csv.DictReader(f))
        last_day[folder] = len(rows)
        for r in rows:
            b0 = int(r["beans_start"])
            if b0 == 0:
                continue
            blk = int(r["day"]) // args.block
            data[name][blk].append((int(r["fruit_delivered"]) / b0, int(r["caught"]) / b0,
                                    int(r["fruit_lost_day_end"]) / b0, b0))

    for name in sorted(data):
        print(f"\n{name}  ({seeds[name]} seeds)")
        print("  days      fruit/bean  caught/bean  lost/bean   beans  runs alive")
        for blk in sorted(data[name]):
            rows = data[name][blk]
            n = len(rows)
            alive = sum(1 for _ in rows) / args.block
            mean = [sum(r[k] for r in rows) / n for k in range(4)]
            lo, hi = blk * args.block, blk * args.block + args.block - 1
            print(f"  {lo:3d}-{hi:<3d}  {mean[0]:10.3f}  {mean[1]:11.3f}  {mean[2]:9.3f}"
                  f"  {mean[3]:6.1f}  {alive:9.1f}")


if __name__ == "__main__":
    main()
