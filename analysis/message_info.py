"""How much do the beans' messages say about the sender? (comm.csv, IMPLEMENTATION.md section 21)

For each map and each window of days, the mutual information (bits) between the sender's
message and five facts about the sender: carrying fruit, sees a tree, sees a predator, in the
City, and its action type. Reported for the single most informative message bit (a fair,
low-bias estimate) and for the whole message (biased upwards when the message has many
values; compare it with its shuffled baseline). The shuffled baseline permutes the fact
within the window, so it is what pure estimation noise gives.

    python analysis/message_info.py results/runs/maps-talk-*/ --windows 0-9 90-99
"""
import argparse
import csv
import math
import os
import random
import statistics as st
from collections import Counter

FACTS = {
    "carrying": lambda r: r["carrying"],
    "sees_tree": lambda r: r["nearest_tree"] != "-1",
    "sees_predator": lambda r: int(r["predators_seen"]) > 0,
    "in_city": lambda r: r["in_city"],
    "action": lambda r: r["action_type"],
}


def mi(xs, ys):
    n = len(xs)
    cx, cy, cxy = Counter(xs), Counter(ys), Counter(zip(xs, ys))
    return sum(c / n * math.log2(c * n / (cx[x] * cy[y])) for (x, y), c in cxy.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--windows", nargs="+", default=["0-9", "90-99"])
    ap.add_argument("--min-rows", type=int, default=2000)
    a = ap.parse_args()
    windows = [tuple(int(x) for x in w.split("-")) for w in a.windows]
    rng = random.Random(1)
    res, bits = {}, 0
    for folder in sorted(a.folders):
        with open(os.path.join(folder, "comm.csv"), encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        bits = len(rows[0]["message_hex"]) * 4
        for lo, hi in windows:
            sel = [r for r in rows if lo <= int(r["day"]) <= hi]
            if len(sel) < a.min_rows:
                continue
            msgs = [int(r["message_hex"], 16) for r in sel]
            for name, fact in FACTS.items():
                y = [fact(r) for r in sel]
                ysh = y[:]
                rng.shuffle(ysh)
                best = max(mi([(m >> b) & 1 for m in msgs], y) for b in range(bits))
                base = max(mi([(m >> b) & 1 for m in msgs], ysh) for b in range(bits))
                res.setdefault((lo, hi, name), []).append((best, base, mi(msgs, y), mi(msgs, ysh)))
    print(f"message bits: {bits}")
    print(f"{'days':8s} {'fact':14s} {'maps':>4s} {'best bit':>9s} {'shuffled':>9s} {'whole msg':>10s} {'shuffled':>9s}")
    for (lo, hi, name), v in sorted(res.items()):
        print(f"{lo:>3d}-{hi:<4d} {name:14s} {len(v):4d} {st.mean(x[0] for x in v):9.4f} "
              f"{st.mean(x[1] for x in v):9.4f} {st.mean(x[2] for x in v):10.4f} {st.mean(x[3] for x in v):9.4f}")


if __name__ == "__main__":
    main()
