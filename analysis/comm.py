"""Message analysis ("Mechanism", docs/PROJECT.md section 5) from comm.csv.

Reads run folders (comm.csv + run.json, docs/IMPLEMENTATION.md section 21) of a control
group and, optionally, a treatment group, and writes daily metrics that ask whether
messages carry information about the world and whether listeners and groups use it.

The t-1 pairing. In the row (day, t, bean), message_hex is the message the bean SENT,
which was chosen at tick t-1. nearest_tree is the sensing of the state at tick t, and
heard_ids, the action and the target are the decision taken at tick t. So whatever a
speaker sensed when it chose a message sits in that same bean's row at (day, t-1).
Every metric that links a message to a tree uses that earlier row. Tick 0 has no
earlier row (ticks restart each day) and is skipped for those metrics. This needs
output.comm_log_every = 1, otherwise the earlier row does not exist; other values
are refused.

Metrics per run and day (an empty cell means the metric is undefined that day):
- Speaker MI: mutual information I(tree; message) in bits over pairs (the speaker's
  nearest_tree at t-1, its message at t), only where that tree is not -1 and the bean
  was outside the City at t-1. h_tree is the entropy of the tree variable, the upper
  bound for the MI. mi_shuffle_mean is the MI after shuffling the messages within the
  day (--shuffles times), mi_excess = mi - mi_shuffle_mean, and mi_p is the
  permutation p-value (1 + #shuffles with MI >= observed) / (1 + shuffles).
- Follow rate: among decisions at tick t that heard at least one speaker and go to a
  tree (action GO_TO, valid target that decodes to a tree), the fraction whose target
  tree equals the nearest_tree at t-1 of at least one heard speaker.
- Spread over trees: per tick, among beans going to a tree, the entropy of the
  target-tree distribution divided by log2(number of such beans), and the crowding,
  the mean number of OTHER beans with the same target tree. Day value = mean over
  ticks with at least 2 such beans.
- Grouping: per tick, among beans outside the City, the fraction that have another
  such bean within Chebyshev distance predators.catch_radius. Day value = mean over
  ticks with at least 1 such bean.

    python3 analysis/comm.py --control results/runs/comm-notalk-s* --treatment results/runs/comm-talk-s* \\
        --out results/comm-analysis --control-label notalk --treatment-label talk
"""

import argparse
import collections
import csv
import json
import math
import os
import random
import statistics
import sys

COLUMNS = ("day", "tick", "bean", "x", "y", "carrying", "in_city", "nearest_tree",
           "nearest_tree_fruit", "predators_seen", "action_type", "target_id", "target_valid",
           "message_hex", "heard_ids")
GO_TO = 2
METRICS = ("mi", "h_tree", "mi_excess", "follow_rate", "spread_entropy", "spread_crowding", "grouping")
DAILY_COLUMNS = ("label", "run", "seed", "day", "speaker_n", "h_tree", "mi", "mi_shuffle_mean",
                 "mi_excess", "mi_p", "follow_rate", "follow_n", "spread_entropy", "spread_crowding",
                 "spread_ticks", "grouping", "grouping_ticks")
Row = collections.namedtuple("Row", "tick bean x y in_city tree action target valid msg heard")


def fail(run, msg):
    raise SystemExit(f"error: {run}: {msg}")


def need(run, d, key, kind, what):
    v = d.get(key) if isinstance(d, dict) else None
    ok = isinstance(v, kind) and not (kind is not bool and isinstance(v, bool))
    if not ok:
        fail(run, f"{what} missing or not of the expected type")
    return v


def load_run(path):
    try:
        with open(os.path.join(path, "run.json"), encoding="utf-8") as f:
            meta = json.load(f)
        with open(os.path.join(path, "comm.csv"), newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), None)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        fail(path, f"cannot read run files: {e}")
    missing = [c for c in COLUMNS if c not in (header or [])]
    if missing:
        fail(path, f"comm.csv lacks columns {missing}")
    cfg = need(path, meta, "config", dict, "config")
    run = {
        "path": path,
        "name": os.path.basename(os.path.normpath(path)),
        "sha": need(path, meta, "git_sha", str, "git_sha"),
        "dirty": need(path, meta, "git_dirty", bool, "git_dirty"),
        "seed": need(path, cfg, "run.seed", int, "config run.seed"),
        "tree_count": need(path, cfg, "world.tree_count", int, "config world.tree_count"),
        "type_bit": need(path, cfg, "ids.type_bit", bool, "config ids.type_bit"),
        "index_bits": need(path, cfg, "derived.index_bits", int, "config derived.index_bits"),
        "radius": need(path, cfg, "predators.catch_radius", int, "config predators.catch_radius"),
    }
    every = need(path, cfg, "output.comm_log_every", int, "config output.comm_log_every")
    if every != 1:
        fail(path, f"output.comm_log_every is {every}; the t-1 pairing of messages with the "
                   "speaker's sensing needs every tick (set output.comm_log_every=1)")
    return run


def parse_row(run, reader, rec):
    try:
        i = {c: int(rec[c]) for c in COLUMNS if c not in ("message_hex", "heard_ids")}
        heard = tuple(int(x) for x in rec["heard_ids"].split(";")) if rec["heard_ids"] else ()
        msg = rec["message_hex"]
        if not msg:
            raise ValueError("empty message_hex")
    except (ValueError, TypeError, AttributeError) as e:
        fail(run["path"], f"comm.csv line {reader.line_num}: bad row ({e})")
    return i["day"], Row(i["tick"], i["bean"], i["x"], i["y"], i["in_city"], i["nearest_tree"],
                         i["action_type"], i["target_id"], i["target_valid"], msg, heard)


def iter_days(run):
    """Yield (day, {tick: {bean: Row}}), one day at a time so memory stays bounded."""
    seen = set()
    cur_day, by_tick = None, {}
    with open(os.path.join(run["path"], "comm.csv"), newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for rec in reader:
            day, row = parse_row(run, reader, rec)
            if day != cur_day:
                if cur_day is not None:
                    yield cur_day, by_tick
                if day in seen:
                    fail(run["path"], f"comm.csv line {reader.line_num}: day {day} appears in two separate blocks")
                seen.add(day)
                cur_day, by_tick = day, {}
            beans = by_tick.setdefault(row.tick, {})
            if row.bean in beans:
                fail(run["path"], f"comm.csv line {reader.line_num}: duplicate row for day {day} tick {row.tick} bean {row.bean}")
            beans[row.bean] = row
    if cur_day is not None:
        yield cur_day, by_tick


def tree_of(run, target):
    """The tree index a raw target ID points at, or None (IMPLEMENTATION.md section 3)."""
    if target < 0 or target >= run["tree_count"]:
        return None
    if run["type_bit"] and target >> run["index_bits"] != 0:
        return None
    return target


def entropy(counts, n):
    return -sum(c / n * math.log2(c / n) for c in counts if c)


def mutual_information(trees, msgs):
    n = len(trees)
    joint = collections.Counter(zip(trees, msgs))
    ct = collections.Counter(trees)
    cm = collections.Counter(msgs)
    return sum(c / n * math.log2(c * n / (ct[t] * cm[m])) for (t, m), c in joint.items())


def speaker_mi(run, day, by_tick, shuffles):
    trees, msgs = [], []
    for t, beans in by_tick.items():
        before = by_tick.get(t - 1)
        if before is None:
            continue
        for bean, row in beans.items():
            prev = before.get(bean)
            if prev is not None and prev.tree != -1 and prev.in_city == 0:
                trees.append(prev.tree)
                msgs.append(row.msg)
    n = len(trees)
    out = {"speaker_n": n, "h_tree": None, "mi": None, "mi_shuffle_mean": None, "mi_excess": None, "mi_p": None}
    if n == 0:
        return out
    mi = mutual_information(trees, msgs)
    # Plug-in MI is biased upward with finite samples (many message values, few
    # samples per pair), so even random messages show MI > 0. Shuffling the messages
    # within the day keeps both marginals and breaks the tree-message link, giving
    # the MI that chance alone produces; mi_excess is what is left above it.
    rng = random.Random(run["seed"] * 1_000_003 + day)
    shuffled = list(msgs)
    base = []
    for _ in range(shuffles):
        rng.shuffle(shuffled)
        base.append(mutual_information(trees, shuffled))
    out["h_tree"] = entropy(collections.Counter(trees).values(), n)
    out["mi"] = mi
    if shuffles:
        mean = statistics.fmean(base)
        out["mi_shuffle_mean"] = mean
        out["mi_excess"] = mi - mean
        out["mi_p"] = (1 + sum(b >= mi - 1e-12 for b in base)) / (1 + shuffles)
    return out


def follow_rate(run, by_tick):
    # Only evidence of listening as talk-minus-no-talk: nearby beans often share a
    # nearest tree anyway, so a high rate alone does not show that messages were used.
    followed = total = 0
    for t, beans in by_tick.items():
        before = by_tick.get(t - 1)
        if before is None:
            continue
        for row in beans.values():
            if not row.heard or row.action != GO_TO or row.valid != 1:
                continue
            target = tree_of(run, row.target)
            if target is None:
                continue
            total += 1
            for sp in row.heard:
                prev = before.get(sp)
                if prev is not None and prev.tree != -1 and prev.tree == target:
                    followed += 1
                    break
    return (followed / total if total else None), total


def spread(run, by_tick):
    ents, crowds = [], []
    for beans in by_tick.values():
        targets = []
        for row in beans.values():
            if row.action == GO_TO and row.valid == 1:
                tr = tree_of(run, row.target)
                if tr is not None:
                    targets.append(tr)
        m = len(targets)
        if m < 2:
            continue
        counts = collections.Counter(targets)
        ents.append(entropy(counts.values(), m) / math.log2(m))
        crowds.append(sum(c * (c - 1) for c in counts.values()) / m)
    if not ents:
        return None, None, 0
    return statistics.fmean(ents), statistics.fmean(crowds), len(ents)


def grouping(run, by_tick):
    fracs = []
    r = run["radius"]
    for beans in by_tick.values():
        out = [(b.x, b.y) for b in beans.values() if b.in_city == 0]
        if not out:
            continue
        near = sum(any(j != i and max(abs(x - ox), abs(y - oy)) <= r for j, (ox, oy) in enumerate(out))
                   for i, (x, y) in enumerate(out))
        fracs.append(near / len(out))
    return (statistics.fmean(fracs) if fracs else None), len(fracs)


def analyse_run(run, label, shuffles):
    rows = []
    for day, by_tick in iter_days(run):
        row = {"label": label, "run": run["name"], "seed": run["seed"], "day": day}
        row.update(speaker_mi(run, day, by_tick, shuffles))
        row["follow_rate"], row["follow_n"] = follow_rate(run, by_tick)
        row["spread_entropy"], row["spread_crowding"], row["spread_ticks"] = spread(run, by_tick)
        row["grouping"], row["grouping_ticks"] = grouping(run, by_tick)
        rows.append(row)
    if not rows:
        fail(run["path"], "comm.csv has no rows")
    return sorted(rows, key=lambda r: r["day"])


def write_csv(path, table):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(DAILY_COLUMNS)
        for row in table:
            w.writerow("" if row[c] is None else (repr(row[c]) if isinstance(row[c], float) else row[c])
                       for c in DAILY_COLUMNS)


def label_means(table, label):
    rows = [r for r in table if r["label"] == label]
    out = {}
    for m in METRICS:
        vals = [r[m] for r in rows if r[m] is not None]
        out[m] = (statistics.fmean(vals) if vals else None, len(vals))
    return out


def summarize(args, runs_by_label, table, commits, mixed):
    labels = list(runs_by_label)
    lines = [f"commit(s): {', '.join(sorted(commits))}" + ("   (MIXED COMMITS ALLOWED)" if mixed else ""),
             f"shuffles per day: {args.shuffles}"]
    means = {}
    for label in labels:
        runs = runs_by_label[label]
        lines.append(f"{label}: {len(runs)} run(s), seeds {', '.join(str(r['seed']) for r in runs)}")
        means[label] = label_means(table, label)
        for m in METRICS:
            v, n = means[label][m]
            lines.append(f"  {m:16s} {'n/a' if v is None else f'{v:.4f}'}  (n run-days {n})")
    if len(labels) == 2:
        c, t = labels
        lines.append(f"{t} - {c}:")
        for m in METRICS:
            a, b = means[c][m][0], means[t][m][0]
            lines.append(f"  {m:16s} {'n/a' if a is None or b is None else f'{b - a:+.4f}'}")
    return "\n".join(lines) + "\n"


def plot(table, labels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(8, 11))
    panels = [("mi_excess", "MI above shuffle (bits)", "Speaker message information about the sensed tree"),
              ("follow_rate", "Follow rate", "Listeners going to a heard speaker's tree"),
              ("spread_entropy", "Normalized entropy", "Spread of target trees"),
              ("grouping", "Fraction grouped", "Beans outside the City with a neighbour in catch radius")]
    for ax, (key, ylabel, title) in zip(axes, panels):
        for label, color in zip(labels, ("tab:blue", "tab:orange")):
            by_day = collections.defaultdict(list)
            for r in table:
                if r["label"] == label and r[key] is not None:
                    by_day[r["day"]].append(r[key])
            days = sorted(by_day)
            ax.plot(days, [statistics.fmean(by_day[d]) for d in days], label=label, color=color)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[-1].set_xlabel("Day")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--control", nargs="+", required=True, metavar="DIR")
    ap.add_argument("--treatment", nargs="+", metavar="DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--control-label", default="control")
    ap.add_argument("--treatment-label", default="treatment")
    ap.add_argument("--shuffles", type=int, default=200)
    ap.add_argument("--allow-mixed-commits", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    if args.shuffles < 0:
        raise SystemExit("error: --shuffles must be >= 0")
    if args.treatment and args.control_label == args.treatment_label:
        raise SystemExit("error: control and treatment labels must differ")

    runs_by_label = {args.control_label: [load_run(p) for p in args.control]}
    if args.treatment:
        runs_by_label[args.treatment_label] = [load_run(p) for p in args.treatment]
    runs = [r for rs in runs_by_label.values() for r in rs]

    commits = {r["sha"] for r in runs}
    dirty = [r["path"] for r in runs if r["dirty"]]
    mixed = len(commits) > 1 or bool(dirty)
    if mixed:
        msg = f"runs span commits {sorted(commits)}" + (f" and dirty trees in {dirty}" if dirty else "")
        if not args.allow_mixed_commits:
            raise SystemExit(f"error: {msg}; results are not comparable (--allow-mixed-commits to override)")
        print(f"warning: {msg}", file=sys.stderr)

    table = []
    for label, rs in runs_by_label.items():
        for run in rs:
            table += analyse_run(run, label, args.shuffles)

    os.makedirs(args.out, exist_ok=True)
    write_csv(os.path.join(args.out, "daily.csv"), table)
    text = summarize(args, runs_by_label, table, commits, mixed)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text, end="")
    if not args.no_plot:
        plot(table, list(runs_by_label), os.path.join(args.out, "comm.png"))


if __name__ == "__main__":
    main()
