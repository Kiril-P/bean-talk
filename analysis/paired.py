"""Paired outcome comparison of two experiment conditions over matched seeds.

Reads run folders (days.csv + run.json, docs/IMPLEMENTATION.md section 21) of a
control group and a treatment group, pairs them by seed, and writes daily outcome
metrics (docs/PROJECT.md section 5, "Outcome"): survival, population against the
ceiling, and food delivered per bean.

Why the metrics are defined this way:
- A colony that goes extinct stays in survival and population (as 0 beans) on
  every later day, so extinction counts against its condition instead of vanishing.
- Fruit per bean is only defined while a colony lives, so it is compared within
  pairs where BOTH runs are alive that day. Averaging each group over its own
  survivors would reward the condition that loses its weak colonies.
- Runs must share the commit, run.days and ceiling, and differ in the same config
  keys for every pair, so the difference is the declared experiment setting and
  nothing else. Any problem aborts with a message; nothing is skipped silently.

    python3 analysis/paired.py --control results/runs/frozen-s* --treatment results/runs/train-s* \\
        --out results/paired-train --control-label frozen --treatment-label train
"""

import argparse
import csv
import json
import os
import statistics
import sys

COLUMNS = ("day", "beans_start", "fruit_delivered", "beans_end")
IGNORED_KEYS = ("run.name", "run.seed")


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
        with open(os.path.join(path, "days.csv"), newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                fail(path, f"days.csv lacks columns {missing}")
            rows = [{c: int(r[c]) for c in COLUMNS} for r in reader]
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as e:
        fail(path, f"cannot read run files: {e}")
    cfg = need(path, meta, "config", dict, "config")
    run = {
        "path": path,
        "sha": need(path, meta, "git_sha", str, "git_sha"),
        "dirty": need(path, meta, "git_dirty", bool, "git_dirty"),
        "days_run": need(path, meta, "days_run", int, "days_run"),
        "seed": need(path, cfg, "run.seed", int, "config run.seed"),
        "days": need(path, cfg, "run.days", int, "config run.days"),
        "max_beans": need(path, cfg, "derived.max_beans", (int, float), "config derived.max_beans"),
        "config": cfg,
        "rows": rows,
    }
    extinct = meta.get("extinct_on_day")
    if extinct is not None and (not isinstance(extinct, int) or isinstance(extinct, bool)):
        fail(path, "extinct_on_day is neither null nor an integer")
    if [r["day"] for r in rows] != list(range(len(rows))):
        fail(path, "days.csv days are not 0,1,2,... consecutive")
    if len(rows) != run["days_run"]:
        fail(path, f"days.csv has {len(rows)} rows but run.json days_run is {run['days_run']}")
    if extinct is None:
        if run["days_run"] != run["days"]:
            fail(path, f"truncated: ran {run['days_run']} of {run['days']} days and not extinct")
    elif not rows or rows[-1]["day"] != extinct or rows[-1]["beans_end"] != 0:
        fail(path, f"extinct_on_day={extinct} does not match the last row (needs beans_end=0)")
    return run


def pair_up(control, treatment):
    groups = []
    for name, runs in (("control", control), ("treatment", treatment)):
        by_seed = {}
        for r in runs:
            if r["seed"] in by_seed:
                fail(r["path"], f"duplicate seed {r['seed']} in {name} (also {by_seed[r['seed']]['path']})")
            by_seed[r["seed"]] = r
        groups.append(by_seed)
    c, t = groups
    for seed in sorted(set(c) ^ set(t)):
        r = c.get(seed) or t[seed]
        fail(r["path"], f"seed {seed} has no partner in the other group")
    return [(c[s], t[s]) for s in sorted(c)]


def config_diff(c, t):
    gone = object()
    keys = set(c["config"]) | set(t["config"])
    out = {}
    for k in sorted(keys):
        if k in IGNORED_KEYS or k.startswith("output."):
            continue
        a, b = c["config"].get(k, gone), t["config"].get(k, gone)
        if a != b:
            out[k] = (None if a is gone else a, None if b is gone else b)
    return out


def daily(pairs, cl, tl, days, max_beans):
    def at(run, d):
        return run["rows"][d] if d < len(run["rows"]) else None  # past extinction: dead

    table = []
    for d in range(days):
        row = {"day": d}
        for label, idx in ((cl, 0), (tl, 1)):
            ends = [(at(p[idx], d) or {"beans_end": 0})["beans_end"] for p in pairs]
            row[f"survival_{label}"] = sum(e > 0 for e in ends) / len(ends)
            row[f"beans_{label}"] = sum(ends) / len(ends)
            row[f"ceiling_frac_{label}"] = row[f"beans_{label}"] / max_beans
        both = []
        for c, t in pairs:
            rc, rt = at(c, d), at(t, d)
            if rc and rt and rc["beans_start"] > 0 and rt["beans_start"] > 0:
                both.append((rc["fruit_delivered"] / rc["beans_start"],
                             rt["fruit_delivered"] / rt["beans_start"]))
        n = len(both)
        diffs = [b - a for a, b in both]
        row[f"fruit_per_bean_{cl}"] = statistics.fmean(a for a, _ in both) if n else None
        row[f"fruit_per_bean_{tl}"] = statistics.fmean(b for _, b in both) if n else None
        row["fruit_diff_mean"] = statistics.fmean(diffs) if n else None
        row["fruit_diff_sd"] = statistics.stdev(diffs) if n > 1 else None
        row["pairs_both_alive"] = n
        table.append(row)
    return table


def write_csv(path, table):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(table[0].keys())
        for row in table:
            w.writerow("" if v is None else (repr(v) if isinstance(v, float) else v) for v in row.values())


def summarize(pairs, args, table, diff, commits, mixed):
    cl, tl = args.control_label, args.treatment_label
    last = table[-1]
    tail = [r for r in table[-min(10, len(table)):] if r["pairs_both_alive"] > 0]
    lines = [f"control: {cl}   treatment: {tl}",
             f"pairs: {len(pairs)}   seeds: {', '.join(str(c['seed']) for c, _ in pairs)}",
             f"days: {len(table)}",
             f"commit(s): {', '.join(sorted(commits))}" + ("   (MIXED COMMITS ALLOWED)" if mixed else ""),
             "config difference (declared experiment setting), control -> treatment:"]
    lines += [f"  {k}: {json.dumps(a)} -> {json.dumps(b)}" for k, (a, b) in diff.items()] or ["  (none)"]
    lines.append(f"final-day survival: {cl} {last[f'survival_{cl}']:.3f}, {tl} {last[f'survival_{tl}']:.3f}")
    if tail:
        mean = statistics.fmean(r["fruit_diff_mean"] for r in tail)
        ns = [r["pairs_both_alive"] for r in tail]
        lines.append(f"mean fruit_diff ({tl} - {cl}) over the last {len(tail)} day(s) with both alive: "
                     f"{mean:.4f}  (pairs per day: {min(ns)} to {max(ns)})")
    else:
        lines.append("mean fruit_diff over the last days: n/a (no day with both runs alive)")
    return "\n".join(lines) + "\n"


def plot(table, cl, tl, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    days = [r["day"] for r in table]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 9))
    panels = [("survival", "Fraction of runs alive", "Survival"),
              ("fruit_per_bean", "Fruit delivered per bean", "Food per bean (only days when both runs in a pair are alive)"),
              ("ceiling_frac", "Beans / ceiling", "Population against the ceiling")]
    for ax, (key, ylabel, title) in zip(axes, panels):
        for label, color in ((cl, "tab:blue"), (tl, "tab:orange")):
            ys = [r[f"{key}_{label}"] for r in table]
            ax.plot(days, [float("nan") if y is None else y for y in ys], label=label, color=color)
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
    ap.add_argument("--treatment", nargs="+", required=True, metavar="DIR")
    ap.add_argument("--out", required=True)
    ap.add_argument("--control-label", default="control")
    ap.add_argument("--treatment-label", default="treatment")
    ap.add_argument("--allow-mixed-commits", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    if args.control_label == args.treatment_label:
        raise SystemExit("error: control and treatment labels must differ")

    control = [load_run(p) for p in args.control]
    treatment = [load_run(p) for p in args.treatment]
    pairs = pair_up(control, treatment)
    runs = control + treatment

    for key in ("days", "max_beans"):
        if len({r[key] for r in runs}) != 1:
            fail(", ".join(r["path"] for r in runs), f"runs disagree on {key}: {sorted({r[key] for r in runs})}")

    commits = {r["sha"] for r in runs}
    dirty = [r["path"] for r in runs if r["dirty"]]
    mixed = len(commits) > 1 or bool(dirty)
    if mixed:
        msg = f"runs span commits {sorted(commits)}" + (f" and dirty trees in {dirty}" if dirty else "")
        if not args.allow_mixed_commits:
            raise SystemExit(f"error: {msg}; results are not comparable (--allow-mixed-commits to override)")
        print(f"warning: {msg}", file=sys.stderr)

    diffs = [config_diff(c, t) for c, t in pairs]
    for (c, t), d in zip(pairs, diffs):
        if d != diffs[0]:
            fail(f"{c['path']} vs {t['path']}", f"config difference {d} differs from the first pair's {diffs[0]}")
    if not diffs[0]:
        print("warning: control and treatment configs are identical (no experiment setting differs)", file=sys.stderr)

    table = daily(pairs, args.control_label, args.treatment_label, runs[0]["days"], runs[0]["max_beans"])
    os.makedirs(args.out, exist_ok=True)
    write_csv(os.path.join(args.out, "daily.csv"), table)
    text = summarize(pairs, args, table, diffs[0], commits, mixed)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text, end="")
    if not args.no_plot:
        plot(table, args.control_label, args.treatment_label, os.path.join(args.out, "outcomes.png"))


if __name__ == "__main__":
    main()
