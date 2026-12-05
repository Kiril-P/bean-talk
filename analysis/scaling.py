"""Speedup and efficiency from scaling runs (slurm/50_omp_scaling, 51_mpi_scaling).

Each run folder has run.json (ranks, threads, instinct seconds, final hash) and
timings.csv (seconds per day and phase, the slowest rank's). Phases are grouped as
    instinct  the starting beans' imitation (training of every starting bean)
    day       sense + decide + move + allgather + resolve + predators + io
    night     rank_feed + train + births
and each group's speedup is against the run with the fewest cores.

    python analysis/scaling.py <run folders> --out <dir> [--title "..."]
writes <dir>/scaling.csv and <dir>/scaling.png and prints a table. It also checks that
every run ended with the same weights hash (the determinism requirement).
"""
import argparse
import csv
import json
import os
import sys

DAY = ["sense", "decide", "move", "allgather", "resolve", "predators", "io"]
NIGHT = ["rank_feed", "train", "births"]


def bean_ticks(folder, info):
    """Bean-ticks simulated: sum over days of (beans at the start of the day) x ticks per day."""
    ticks = int(info.get("config", {}).get("time.ticks_per_day", 0))
    total = 0
    with open(os.path.join(folder, "days.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total += int(row["beans_start"]) * ticks
    return total


def instinct_work(folder, info):
    """Imitation work: starting beans x imitation steps x ticks per day."""
    cfg = info.get("config", {})
    if int(cfg.get("instinct.days", 0)) == 0:
        return 0
    with open(os.path.join(folder, "days.csv"), encoding="utf-8") as f:
        first = next(csv.DictReader(f))
    return int(first["beans_start"]) * int(cfg.get("instinct.steps", 0)) * int(cfg.get("time.ticks_per_day", 0))


def load(folder):
    with open(os.path.join(folder, "run.json"), encoding="utf-8") as f:
        info = json.load(f)
    phases = {}
    with open(os.path.join(folder, "timings.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            phases[row["phase"]] = phases.get(row["phase"], 0.0) + float(row["seconds"])
    ranks, threads = int(info.get("ranks", 1)), int(info.get("threads", 1))
    day = sum(phases.get(p, 0.0) for p in DAY)
    night = sum(phases.get(p, 0.0) for p in NIGHT)
    inst = float(info.get("instinct", {}).get("seconds", 0.0))
    return {
        "run": os.path.basename(folder.rstrip("/\\")),
        "ranks": ranks,
        "threads": threads,
        "cores": ranks * threads,
        "hosts": len(set(info.get("hosts", []))) or 1,
        "instinct": inst,
        "day": day,
        "night": night,
        "total": inst + day + night,
        "phases": phases,
        "hash": info.get("final_weights_hash", ""),
        "bean_ticks": bean_ticks(folder, info),
        "instinct_work": instinct_work(folder, info),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Strong scaling")
    ap.add_argument("--weak", action="store_true",
                    help="weak scaling: the world grows with the cores; report time per bean-tick")
    a = ap.parse_args()
    if a.weak:
        return weak(a)
    runs = sorted((load(f) for f in a.folders), key=lambda r: (r["cores"], -r["ranks"]))
    base = runs[0]
    os.makedirs(a.out, exist_ok=True)
    hashes = {r["hash"] for r in runs}
    rows = []
    print(f"{'run':40s} {'ranks':>5s} {'thr':>4s} {'cores':>5s} {'nodes':>5s} "
          f"{'instinct':>9s} {'day':>8s} {'night':>8s} {'total':>8s} {'speedup':>8s} {'eff':>6s}")
    for r in runs:
        s = {k: base[k] / r[k] if r[k] > 0 else float("nan") for k in ("instinct", "day", "night", "total")}
        eff = s["total"] / (r["cores"] / base["cores"])
        rows.append(dict(run=r["run"], ranks=r["ranks"], threads=r["threads"], cores=r["cores"],
                         nodes=r["hosts"], instinct_s=round(r["instinct"], 2), day_s=round(r["day"], 2),
                         night_s=round(r["night"], 2), total_s=round(r["total"], 2),
                         speedup_instinct=round(s["instinct"], 2), speedup_day=round(s["day"], 2),
                         speedup_night=round(s["night"], 2), speedup_total=round(s["total"], 2),
                         efficiency=round(eff, 3), allgather_s=round(r["phases"].get("allgather", 0.0), 3),
                         hash=r["hash"]))
        print(f"{r['run'][:40]:40s} {r['ranks']:5d} {r['threads']:4d} {r['cores']:5d} {r['hosts']:5d} "
              f"{r['instinct']:9.1f} {r['day']:8.1f} {r['night']:8.1f} {r['total']:8.1f} "
              f"{s['total']:8.2f} {eff:6.2f}")
    with open(os.path.join(a.out, "scaling.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("weights hash identical across runs:" , "yes" if len(hashes) == 1 else f"NO ({len(hashes)} different)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return 0
    cores = [r["cores"] for r in runs]
    rel = [c / base["cores"] for c in cores]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for key, label in (("total", "whole run"), ("instinct", "instinct (training)"),
                       ("night", "nights (training)"), ("day", "days (sense, decide, move)")):
        if base[key] < 1.0:
            continue
        ax[0].plot(cores, [base[key] / r[key] * base["cores"] for r in runs], marker="o", label=label)
    ax[0].plot(cores, cores, "k--", lw=0.8, label="ideal")
    ax[0].set_xscale("log", base=2)
    ax[0].set_yscale("log", base=2)
    ax[0].set_xlabel("CPUs (hardware threads)")
    ax[0].set_ylabel(f"speedup x {base['cores']} (time on {base['cores']} CPU{'s' if base['cores'] > 1 else ''} / time)")
    ax[0].legend(fontsize=8)
    ax[0].set_title(a.title)
    ax[1].plot(cores, [base["total"] / r["total"] / x for r, x in zip(runs, rel)], marker="o")
    ax[1].set_xscale("log", base=2)
    ax[1].set_ylim(0, 1.1)
    ax[1].set_xlabel("CPUs (hardware threads)")
    ax[1].set_ylabel("parallel efficiency (whole run)")
    ax[1].set_title("Efficiency")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "scaling.png"), dpi=130)
    return 0


def weak(a):
    runs = sorted((load(f) for f in a.folders), key=lambda r: r["cores"])
    os.makedirs(a.out, exist_ok=True)
    base = runs[0]

    def day_cost(r):  # CPU-seconds per bean-tick of the day phases
        return r["day"] * r["cores"] / max(r["bean_ticks"], 1)

    def inst_cost(r):  # CPU-seconds per bean x imitation step x tick of the instinct
        return r["instinct"] * r["cores"] / max(r["instinct_work"], 1)

    rows = []
    print(f"{'run':24s} {'CPUs':>5s} {'nodes':>5s} {'instinct s':>10s} {'day s':>8s} "
          f"{'inst us/unit':>12s} {'eff':>5s} {'day us/bean-tick':>16s} {'eff':>5s}")
    for r in runs:
        ei, ed = inst_cost(base) / inst_cost(r), day_cost(base) / day_cost(r)
        rows.append(dict(run=r["run"], cpus=r["cores"], ranks=r["ranks"], threads=r["threads"],
                         nodes=r["hosts"], bean_ticks=r["bean_ticks"], instinct_work=r["instinct_work"],
                         instinct_s=round(r["instinct"], 2), day_s=round(r["day"], 3),
                         instinct_cpu_us_per_unit=round(inst_cost(r) * 1e6, 3), instinct_weak_eff=round(ei, 3),
                         day_cpu_us_per_bean_tick=round(day_cost(r) * 1e6, 2), day_weak_eff=round(ed, 3)))
        print(f"{r['run'][:24]:24s} {r['cores']:5d} {r['hosts']:5d} {r['instinct']:10.1f} {r['day']:8.2f} "
              f"{inst_cost(r) * 1e6:12.2f} {ei:5.2f} {day_cost(r) * 1e6:16.1f} {ed:5.2f}")
    with open(os.path.join(a.out, "weak_scaling.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return 0
    fig, ax = plt.subplots(figsize=(5, 4))
    xs = [r["cores"] for r in runs]
    ax.plot(xs, [inst_cost(base) / inst_cost(r) for r in runs], marker="o", label="instinct (training)")
    ax.plot(xs, [day_cost(base) / day_cost(r) for r in runs], marker="s", label="day phases")
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 1.2)
    ax.set_xlabel("CPUs (= world.scale)")
    ax.set_ylabel("weak efficiency (CPU-time per unit of work)")
    ax.legend(fontsize=8)
    ax.set_title(a.title)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "weak_scaling.png"), dpi=130)
    return 0


if __name__ == "__main__":
    sys.exit(main())
