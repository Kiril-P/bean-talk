"""MPI strong-scaling figure for the report (section 5.2).

Reads the scaling tables of jobs 42611 (one node, and 2 nodes before the network fix)
and 42883 (2 nodes after the fix) and plots training and day-phase speedup and
efficiency against 1 rank x 16 threads, for ranks x 16 threads and ranks x 64 threads.

    python3 analysis/mpi_figure.py [--out results/scaling/mpi-fix-42883/strong.png]
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TABLES = {
    "train": ["results/scaling/mpi-42611/train/scaling.csv",
              "results/scaling/mpi-fix-42883/train/scaling.csv"],
    "day": ["results/scaling/mpi-42611/day/scaling.csv",
            "results/scaling/mpi-fix-42883/day/scaling.csv"],
}
SECONDS = {"train": "instinct_s", "day": "day_s"}
TITLE = {"train": "Training (instinct), scale 64", "day": "Day phases, scale 256"}


def load(kind):
    rows = {}
    for path in TABLES[kind]:
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows[row["run"]] = row
    return list(rows.values())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/scaling/mpi-fix-42883/strong.png")
    args = p.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, kind in zip(axes, ["train", "day"]):
        rows = load(kind)
        base = next(r for r in rows if r["ranks"] == "1" and r["threads"] == "16")
        t0 = float(base[SECONDS[kind]])

        def point(r):
            cpus = int(r["cores"])
            s = t0 / float(r[SECONDS[kind]])
            return cpus, s, s / (cpus / 16)

        fixed = [r for r in rows if not (r["run"].startswith("mpi-") and r["nodes"] == "2")]
        before = [r for r in rows if r["run"].startswith("mpi-") and r["nodes"] == "2"]
        t16 = sorted((point(r) for r in fixed if r["threads"] == "16"), key=lambda x: x[0])
        t64 = sorted((point(r) for r in fixed if r["threads"] == "64"), key=lambda x: x[0])

        ax.plot([16, 128], [1, 8], "k--", lw=0.8, label="ideal")
        ax.plot([x[0] for x in t16], [x[1] for x in t16], "o-", label="ranks × 16 threads")
        ax.plot([x[0] for x in t64], [x[1] for x in t64], "s-", label="ranks × 64 threads")
        for r in before:
            c, s, _ = point(r)
            ax.plot(c, s, "x", color="C3", ms=8, label="8 × 16, before network fix")
        ax.axvline(64, color="0.8", lw=0.8)
        ax.text(66, 0.17, "2 nodes →", fontsize=7, color="0.4")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xticks([16, 32, 64, 128], ["16", "32", "64", "128"])
        ax.set_yticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
        ax.set_ylim(0.15, 10)
        ax.set_xlabel("CPUs (hardware threads)")
        ax.set_title(TITLE[kind], fontsize=10)
    axes[0].set_ylabel("speedup vs 1 × 16")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
