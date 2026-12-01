"""Rebuild one ecology from scratch and verify the archived trajectory and training against it."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from itertools import zip_longest
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
TIMINGS = {"rollout_seconds", "training_seconds"}
STOCK_FIELDS = ("day", "beans_start", "caught", "fruit_picked", "fruit_delivered",
                "fruit_lost_day_end", "fed", "starved", "births", "beans_end", "weights_hash")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def open_payload(path, mode):
    return gzip.open(path, mode) if path.suffix == ".gz" else path.open(mode)


def same_payload(a, b):
    """Compare every uncompressed byte; gzip timestamps are packaging metadata."""
    with open_payload(a, "rb") as left, open_payload(b, "rb") as right:
        offset = 0
        while True:
            x, y = left.read(1 << 20), right.read(1 << 20)
            require(x == y, f"{a} differs from {b} in block starting at byte {offset}")
            if not x:
                return
            offset += len(x)


def read_rows(path):
    with open_payload(path, "rt") as fp:
        return list(csv.DictReader(fp))


def same_rows(archive, replay, *, columns=None, exclude=(), night=None):
    """Also compare headers for checkpoint evaluations that had zero encounter rows."""
    with open_payload(archive, "rt") as a, open_payload(replay, "rt") as b:
        left, right = csv.DictReader(a), csv.DictReader(b)
        if columns is None:
            require(left.fieldnames == right.fieldnames, f"CSV header differs for {archive}")
            columns = [k for k in left.fieldnames if k not in exclude]
        require(set(columns) <= set(left.fieldnames) & set(right.fieldnames), f"missing fields in {archive} or {replay}")
        expected = (row for row in left if night is None or row["nights"] == night)
        for i, (x, y) in enumerate(zip_longest(expected, right), start=1):
            require(x is not None and y is not None, f"row count differs at row {i} for {archive} and {replay}")
            for key in columns:
                require(x[key] == y[key], f"{archive} vs {replay} at row {i}, {key}: {x[key]} != {y[key]}")


def initial_hash(case):
    entries = [r for r in read_rows(case / "checkpoints.csv") if r["nights"] == "0" and r["copies"] == "1"]
    require(len(entries) == 1, f"expected one initial checkpoint in {case}")
    return entries[0]["weights_hash"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapdir", type=Path, help="published map-SEED/uniform or map-SEED/uneven")
    parser.add_argument("outdir", type=Path, help="fresh directory on the same filesystem as its rerun")
    a = parser.parse_args()
    case, out = a.mapdir.resolve(), a.outdir.resolve()
    meta = json.loads((case / "manifest.json").read_text())
    ecology = meta["ecology"]
    require(case.name == ecology and ecology in ("uniform", "uneven"), "unexpected ecology directory")
    binary = ROOT / "build/natural_study"
    require(hashlib.sha256(binary.read_bytes()).hexdigest() == meta["binary_sha256"],
            "the replay binary differs from the archived executable")
    other = case.parent / ("uneven" if ecology == "uniform" else "uniform")
    h = initial_hash(case)
    require(h == meta["initial_weights_hash"] == initial_hash(other), "ecologies started with different bean weights")
    args = [str(meta[k]) for k in ("map", "nights", "training_workers", "trials")] + meta["overrides"]
    require(f"world.fruit_distribution={ecology}" in meta["overrides"], "missing recorded fruit distribution")
    env = dict(os.environ, ATEN_CPU_CAPABILITY="default", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")

    def native(mode, checkpoint, dest):
        subprocess.run([binary, mode, checkpoint, dest, *args], cwd=ROOT, env=env, check=True)

    out.mkdir(parents=True, exist_ok=False)
    initial, trained = out / "independent-initial.bin", out / "trained"
    native("init", initial, initial)
    same_payload(initial, case / "checkpoints/day-0-copies-1.bin")
    native("train-long", initial, trained)
    same_payload(case / "trajectory.bin.gz", trained / "trajectory.bin.gz")
    for filename in ("resolved.txt", "arms.csv", "checkpoints.csv", "evaluations.csv"):
        same_payload(case / filename, trained / filename)
    same_payload(case / "events.csv.gz", trained / "events.csv")
    same_rows(case / "days.csv", trained / "days.csv", exclude=TIMINGS)

    index = read_rows(case / "checkpoints.csv")
    require(any(int(r["nights"]) > 0 for r in index), "this gate needs a trained checkpoint")
    filenames = set()
    for entry in index:
        night = entry["nights"]
        filename = f"checkpoints/day-{int(night)}-copies-1.bin"
        require(entry["copies"] == "1" and entry["filename"] == filename and filename not in filenames,
                f"unexpected checkpoint index entry {entry}")
        filenames.add(filename)
        same_payload(case / filename, trained / filename)
        # Reload archived checkpoints in another process to reproduce every frozen evaluation.
        restored = out / f"frozen-night-{night}"
        native("replay", case / filename, restored)
        same_rows(case / "evaluations.csv", restored / "evaluations.csv", night=night)
        same_rows(case / "events.csv.gz", restored / "events.csv", night=night)
    for root in (case, trained):
        require({f.relative_to(root).as_posix() for f in (root / "checkpoints").iterdir()} == filenames,
                f"checkpoint directory and index disagree in {root}")

    stock = out / "stock"
    overrides = [*meta["overrides"], f"run.seed={meta['map']}", f"run.days={meta['nights']}",
                 "balance.trees_per_predator=12", "output.checksum_every_day=true"]
    command = [ROOT / "build/bean_talk", "--config", "data/default.ini", "--out", stock]
    for item in overrides:
        command.extend(["--set", item])
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    (stock_days,) = stock.glob("*/days.csv")
    same_rows(case / "days.csv", stock_days, columns=STOCK_FIELDS)
    print(f"PASS {ecology} map {meta['map']}: shared initial weights {h}, fresh initialization, full training "
          f"trajectory, daily outcomes, stock parity, {len(index)} exact checkpoint binaries and frozen evaluations")


if __name__ == "__main__":
    main()
