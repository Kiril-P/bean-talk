"""Estimate full study storage from compressed outputs of the two validated gate colonies."""
import argparse
import csv
import json
import shutil
from pathlib import Path


def project(case, maps=30, nights=300, checkpoints=6, trials=10, arms=("uniform", "uneven")):
    projections = {}
    for ecology in arms:
        root = case / ecology
        manifest = json.loads((root / "manifest.json").read_text())
        config = manifest["config"]
        maximum = int(config["derived.max_beans"])
        with (root / "days.csv").open() as stream:
            days = list(csv.DictReader(stream))
        # Morning survivors at dusk (before feeding) acted at every tick; this
        # lower denominator overestimates bytes per full-lived bean in the sample.
        observed = sum(int(r["beans_start"]) - int(r["caught"]) for r in days)
        if observed <= 0:
            raise ValueError(f"{ecology}: too few observations to size the archive")
        traced = (root / "trajectory.bin.gz").stat().st_size
        training = traced / observed * maximum * nights
        rows = list((root / "checkpoints").glob("*.bin"))
        initial = next(f for f in rows if f.name.startswith("day-0-"))
        policies = initial.stat().st_size * maximum / int(config["beans.start_count"]) * checkpoints
        tests = sum((root / name).stat().st_size for name in ("evaluations.csv","events.csv.gz"))
        tests *= checkpoints / len(rows) * trials / manifest["trials"]
        projections[ecology] = round(maps * (training + policies + tests))
    return projections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--timing-study", action="store_true", help="size nightly and midday archives")
    args = parser.parse_args()
    arms = ("nightly", "midday") if args.timing_study else ("uniform", "uneven")
    estimates = project(args.case, arms=arms)
    required = 2 * sum(estimates.values())
    free = shutil.disk_usage(args.root).free
    record = dict(projected_bytes=estimates, required_bytes_with_margin=required,
                  filesystem_free_bytes=free, sample=str(args.case))
    (args.root / "storage-estimate.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record, flush=True)
    if required > free:
        raise SystemExit("Full-occupancy estimate with 2x margin exceeds visible filesystem space")


if __name__ == "__main__":
    main()
