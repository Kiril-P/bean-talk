"""Check canonical parity and independently reload a nonzero-night checkpoint from disk."""
import csv
import gzip
import subprocess
import sys
from pathlib import Path

def read(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as fp:
        return list(csv.DictReader(fp))

def main():
    case, check = map(Path, sys.argv[1:])
    check.mkdir(exist_ok=False)
    args = ["777", "2", "4", "1", "instinct.steps=150"]
    entry = next(r for r in read(case/"checkpoints.csv") if r["copies"] == "16" and r["nights"] == "2")
    replay = check / "replay"
    subprocess.run(["build/natural_study", "replay", case/entry["filename"], replay, *args], check=True)
    for src, name in [("evaluations.csv","evaluations.csv"),("events.csv.gz","events.csv")]:
        expected = [r for r in read(case/src) if r["copies"] == "16" and r["nights"] == "2"]
        if read(replay/name) != expected:
            raise RuntimeError(f"checkpoint failed to reproduce {name}")
    stock = check/"stock"
    subprocess.run(["build/bean_talk", "--config", "data/default.ini", "--out", stock,
                    "--set","run.seed=777","--set","run.days=2","--set","instinct.steps=150",
                    "--set","balance.trees_per_predator=12","--set","output.checksum_every_day=true"], check=True)
    original = read(next(stock.glob("*/days.csv")))
    actual = [r for r in read(case/"days.csv") if r["copies"] == "1"]
    keys = "day beans_start caught fruit_picked fruit_delivered fed starved births beans_end weights_hash".split()
    if [[r[k] for k in keys] for r in original] != [[r[k] for k in keys] for r in actual]:
        raise RuntimeError("one-copy arm differs from stock simulator")
    print("PASS exact saved-checkpoint replay and stock one-copy daily outcomes and weights")
if __name__ == "__main__":
    main()
