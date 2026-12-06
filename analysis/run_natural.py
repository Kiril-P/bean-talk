"""Run and verify one map, or measure the four/eight-worker choice on the same morning."""
import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def run(command):
    print("+", *command, flush=True)
    subprocess.run(command, check=True)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_value(s):
    try:
        return json.loads(s)
    except ValueError:
        return s


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("map", "benchmark"))
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("nights", type=int)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--set", dest="overrides", action="append", default=[])
    args = p.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cache = root / ".initial"
    cache.mkdir(exist_ok=True)
    binary = Path("build/natural_study").resolve()
    short, dirty = subprocess.check_output([binary, "version"], text=True).split()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if dirty != "clean" or not revision.startswith(short):
        raise RuntimeError("binary must be built from the clean, checked-out study revision")
    key = hashlib.sha256(json.dumps([revision, args.nights, args.overrides]).encode()).hexdigest()[:16]
    initial = cache / f"{args.seed}-{key}.bin"
    def native(mode, dest, workers=args.workers):
        run([str(binary), mode, str(initial), str(dest), str(args.seed), str(args.nights),
             str(workers), str(args.trials), *args.overrides])
    def validate(path):
        run([sys.executable, "analysis/check_natural.py", "map", str(path),
             "--expected-map", str(args.seed), "--expected-nights", str(args.nights),
             "--expected-trials", str(args.trials), "--expected-revision", revision])
    with (cache / f"{args.seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = root / f"map-{args.seed}"
        if args.mode == "map" and target.exists():
            validate(target)
            return
        if not initial.exists():
            native("init", initial)
        if args.mode == "benchmark":
            # Alternate order in the second repetition to reduce warm-cache bias.
            timings = {4: [], 8: []}
            comparison = []
            for rep, workers in enumerate((4, 8, 8, 4)):
                dest = cache / f"timing-{args.seed}-{workers}-{rep}.csv"
                native("benchmark", dest, workers)
                row, = read_rows(dest)
                comparison.append((row['weights_hash'], row['beans'], row['nights']))
                timings[workers].append(float(row['seconds']))
            if len(set(comparison)) != 1 or min(min(x) for x in timings.values()) <= 0:
                raise RuntimeError("benchmark workers disagree or timings invalid")
            choice = min(timings, key=lambda k: sum(timings[k]))
            dest = root / "worker-benchmark.json"
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps(dict(workers=choice, seconds=timings, comparison=comparison,
                                      revision=revision, host=socket.gethostname()), indent=2)+"\n")
            temp.replace(dest)
            return
        # Only complete maps become visible to the reducer. A failed attempt remains inspectable.
        attempts = root / ".attempts"
        attempts.mkdir(exist_ok=True)
        dest = Path(tempfile.mkdtemp(prefix=f"map-{args.seed}-", dir=attempts))
        start = timestamp()
        native("train", dest)
        now = timestamp()
        events = dest / "events.csv"
        with events.open("rb") as src, gzip.open(dest / "events.csv.gz", "wb", compresslevel=4) as out:
            shutil.copyfileobj(src, out)
        events.unlink()
        params = dict(line.split(" = ", 1) for line in (dest/"resolved.txt").read_text().splitlines())
        checkpoint_rows = read_rows(dest / "checkpoints.csv")
        manifest = dict(format_version=1, map=args.seed, copies=[1,4,16], nights=args.nights,
                        checkpoints=sorted({0, args.nights} | {x for x in [10,30] if x<args.nights}),
                        initial_weights_hash=checkpoint_rows[0]["weights_hash"],
                        trials=args.trials, training_workers=args.workers, revision=revision,
                        binary_sha256=digest(binary), host=socket.gethostname(),
                        job=os.getenv("SLURM_JOB_ID","local"), started=start, finished=now,
                        config={k:json_value(v) for k,v in params.items()}, overrides=args.overrides)
        (dest/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        files = sorted(f for f in dest.rglob("*") if f.is_file())
        with (dest/"checksums.sha256").open("w") as out:
            for f in files:
                out.write(f"{digest(f)}  {f.relative_to(dest)}\n")
        validate(dest)
        dest.rename(target)


if __name__ == "__main__":
    main()
