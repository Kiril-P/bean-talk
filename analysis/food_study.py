"""Run and validate paired predator-free foraging colonies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import tempfile
import time

from check_natural import (CHANNELS, CHECKPOINT_PREFIX, bootstrap, check_digests,
                           check_evaluations, check_training, csv_rows, digest, eval_key,
                           integer, require, resolved_config)
from read_trajectory import _frames

PILOT_NIGHTS = 100
FULL_NIGHTS = 2000
STAGES = {"smoke": (796, 1, 3, 2), "pilot": (901, 8, PILOT_NIGHTS, 10),
          "full": (1001, 30, FULL_NIGHTS, 10)}
ARMS = {"intact": "food-train", "muted": "food-muted"}
STOCK = 64
TICKS = 20
TRACE_TICK = struct.Struct("<3iQ")
TRACE_FOOTER = struct.Struct("<3Q")


def archive_counts(path):
    days = ticks = decisions = 0
    with gzip.open(path, "rb") as stream:
        for tag, payload in _frames(stream):
            if tag == b"T":
                day, tick, alive, _ = payload.unpack(TRACE_TICK)
                require((day, tick) == divmod(ticks, TICKS) and 1 <= alive <= STOCK,
                        "trajectory tick sequence or population mismatch")
                ticks += 1
                decisions += alive
            elif tag == b"D":
                days += 1
            elif tag == b"E":
                require(payload.unpack(TRACE_FOOTER) == (days, ticks, decisions),
                        "trajectory footer mismatch")
                payload.finish()
    return days, ticks, decisions


def validate_arm(path, stage, seed, arm, binary_hash, sealed=False):
    _, _, nights, trials = STAGES[stage]
    info = json.loads((path / "manifest.json").read_text())
    require((info["map"], info["nights"], info["trials"], info["training_channel"],
             info["binary_sha256"]) == (seed, nights, trials, arm, binary_hash), "manifest mismatch")
    config, config_hash = resolved_config(path / "resolved.txt")
    require(info["config"] == config, "configuration differs from manifest")
    checks = {"world.width": 48, "world.tree_count": 16, "world.fruit_per_tree": 4,
              "world.fruit_distribution": "uneven", "beans.start_count": 19,
              "derived.max_beans": STOCK, "time.ticks_per_day": TICKS,
              "predators.start_count": 0, "comm.message_bits": 8, "ppo.epochs": 4}
    require(all(config[k] == v for k, v in checks.items()), "incorrect study parameters")
    active, outcomes, checkpoints = check_training(path, info, config_hash)
    days = list(csv_rows(path / "days.csv", ["caught", "beans_start", "fruit_picked", "fruit_delivered"]))
    require(all(int(r["caught"]) == 0 and 0 <= int(r["fruit_picked"]) <= STOCK for r in days),
            "impossible predator or fruit outcome")
    channels = CHANNELS if arm == "intact" else ("mute",)
    event_path = path / "events.csv.gz"
    evaluations = check_evaluations(path, event_path, info, active, channels)
    opportunities = {}
    exposure_channel = "intact" if arm == "intact" else "mute"
    for row in csv_rows(path / "food-opportunities.csv", CHECKPOINT_PREFIX + ["opportunities"]):
        key = (*eval_key(row, info, active), exposure_channel)
        count = integer(row["opportunities"], "opportunities")
        require(key not in opportunities and count <= evaluations[key]["listening_decisions"],
                "invalid food opportunities")
        opportunities[key] = count
    require(opportunities.keys() == {key for key in evaluations if key[-1] == exposure_channel},
            "missing food opportunity rows")
    require(all(v["caught"] == 0 and v["pickups"] <= STOCK for v in evaluations.values()),
            "impossible frozen replay")
    if arm == "intact":
        require(any(r["shuffled_messages"] for k, r in evaluations.items() if k[-1] == "shuffle"),
                "shuffle changed no messages")
    trajectory = path / "trajectory.bin.gz"
    expected_archive = [len(days), TICKS * len(days), sum(TICKS * int(r["beans_start"]) for r in days)]
    if sealed:
        check_digests(path, {file for file in path.rglob("*")
                             if file.is_file() and file.name != "checksums.sha256"})
        require(info["archive_counts"] == expected_archive, "archive receipt does not match daily counts")
    else:
        require(list(archive_counts(trajectory)) == expected_archive, "archive does not match daily counts")
        info["archive_counts"] = expected_archive
        (path / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        with (path / "checksums.sha256").open("w") as stream:
            for file in sorted(p for p in path.rglob("*") if p.is_file() and p.name != "checksums.sha256"):
                stream.write(f"{digest(file)}  {file.relative_to(path)}\n")
    return outcomes[1], evaluations, opportunities, days


def run_map(binary, binary_hash, revision, root, stage, seed):
    dest = root / f"map-{seed}"
    _, _, nights, trials = STAGES[stage]

    def validate_pair(folder):
        results = {arm: validate_arm(folder / arm, stage, seed, arm, binary_hash, sealed=True) for arm in ARMS}
        initial = [digest(folder / arm / "checkpoints/day-0-copies-1.bin") for arm in ARMS]
        require(initial[0] == initial[1], "the two arms have different day-zero checkpoint bytes")
        intact, muted = (results[arm][1] for arm in ARMS)
        keys = [key for key in muted if key[1] == 0]
        require(all(muted[key] == intact[key] for key in keys), "day-zero mute controls differ")
        require(keys, "missing day-zero replays")
        return results

    if dest.exists():
        return validate_pair(dest)
    work = Path(tempfile.mkdtemp(prefix=f"map-{seed}-", dir=root / ".attempts"))
    args = [str(seed), str(nights), "1", str(trials)]
    if stage == "smoke":
        args += ["instinct.steps=100"]
    initial = work / "initial.bin"
    with (work / "native.log").open("w") as log:
        subprocess.run([binary, "food-init", initial, initial, *args], stdout=log, stderr=log, check=True)
        for arm, mode in ARMS.items():
            dest_arm = work / arm
            start = time.monotonic()
            subprocess.run([binary, mode, initial, dest_arm, *args], stdout=log, stderr=log, check=True)
            events = dest_arm / "events.csv"
            with events.open("rb") as source, gzip.open(dest_arm / "events.csv.gz", "wb") as target:
                shutil.copyfileobj(source, target)
            events.unlink()
            checkpoint = next(csv_rows(dest_arm / "checkpoints.csv", ["weights_hash"]))
            config, _ = resolved_config(dest_arm / "resolved.txt")
            info = dict(map=seed, copies=[1], nights=nights, trials=trials, training_channel=arm,
                        binary_sha256=binary_hash, revision=revision, overrides=args[4:],
                        initial_weights_hash=checkpoint["weights_hash"], config=config,
                        checkpoints=sorted({0, nights, *(n for n in (100, 500, 1000) if n < nights)}),
                        training_elapsed_seconds=time.monotonic() - start)
            (dest_arm / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
            validate_arm(dest_arm, stage, seed, arm, binary_hash)
    results = validate_pair(work)
    initial.unlink()
    work.rename(dest)
    print(f"PASS {stage} map {seed}", flush=True)
    return results


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, stage, paired):
    _, size, horizon, trials = STAGES[stage]
    outcomes, effects = [], []
    for seed, pair in paired.items():
        for arm, (stats, evaluations, opportunities, days) in pair.items():
            survived = (1, horizon, "heldout", 1, "mute") in evaluations
            recent = {int(r["day"]): int(r["fruit_delivered"]) for r in days[-20:]}
            stock_fraction = statistics.mean(recent.get(d, 0) / STOCK for d in range(max(0, horizon-20), horizon))
            horizon_opportunities = [count for key, count in opportunities.items()
                                     if key[1] == horizon and key[2] == "heldout"]
            require(stats["alive_at_horizon"] == int(survived), "horizon checkpoint disagrees with survival log")
            outcomes.append(dict(map=seed, arm=arm,
                                 recent_stock_fraction=stock_fraction,
                                 median_food_opportunities=(statistics.median(horizon_opportunities)
                                                            if survived else ""),
                                 **stats))
            if arm == "intact":
                for night in sorted({key[1] for key in evaluations}):
                    def gap(checkpoint, control):
                        return statistics.mean(
                            evaluations[1, checkpoint, "heldout", t, "intact"]["deliveries"] -
                            evaluations[1, checkpoint, "heldout", t, control]["deliveries"]
                            for t in range(1, trials+1))
                    for control in ("mute", "shuffle"):
                        value = gap(night, control)
                        effects.append(dict(map=seed, night=night, control=control, extra_fruit=value,
                                            change_since_zero=value-gap(0, control)))
    estimates = []
    for night in sorted({r["night"] for r in effects}):
        for control in ("mute", "shuffle"):
            selected = [r for r in effects if r["night"] == night and r["control"] == control]
            for metric in ("extra_fruit", "change_since_zero"):
                value, lo, hi = bootstrap(r[metric] for r in selected)
                estimates.append(dict(night=night, control=control, metric=metric, maps=len(selected),
                                      scheduled_maps=size, mean=value, low=lo, high=hi))
    summary = root / "summary"
    summary.mkdir(exist_ok=True)
    write_csv(summary / "outcomes.csv", outcomes)
    write_csv(summary / "effects-by-map.csv", effects)
    write_csv(summary / "effects.csv", estimates)
    differences = []
    for metric in ("days_alive", "fruit_delivered", "starvation_deaths", "alive_at_horizon"):
        by_seed = {(r["map"], r["arm"]): r[metric] for r in outcomes}
        value, lo, hi = bootstrap(by_seed[seed,"intact"] - by_seed[seed,"muted"] for seed in paired)
        differences.append(dict(metric=metric, maps=size, intact_minus_muted=value, low=lo, high=hi))
    write_csv(summary / "lifetime-effects.csv", differences)
    if stage == "pilot":
        muted = [r for r in outcomes if r["arm"] == "muted" and r["alive_at_horizon"]]
        both_alive = len({r["map"] for r in muted} &
                         {r["map"] for r in outcomes if r["arm"] == "intact" and r["alive_at_horizon"]})
        headroom = statistics.median(r["recent_stock_fraction"] for r in muted) if muted else None
        with_opportunity = sum(r["median_food_opportunities"] >= 1 for r in muted)
        passed = both_alive >= 6 and headroom is not None and headroom <= .90 and with_opportunity >= 6
        archive_bytes = sum(p.stat().st_size for p in root.glob("map-*/*/trajectory.bin.gz"))
        # Project from the largest completed pilot archive, allowing 25% headroom.
        estimate = max(p.stat().st_size for p in root.glob("map-*/*/trajectory.bin.gz"))
        estimate *= 2 * STAGES["full"][1] * (FULL_NIGHTS // PILOT_NIGHTS)
        required_storage = int(estimate * 1.25)
        verdict = dict(advance=passed, both_alive=both_alive, muted_median_stock_fraction=headroom,
                       muted_maps_with_food_opportunities=with_opportunity, pilot_archive_bytes=archive_bytes,
                       projected_storage_with_margin=required_storage)
        (summary / "pilot-gate.json").write_text(json.dumps(verdict, indent=2) + "\n")
        print(json.dumps(verdict), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("binary", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    root = args.root.resolve() / args.stage
    (root / ".attempts").mkdir(parents=True, exist_ok=True)
    binary_hash = digest(args.binary)
    first, count, _, _ = STAGES[args.stage]
    seeds = range(first, first+count)
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        pairs = dict(zip(seeds, executor.map(
            lambda seed: run_map(args.binary, binary_hash, args.revision, root, args.stage, seed), seeds)))
    summarize(root, args.stage, pairs)


if __name__ == "__main__":
    main()
