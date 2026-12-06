"""Run and validate paired predator-free foraging colonies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
from itertools import zip_longest
import statistics
import struct
import subprocess
import tempfile
import time

from check_natural import (CHANNELS, CHECKPOINT_PREFIX, bootstrap, check_digests,
                           check_evaluations, check_training, csv_rows, digest, eval_key,
                           integer, require, resolved_config)
from read_trajectory import _frames, records

PILOT_NIGHTS = 100
FULL_NIGHTS = 2000
STAGES = {"smoke": (796, 1, 3, 2), "pilot": (901, 8, PILOT_NIGHTS, 10),
          "full": (1001, 30, FULL_NIGHTS, 10), "return-smoke": (797, 1, 3, 2),
          "return-pilot": (1101, 8, PILOT_NIGHTS, 10), "return-full": (1201, 30, FULL_NIGHTS, 10)}
ARMS = {"intact": "food-train", "muted": "food-muted"}
RETURN_ARMS = {"intact-home": "food-train-home", "muted-home": "food-muted-home"}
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


def muted_arm(arm):
    return arm.startswith("muted")


def home_arm(arm):
    return arm.endswith("-home")


def check_smoke_trace(path, arm):
    moves = 0
    traffic = 0
    for row in records(path):
        if row["kind"] == "header":
            city = row["width"] // 2
        if row["kind"] != "decision":
            continue
        if muted_arm(arm):
            require(not any(row["broadcast"]) and all(not any(s["message"]) for s in row["heard"]),
                    "muted arm delivered nonzero bits")
        else:
            traffic += int(any(row["broadcast"]))
        if home_arm(arm) and row["carrying"]:
            before = row["position_before"]
            expected = tuple(min(x + 5, max(x - 5, city)) for x in before)
            require(row["action"] == 0 and row["position_after"] == expected,
                    "carrying bean did not walk directly home at normal speed")
            moves += int(before != expected)
    require(not home_arm(arm) or moves > 0, "no automatic walking exercised")
    require(muted_arm(arm) or traffic > 0, "no real messages observed")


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
    channels = ("mute",) if muted_arm(arm) else CHANNELS
    event_path = path / "events.csv.gz"
    evaluations = check_evaluations(path, event_path, info, active, channels)
    opportunities = {}
    exposure_channel = "mute" if muted_arm(arm) else "intact"
    hidden = {}
    fields = CHECKPOINT_PREFIX + ["opportunities"]
    if home_arm(arm):
        fields += ["channel", "hidden_tree_pickups"]
    for row in csv_rows(path / "food-opportunities.csv", fields):
        key = (*eval_key(row, info, active), row.get("channel", exposure_channel))
        require(key in evaluations, "food opportunity channel was not evaluated")
        count = integer(row["opportunities"], "opportunities")
        require(key not in opportunities and count <= evaluations[key]["listening_decisions"],
                "invalid food opportunities")
        opportunities[key] = count
        if home_arm(arm):
            discoveries = integer(row["hidden_tree_pickups"], "hidden tree pickups")
            require(discoveries <= min(evaluations[key]["pickups"], count), "bad discovery count")
            hidden[key] = discoveries
    require(opportunities.keys() == {key for key in evaluations if home_arm(arm) or key[-1] == exposure_channel},
            "missing food opportunity rows")
    require(all(v["caught"] == 0 and v["pickups"] <= STOCK for v in evaluations.values()),
            "impossible frozen replay")
    if not muted_arm(arm):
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
        if stage == "return-smoke":
            check_smoke_trace(trajectory, arm)
        info["archive_counts"] = expected_archive
        (path / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        with (path / "checksums.sha256").open("w") as stream:
            for file in sorted(p for p in path.rglob("*") if p.is_file() and p.name != "checksums.sha256"):
                stream.write(f"{digest(file)}  {file.relative_to(path)}\n")
    return outcomes[1], evaluations, opportunities, days, hidden


def check_restarted_prefix(old_path, new_path):
    with old_path.open() as stream:
        lines = [line for line in stream if line.endswith("\n")]
    previous = csv.DictReader(lines)
    with new_path.open() as stream:
        replayed = csv.DictReader(stream)
        for old, new in zip_longest(previous, replayed):
            if old is None:
                break
            require(new is not None, f"restarted run ended before the recorded prefix: {old_path}")
            for key, value in old.items():
                if key not in {"rollout_seconds", "training_seconds"}:
                    require(new[key] == value, f"restart diverged on day {old['day']}, field {key}: {old_path}")


def run_map(binary, binary_hash, revision, root, stage, seed, recover=False):
    dest = root / f"map-{seed}"
    _, _, nights, trials = STAGES[stage]
    arms = RETURN_ARMS if stage == "return-full" else (
        {**ARMS, **RETURN_ARMS} if stage.startswith("return-") else ARMS)

    def validate_pair(folder):
        results = {arm: validate_arm(folder / arm, stage, seed, arm, binary_hash, sealed=True) for arm in arms}
        initial = {digest(folder / arm / "checkpoints/day-0-copies-1.bin") for arm in arms}
        require(len(initial) == 1, "the arms have different day-zero checkpoint bytes")
        for intact in arms:
            if muted_arm(intact):
                continue
            muted = intact.replace("intact", "muted", 1)
            real_rows = results[intact][1]
            muted_rows = {k: v for k, v in results[muted][1].items() if k[1] == 0}
            require(muted_rows and all(real_rows[k] == v for k, v in muted_rows.items()),
                    "day-zero mute controls differ")
        return results

    if dest.exists():
        return validate_pair(dest)
    attempts = sorted((root / ".attempts").glob(f"map-{seed}-*")) if recover else []
    work = Path(tempfile.mkdtemp(prefix=f"map-{seed}-", dir=root / ".attempts"))
    args = [str(seed), str(nights), "1", str(trials)]
    if stage.endswith("smoke"):
        args += ["instinct.steps=100"]
    initial = work / "initial.bin"
    with (work / "native.log").open("w") as log:
        initial_files = [attempt / "initial.bin" for attempt in attempts if (attempt / "initial.bin").is_file()]
        if initial_files:
            require(len({digest(path) for path in initial_files}) == 1, "saved initial checkpoints disagree")
            os.link(initial_files[0], initial)
        else:
            subprocess.run([binary, "food-init", initial, initial, *args], stdout=log, stderr=log, check=True)
        for arm, mode in arms.items():
            dest_arm = work / arm
            previous = [attempt / arm for attempt in attempts if (attempt / arm / "days.csv").is_file()]
            sealed = next((path for path in previous if (path / "checksums.sha256").is_file()), None)
            if sealed is not None:
                validate_arm(sealed, stage, seed, arm, binary_hash, sealed=True)
                require(digest(sealed / "checkpoints/day-0-copies-1.bin") == digest(initial),
                        "saved arm and initial checkpoint disagree")
                shutil.copytree(sealed, dest_arm, copy_function=os.link)
                print(f"REUSE {seed} {arm}", flush=True)
                continue
            if previous:
                require(initial_files, "interrupted run is missing its initial checkpoint")
                print(f"RESTART {seed} {arm} from original day zero", flush=True)
            start = time.monotonic()
            subprocess.run([binary, mode, initial, dest_arm, *args], stdout=log, stderr=log, check=True)
            events = dest_arm / "events.csv"
            with events.open("rb") as source, gzip.open(dest_arm / "events.csv.gz", "wb") as target:
                shutil.copyfileobj(source, target)
            events.unlink()
            checkpoint = next(csv_rows(dest_arm / "checkpoints.csv", ["weights_hash"]))
            config, _ = resolved_config(dest_arm / "resolved.txt")
            info = dict(map=seed, copies=[1], nights=nights, trials=trials, training_channel=arm,
                        automatic_return=home_arm(arm), binary_sha256=binary_hash, revision=revision, overrides=args[4:],
                        initial_weights_hash=checkpoint["weights_hash"], config=config,
                        checkpoints=sorted({0, nights, *(n for n in (100, 500, 1000) if n < nights)}),
                        training_elapsed_seconds=time.monotonic() - start)
            (dest_arm / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
            for attempt in previous:
                check_restarted_prefix(attempt / "days.csv", dest_arm / "days.csv")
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
        for arm, (stats, evaluations, opportunities, days, hidden) in pair.items():
            survived = (1, horizon, "heldout", 1, "mute") in evaluations
            recent = {int(r["day"]): int(r["fruit_delivered"]) for r in days[-20:]}
            stock_fraction = statistics.mean(recent.get(d, 0) / STOCK for d in range(max(0, horizon-20), horizon))
            horizon_opportunities = [count for key, count in opportunities.items()
                                     if key[1] == horizon and key[2] == "heldout" and
                                     key[-1] == ("mute" if muted_arm(arm) else "intact")]
            require(stats["alive_at_horizon"] == int(survived), "horizon checkpoint disagrees with survival log")
            picked = sum(int(r["fruit_picked"]) for r in days)
            outcomes.append(dict(map=seed, arm=arm, picked=picked,
                                 pickup_conversion=stats["fruit_delivered"] / picked if picked else 0,
                                 recent_stock_fraction=stock_fraction,
                                 median_food_opportunities=(statistics.median(horizon_opportunities)
                                                            if survived else ""),
                                 **stats))
            if not muted_arm(arm):
                for night in sorted({key[1] for key in evaluations}):
                    def gap(checkpoint, control, metric):
                        keys = [(1, checkpoint, "heldout", t) for t in range(1, trials + 1)]
                        if metric == "hidden_tree_pickups":
                            return statistics.mean(hidden[(*k, "intact")] - hidden[(*k, control)] for k in keys)
                        return statistics.mean(evaluations[(*k, "intact")]["deliveries"] -
                                               evaluations[(*k, control)]["deliveries"] for k in keys)
                    measures = ("fruit", "hidden_tree_pickups") if hidden else ("fruit",)
                    for control in ("mute", "shuffle"):
                        for metric in measures:
                            value = gap(night, control, metric)
                            effects.append(dict(map=seed, arm=arm, night=night, control=control, measure=metric,
                                                gap=value, change_since_zero=value-gap(0, control, metric)))
    estimates = []
    groups = sorted({(r["arm"], r["night"], r["control"], r["measure"]) for r in effects})
    for arm, night, control, measure in groups:
        selected = [r for r in effects if (r["arm"], r["night"], r["control"], r["measure"]) ==
                    (arm, night, control, measure)]
        for metric in ("gap", "change_since_zero"):
            value, lo, hi = bootstrap(r[metric] for r in selected)
            estimates.append(dict(arm=arm, night=night, control=control, measure=measure, metric=metric,
                                  maps=len(selected), scheduled_maps=size, mean=value, low=lo, high=hi))
    summary = root / "summary"
    summary.mkdir(exist_ok=True)
    if stage.startswith("return-"):
        write_csv(summary / "outcomes.csv", outcomes)
        write_csv(summary / "effects-by-map.csv", effects)
        write_csv(summary / "effects.csv", estimates)
    else:
        write_csv(summary / "outcomes.csv", [{k: v for k, v in r.items() if k not in
                  {"picked", "pickup_conversion"}} for r in outcomes])
        write_csv(summary / "effects-by-map.csv", [dict(map=r["map"], night=r["night"], control=r["control"],
                  extra_fruit=r["gap"], change_since_zero=r["change_since_zero"]) for r in effects])
        write_csv(summary / "effects.csv", [{k: ("extra_fruit" if k == "metric" and v == "gap" else v)
                  for k, v in r.items() if k not in {"measure", "arm"}} for r in estimates])
    differences = []
    arms = set(next(iter(paired.values())))
    comparisons = [("intact", "muted"), ("intact-home", "muted-home"),
                   ("intact-home", "intact"), ("muted-home", "muted")]
    for a, b in comparisons:
        if {a, b} <= arms:
            for metric in ("days_alive", "fruit_delivered", "starvation_deaths",
                           "alive_at_horizon", "pickup_conversion"):
                by_seed = {(r["map"], r["arm"]): r[metric] for r in outcomes}
                value, lo, hi = bootstrap(by_seed[seed, a] - by_seed[seed, b] for seed in paired)
                differences.append(dict(metric=metric, maps=size, treatment=a, control=b,
                                        difference=value, low=lo, high=hi))
    if stage.startswith("return-"):
        write_csv(summary / "lifetime-effects.csv", differences)
    else:
        write_csv(summary / "lifetime-effects.csv", [dict(metric=r["metric"], maps=r["maps"],
                  intact_minus_muted=r["difference"], low=r["low"], high=r["high"]) for r in differences
                  if r["metric"] != "pickup_conversion"])
    if stage == "return-pilot":
        census = {arm: {r["map"] for r in outcomes if r["arm"] == arm and r["alive_at_horizon"]}
                  for arm in arms}
        paired_survivors = len(census["intact-home"] & census["muted-home"])
        muted_survivors = [r for r in outcomes if r["arm"] == "muted-home" and r["alive_at_horizon"]]
        headroom = statistics.median(r["recent_stock_fraction"] for r in muted_survivors) if muted_survivors else None
        opportunities = sum(r["median_food_opportunities"] >= 1 for r in muted_survivors)
        conversion_gains = {r["treatment"]: r["difference"] for r in differences
                            if r["metric"] == "pickup_conversion" and r["treatment"] in RETURN_ARMS and
                            r["control"] == r["treatment"].removesuffix("-home")}
        improves = conversion_gains.keys() == RETURN_ARMS.keys() and all(
            gain >= .05 for gain in conversion_gains.values())
        better_survival = sum(len(census[a]) for a in RETURN_ARMS) > sum(len(census[a]) for a in ARMS)
        advance = (paired_survivors >= 6 and headroom is not None and headroom <= .90 and
                   opportunities >= 6 and improves and better_survival)
        archives = [p.stat().st_size for p in root.glob("map-*/*-home/trajectory.bin.gz")]
        estimate = max(archives) * 2 * STAGES["return-full"][1] * (FULL_NIGHTS // PILOT_NIGHTS)
        verdict = dict(advance=advance, survivors={a:len(census[a]) for a in sorted(census)},
                       paired_survivors=paired_survivors, muted_median_stock_fraction=headroom,
                       muted_maps_with_food_opportunities=opportunities, conversion_gains=conversion_gains,
                       projected_storage_with_margin=int(estimate * 1.25))
        (summary / "pilot-gate.json").write_text(json.dumps(verdict, indent=2) + "\n")
        print(json.dumps(verdict), flush=True)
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
    parser.add_argument("--recover", action="store_true", help="reuse sealed arms after a stopped job")
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    root = args.root.resolve() / args.stage
    (root / ".attempts").mkdir(parents=True, exist_ok=True)
    binary_hash = digest(args.binary)
    first, count, _, _ = STAGES[args.stage]
    seeds = range(first, first+count)
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        pairs = dict(zip(seeds, executor.map(
            lambda seed: run_map(args.binary, binary_hash, args.revision, root, args.stage, seed, args.recover),
            seeds)))
    summarize(root, args.stage, pairs)


if __name__ == "__main__":
    main()
