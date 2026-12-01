"""Validate the natural-communication experiment and summarize independent map pairs."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import re
import statistics
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, name, minimum=0):
    require(not isinstance(value, bool) and re.fullmatch(r"-?\d+", str(value)), f"invalid {name}: {value!r}")
    result = int(value)
    require(result >= minimum, f"{name} below {minimum}: {value!r}")
    return result


def finite(value, name, minimum=None):
    result = float(value)
    require(math.isfinite(result) and (minimum is None or result >= minimum), f"invalid {name}: {value!r}")
    return result


def unique_dict(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def weights(value):
    require(re.fullmatch(r"[0-9a-fA-F]{16}", value or ""), f"invalid 64-bit weights hash {value!r}")
    return value.lower()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def check_digests(directory, paths):
    expected = {p.relative_to(directory).as_posix() for p in paths}
    indexed = set()
    for row in (directory / "checksums.sha256").read_text().splitlines():
        match = re.fullmatch(r"([a-fA-F0-9]{64}) [ *](.+)", row)
        require(match, f"invalid checksum index entry {row!r}")
        name = match[2][2:] if match[2].startswith("./") else match[2]
        require(name in expected and name not in indexed, f"unexpected or duplicate checksum entry {name}")
        indexed.add(name)
        path = directory / name
        require(path.is_file() and not path.is_symlink(), f"missing or symbolic file {name}")
        require(digest(path) == match[1].lower(), f"SHA-256 mismatch in {name}")
    require(indexed == expected, f"checksum index missing {sorted(expected - indexed)}")


def csv_rows(path, required):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        require(len(set(fields)) == len(fields) and set(required) <= set(fields),
                f"{path.name}: bad header, missing {sorted(set(required) - set(fields))}")
        for row in reader:
            require(None not in row and None not in row.values(), f"{path.name}:{reader.line_num}: malformed row")
            yield row


def indexed_rows(path, required, key_fields, seed, copies):
    result = {}
    for row in csv_rows(path, required):
        require(integer(row["map"], "map") == seed, f"{path.name}: wrong map")
        require(integer(row["copies"], "copies") in copies, f"{path.name}: wrong copy count")
        key = tuple(integer(row[field], field) for field in key_fields)
        require(key not in result, f"{path.name}: duplicate key {key}")
        result[key] = row
    return result


def check_snapshot(path, config, seed, night, alive, config_hash):
    # NaturalCheckpoint stores seven uint64 words, followed by a fixed sunrise world,
    # weights for live beans only, and the uint64 trailer. All classes run little-endian.
    max_beans, trees, memory, bits = (
        integer(config[k], k, 1) for k in ("derived.max_beans", "world.tree_count",
                                          "brain.memory_units", "comm.message_bits"))
    predators = integer(config["predators.start_count"], "predators")
    with path.open("rb") as stream:
        prefix = stream.read(72)
        require(len(prefix) == 72, f"short checkpoint {path}")
        magic, map_seed, cfg_id, slots, tree_count, pred_count, params, day, _, _ = struct.unpack("<7QiQi", prefix)
        flags = stream.read(max_beans)
    require(magic == 0x42544e4154555231 and (map_seed,cfg_id,slots,tree_count,pred_count,day) ==
            (seed,config_hash,max_beans,trees,predators,night), f"checkpoint header mismatch {path}")
    require(len(flags) == max_beans and all(flag <= 1 for flag in flags) and sum(flags) == alive,
            f"incorrect alive flags in {path}")
    expected_bytes = 72 + slots * (18 + bits + 4 * memory) + trees * 13 + predators * 28 + alive * params * 4 + 8
    require(params > 0 and path.stat().st_size == expected_bytes, f"incomplete checkpoint payload {path}")


def resolved_config(path):
    entries = {}
    checksum = 14695981039346656037
    for line in path.read_text().splitlines():
        key, value = line.split(" = ", 1)
        require(key and key not in entries and value, "invalid resolved config entry")
        for byte in f"{key}={value}\n".encode():
            checksum = (checksum ^ byte) * 1099511628211 & 0xffffffffffffffff
        try:
            entries[key] = json.loads(value, parse_constant=reject_constant)
        except json.JSONDecodeError:
            entries[key] = value
    return entries, checksum


def check_training(directory, meta, config_hash):
    seed, copies, horizon = meta["map"], meta["copies"], meta["nights"]
    arm_fields = "map copies days_run beans_end weights_hash".split()
    arm_rows = indexed_rows(directory / "arms.csv", arm_fields, ["copies"], seed, copies)
    require(set(arm_rows) == {(c,) for c in copies}, "incomplete arms.csv")
    integers = "beans_start caught fruit_picked fruit_delivered starved births beans_end fed trained_ticks trained_episodes truncated_episodes".split()
    day_fields = ["map", "copies", "day", "weights_hash", "rollout_seconds", "training_seconds", *integers]
    days = indexed_rows(directory / "days.csv", day_fields, ["copies", "day"], seed, copies)
    starts = set()
    expected_days = set()
    outcomes = {}
    state = {}
    for count in copies:
        arm = arm_rows[count,]
        length = integer(arm["days_run"], "days_run", 1)
        final = integer(arm["beans_end"], "beans_end")
        require(length <= horizon and (length == horizon or final == 0), f"{count} copies: premature end")
        expected_days.update((count, d) for d in range(length))
        totals = Counter()
        for day in range(length):
            row = days.get((count, day))
            require(row is not None, f"missing day {day} for {count} copies")
            values = {f: integer(row[f], f) for f in integers}
            for f in ("rollout_seconds", "training_seconds"):
                finite(row[f], f, 0)
            start, end = values["beans_start"], values["beans_end"]
            require(start > 0 and (day == 0 or start == prior_end), f"broken population continuity on day {day}")
            require(values["fed"] + values["caught"] + values["starved"] == start and
                    values["fed"] + values["births"] == end, f"population accounting mismatch on day {day}")
            require(values["fruit_delivered"] <= values["fruit_picked"], f"delivery exceeds pickup on day {day}")
            require(values["trained_ticks"] >= values["trained_episodes"] and
                    values["truncated_episodes"] <= values["trained_episodes"], "impossible training counts")
            D = integer(meta["config"]["time.ticks_per_day"], "ticks per day", 1)
            fed, episodes = values["fed"], values["trained_episodes"]
            trunc = values["truncated_episodes"]
            require(episodes == fed * count and trunc <= fed * (count - 1), "incorrect number of real/auxiliary episodes")
            require((episodes - trunc) * D + trunc <= values["trained_ticks"] <= episodes * D - trunc,
                    "trained ticks inconsistent with episode lengths")
            if values["fed"]:
                require(values["trained_ticks"] > 0, f"missing training on day {day}")
            else:
                require(values["trained_ticks"] == 0, f"training without a fed bean on day {day}")
            day_hash = weights(row["weights_hash"])
            if day == 0:
                starts.add(start)
                state[count, 0] = (start, weights(meta["initial_weights_hash"]))
            state[count, day + 1] = (end, day_hash)
            prior_end = end
            totals.update(values)
            totals["days_alive"] += int(end > 0)
        require(end == final and day_hash == weights(arm["weights_hash"]), "final arm state disagrees with day log")
        outcomes[count] = dict(days_alive=totals["days_alive"], alive_at_horizon=int(final > 0),
                               fruit_delivered=totals["fruit_delivered"], predator_deaths=totals["caught"],
                               starvation_deaths=totals["starved"], bean_days=totals["beans_start"])
    require(starts == {integer(meta["config"]["beans.start_count"], "starting beans", 1)}, "incorrect starting population")
    require(set(days) == expected_days, "unexpected days after end")
    checkpoint_fields = "map copies nights weights_hash bytes filename".split()
    ckps = indexed_rows(directory / "checkpoints.csv", checkpoint_fields, ["copies", "nights"], seed, copies)
    active = {key: val for key, val in state.items() if key[1] in meta["checkpoints"] and val[0] > 0}
    require(set(ckps) == set(active), "checkpoint schedule differs from live morning schedule")
    binaries = set()
    for (count, night), row in ckps.items():
        filename = f"checkpoints/day-{night}-copies-{count}.bin"
        require(row["filename"] == filename, f"wrong checkpoint filename {row['filename']}")
        path = directory / filename
        require(path.is_file() and path.stat().st_size == integer(row["bytes"], "checkpoint bytes", 1),
                f"wrong checkpoint size {filename}")
        require(weights(row["weights_hash"]) == active[count, night][1], f"wrong checkpoint hash {filename}")
        check_snapshot(path, meta["config"], seed, night, active[count, night][0], config_hash)
        binaries.add(path)
    require(binaries == set((directory / "checkpoints").iterdir()), "extra/missing checkpoint file")
    return active, outcomes, binaries


LAYOUTS = ("home", "heldout")
CHANNELS = ("intact", "mute", "shuffle")
CHECKPOINT_PREFIX = "map copies nights layout layout_seed trial roll_seed".split()
ENCOUNTER_FIELDS = ("eligible_warnings matched_warnings changed_warning_moves intact_farther control_farther "
                    "eligible_food matched_food changed_food_moves intact_closer_food control_closer_food "
                    "warning_samples food_samples").split()
EVAL_COUNTS = ("beans deliveries caught pickups fruit_lost listening_decisions".split() + ENCOUNTER_FIELDS +
               ["shuffled_messages", "shuffle_candidates"])


EVENT_FIELDS = CHECKPOINT_PREFIX + (
    "tick kind sender receiver slot sender_birth receiver_birth send_tick send_x send_y send_group "
    "sender_now_x sender_now_y receiver_x receiver_y target target_x target_y message donor_roll_seed "
    "donor_tick donor_message donor_x donor_y donor_group donor_predator donor_tree action target_id "
    "move_x move_y control_action control_target_id control_x control_y mute_action mute_target_id "
    "mute_x mute_y caught_this_tick source_predator source_predator_x source_predator_y source_tree "
    "receiver_predators_seen receiver_nearest_tree receiver_nearest_fruit heard_messages"
).split()


def check_event(row, meta, tick, slot, sender, receiver):
    length = int(meta["config"]["comm.message_bits"])
    pattern = rf"[01]{{{length}}}"
    require(re.fullmatch(pattern, row["message"]), "invalid emitted message bits")
    heard = [part.split("=") for part in row["heard_messages"].split(";")]
    require(all(len(pair) == 2 and pair[0].isdigit() and re.fullmatch(pattern, pair[1]) for pair in heard),
            "invalid heard_messages encoding")
    ids = [int(pair[0]) for pair in heard]
    require(len(ids) == len(set(ids)) and receiver not in ids and 1 <= len(ids) <= 3,
            "invalid heard bean IDs")
    require(slot < len(heard) and heard[slot] == [str(sender), row["message"]], "emission/hearing mismatch")
    numeric_fields = set(EVENT_FIELDS) - set(CHECKPOINT_PREFIX) - {"kind", "message", "donor_message", "heard_messages"}
    for name in numeric_fields:
        integer(row[name], name, -1)
    require(int(row["send_tick"]) == tick - 1, "message does not precede listener decision")
    require(int(row["caught_this_tick"]) in (0,1), "invalid catch flag")
    for name in ("action", "mute_action"):
        require(int(row[name]) in (0,1,2), "invalid sampled action")
    require(int(row["donor_roll_seed"]) != int(row["roll_seed"]), "donor replay equals original replay")
    if row["kind"] == "warning":
        require(int(row["source_predator"]) >= 0 and int(row["target"]) == int(row["source_predator"]) and
                int(row["receiver_predators_seen"]) == 0, "ineligible sampled warning")
    else:
        require(int(row["source_tree"]) >= 0 and int(row["target"]) == int(row["source_tree"]),
                "ineligible sampled food encounter")
    if int(row["donor_tick"]) >= 0:
        require(re.fullmatch(pattern, row["donor_message"]) and int(row["control_action"]) in (0,1,2) and
                row["donor_group"] == row["send_group"], "invalid matched donor")
        cue_field = "donor_predator" if row["kind"] == "warning" else "donor_tree"
        require(row[cue_field] == "-1", "matched donor already observed the tested cue")
    else:
        require(row["donor_tick"] == "-1" and not row["donor_message"] and row["control_action"] == "-1",
                "unexpected donor data for unmatched encounter")


def eval_key(row, meta, active):
    require(integer(row["map"], "map") == meta["map"], "evaluation has wrong map")
    count = integer(row["copies"], "copies")
    night = integer(row["nights"], "nights")
    trial = integer(row["trial"], "trial", 1)
    layout = row["layout"]
    require((count, night) in active, "evaluation references absent checkpoint")
    require(trial <= meta["trials"] and layout in LAYOUTS, "invalid trial or layout")
    return count, night, layout, trial


def check_evaluations(directory, event_file, meta, active, channels=CHANNELS):
    rows = {}
    seeds = {}
    initial = {}
    sample_counts = {}
    path = directory / "evaluations.csv"
    for row in csv_rows(path, CHECKPOINT_PREFIX + ["channel"] + EVAL_COUNTS):
        group = eval_key(row, meta, active)
        count, night, layout, trial = group
        channel = row["channel"]
        require(channel in channels and (*group, channel) not in rows, "invalid/duplicate evaluation channel")
        seed_pair = tuple(integer(row[f], f) for f in ("layout_seed", "roll_seed"))
        require(seeds.setdefault((layout, trial), seed_pair) == seed_pair, "unpaired layout or rollout seeds")
        v = {f: integer(row[f], f) for f in EVAL_COUNTS}
        require(v["beans"] == active[count, night][0] and v["caught"] <= v["beans"], "evaluation population mismatch")
        require(v["deliveries"] <= v["pickups"] and v["fruit_lost"] <= v["pickups"], "invalid evaluation fruit counts")
        if channel != "intact":
            require(all(v[f] == 0 for f in ENCOUNTER_FIELDS), "control evaluation contains intact encounter counts")
        if channel != "shuffle":
            require(v["shuffle_candidates"] == v["shuffled_messages"] == 0, "shuffle in non-shuffled run")
        else:
            require(v["shuffled_messages"] <= v["shuffle_candidates"], "impossible shuffle count")
        for kind, eligible, matched, changed, good, bad, sample in (
            ("warning", "eligible_warnings", "matched_warnings", "changed_warning_moves",
             "intact_farther", "control_farther", "warning_samples"),
            ("food", "eligible_food", "matched_food", "changed_food_moves",
             "intact_closer_food", "control_closer_food", "food_samples"),
        ):
            require(v[good] + v[bad] <= v[changed] <= v[matched] <= v[eligible] <= v["listening_decisions"],
                    f"inconsistent {kind} opportunities")
            require(v[sample] == min(16, v[eligible]), f"inconsistent {kind} sample count")
            if channel == "intact" and v[sample]:
                sample_counts[(*group, kind)] = v[sample]
        if night == 0:
            key = (layout, trial, channel)
            require(initial.setdefault(key, v) == v, "day-zero arms do not replay identically")
        rows[(*group, channel)] = v
    expected = {(c, n, layout, trial, channel) for c, n in active for layout in LAYOUTS
                for trial in range(1, meta["trials"] + 1) for channel in channels}
    require(rows.keys() == expected, f"expected {len(expected)} paired evaluation rows, got {len(rows)}")
    for layout in LAYOUTS:
        roll_seeds = [seeds[layout, t][1] for t in range(1, meta["trials"] + 1)]
        require(len(set(roll_seeds)) == len(roll_seeds), "duplicate independent rollout seeds")
    for t in range(1, meta["trials"] + 1):
        require(seeds["home", t][0] != seeds["heldout", t][0], "heldout layout equals home layout seed")
    observed = Counter()
    event_keys = set()
    for row in csv_rows(event_file, EVENT_FIELDS):
        group = eval_key(row, meta, active)
        sample_group = (*group, row["kind"])
        require(sample_group in sample_counts, "unexpected event without eligible observations")
        require(tuple(integer(row[f], f) for f in ("layout_seed", "roll_seed")) == seeds[group[2:]],
                "unpaired event layout or roll seed")
        tick = integer(row["tick"], "tick")
        require(0 < tick < int(meta["config"]["time.ticks_per_day"]), "event tick outside message-delivery window")
        receiver = integer(row["receiver"], "receiver")
        sender = integer(row["sender"], "sender")
        slot = integer(row["slot"], "slot")
        require(sender != receiver and slot < 3, "invalid sender or hearing slot")
        check_event(row, meta, tick, slot, sender, receiver)
        unique = (*sample_group, tick, receiver)
        require(unique not in event_keys, "duplicate sampled encounter")
        event_keys.add(unique)
        observed[sample_group] += 1
    require(observed == sample_counts, "sampled encounter counts differ from evaluations")
    return rows


def check_map(directory, args):
    with (directory / "manifest.json").open() as f:
        m = json.load(f, object_pairs_hook=unique_dict, parse_constant=reject_constant)
    require(isinstance(m, dict), "manifest must be an object")
    for field in ("map", "nights", "trials", "training_workers"):
        integer(m[field], field, 1)
        require(type(m[field]) is int, f"{field} must be a JSON integer")
    horizon = m["nights"]
    expected_nights = sorted({0, horizon} | {n for n in (10, 30) if n <= horizon})
    require(m["copies"] == [1, 4, 16] and m["checkpoints"] == expected_nights, "unexpected training schedule")
    require(re.fullmatch("[a-fA-F0-9]{7,40}", m["revision"] or ""), "invalid build revision")
    cfg = m["config"]
    require(integer(cfg["run.seed"], "config run.seed") == m["map"], "map seed disagrees with config")
    require(integer(cfg["run.days"], "config days") == horizon, "horizon disagrees with config")
    resolved, config_hash = resolved_config(directory / "resolved.txt")
    require(resolved == cfg, "resolved config disagrees with manifest")
    require(cfg["comm.beans_talk"] is True and cfg["comm.ablation"] == "none", "training communication disabled")
    require(integer(cfg["predators.start_count"], "predators", 1) == 3, "unexpected predator count")
    weights(m["initial_weights_hash"])
    for field in ("map", "nights", "trials", "revision"):
        expected = getattr(args, "expected_" + field, None)
        if expected is not None:
            require(m[field] == expected, f"expected {field}={expected}, found {m[field]}")
    events = [p for p in (directory / "events.csv", directory / "events.csv.gz") if p.exists()]
    require(len(events) == 1, "expected exactly one plain or gzip events file")
    active, outcomes, checkpoints = check_training(directory, m, config_hash)
    evaluations = check_evaluations(directory, events[0], m, active)
    fixed = ["manifest.json", "resolved.txt", "arms.csv", "days.csv", "checkpoints.csv", "evaluations.csv"]
    check_digests(directory, [*(directory / f for f in fixed), events[0], *checkpoints])
    return m, outcomes, evaluations


def write_csv(path, fields, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(values):
    """Percentile intervals. A resampled observation is always one independently trained map."""
    values = list(values)
    if not values:
        return "", "", ""
    mean = statistics.mean(values)
    if len(values) == 1:
        return mean, "", ""
    rng = random.Random(7137)
    samples = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(2000))
    return mean, samples[49], samples[1949]


def summarize(directory, args):
    maps = {}
    for mapdir in sorted(directory.glob("map-*")):
        manifest = mapdir / "manifest.json"
        try:
            m, outcomes, rows = check_map(manifest.parent, args)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise ValueError(f"{manifest.parent}: {exc}") from exc
        require(mapdir.name == f'map-{m["map"]}', "map directory disagrees with manifest")
        require(m["map"] not in maps, f"duplicate training map {m['map']}")
        maps[m["map"]] = (m, outcomes, rows)
    target = set(range(args.first_seed, args.first_seed + args.maps))
    require(target == set(maps), f"unexpected study maps; missing {sorted(target - maps.keys())}, extra {sorted(maps.keys() - target)}")
    reference = maps[min(maps)][0]
    def config_signature(cfg):
        return {k: v for k, v in cfg.items() if k not in ("run.seed", "output.dir")}
    for m, _, _ in maps.values():
        for field in ("copies", "nights", "checkpoints", "trials", "revision"):
            require(reference[field] == m[field], f"study contains different {field}")
        require(config_signature(reference["config"]) == config_signature(m["config"]), "mixed simulation configs")
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    life = []
    life_metrics = ("fruit_delivered", "alive_at_horizon", "days_alive", "predator_deaths",
                    "starvation_deaths", "bean_days", "predator_deaths_per_100_bean_days",
                    "starvation_deaths_per_100_bean_days")
    per_map = []
    effects = defaultdict(dict)
    warnings = []
    shuffle = []
    trial_ids = range(1, reference["trials"] + 1)
    for seed, (m, arms, rows) in sorted(maps.items()):
        for copies, totals in sorted(arms.items()):
            outcome = dict(map=seed, copies=copies, **totals)
            for col in ("predator_deaths", "starvation_deaths"):
                outcome[col + "_per_100_bean_days"] = 100 * outcome[col] / outcome["bean_days"]
            life.append(outcome)
        for copies, night, layout in sorted({k[:3] for k in rows}):
            for control in ("mute", "shuffle"):
                for metric, name in (("deliveries", "fruit_per_starting_bean"), ("caught", "predator_catches_per_starting_bean")):
                    def day_rate(channel, checkpoint):
                        a = [rows[copies, checkpoint, layout, t, channel] for t in trial_ids]
                        return statistics.mean(r[metric] / r["beans"] for r in a)
                    intact = day_rate("intact", night)
                    other = day_rate(control, night)
                    delta = intact - other
                    change = delta - (day_rate("intact", 0) - day_rate(control, 0))
                    unit = (copies, night, layout, control, name)
                    per_map.append(dict(map=seed, copies=copies, nights=night, layout=layout, control=control,
                                        metric=name, intact=intact, control_value=other, intact_minus_control=delta,
                                        change_in_gap_since_day0=change))
                    effects[unit][seed] = (delta, change)
            total = Counter()
            for t in trial_ids:
                total.update(rows[copies, night, layout, t, "intact"])
            warnings.append(dict(map=seed, copies=copies, nights=night, layout=layout,
                                 **{f: total[f] for f in ["listening_decisions", *ENCOUNTER_FIELDS]}))
            controls = [rows[copies, night, layout, t, "shuffle"] for t in trial_ids]
            shuffle.append(dict(map=seed, copies=copies, nights=night, layout=layout,
                                shuffle_candidates=sum(r["shuffle_candidates"] for r in controls),
                                shuffled_messages=sum(r["shuffled_messages"] for r in controls)))
    write_csv(out / "colony-outcomes-by-map.csv", life[0].keys(), life)
    write_csv(out / "communication-by-map.csv", per_map[0].keys(), per_map)
    write_csv(out / "encounters-by-map.csv", warnings[0].keys(), warnings)
    write_csv(out / "shuffle-by-map.csv", shuffle[0].keys(), shuffle)

    life_index = {(r["map"],r["copies"]):r for r in life}
    life_pairs = []
    for copies in reference["copies"][1:]:
        for name in life_metrics:
            vals = [life_index[s,copies][name] - life_index[s,1][name] for s in sorted(maps)]
            mean, lo, hi = bootstrap(vals)
            life_pairs.append(dict(copies=copies, reference_copies=1, metric=name, maps=len(vals),
                                   mean_difference=mean, ci95_low=lo, ci95_high=hi))
    write_csv(out / "colony-scale-comparison.csv", life_pairs[0].keys(), life_pairs)

    measures = []
    comparisons = []
    head = ("copies", "nights", "layout", "control", "metric")
    for copies in reference["copies"]:
        for n in reference["checkpoints"]:
            for layout in LAYOUTS:
                for control in ("mute","shuffle"):
                    for metric in ("fruit_per_starting_bean", "predator_catches_per_starting_bean"):
                        key = (copies, n, layout, control, metric)
                        v = effects[key]
                        specs = dict(zip(head, key))
                        for i, kind in enumerate(("intact_minus_control", "change_in_gap_since_day0")):
                            mean, lo, hi = bootstrap(x[i] for x in v.values())
                            measures.append(dict(**specs, estimate=kind, eligible_maps=len(v), total_maps=len(maps),
                                                 mean=mean, ci95_low=lo, ci95_high=hi))
                            if copies == 1:
                                continue
                            baseline = effects[(1, *key[1:])]
                            common = sorted(v.keys() & baseline.keys())
                            mean, lo, hi = bootstrap(v[s][i] - baseline[s][i] for s in common)
                            comparisons.append(dict(**specs, reference_copies=1, estimate=kind,
                                                    eligible_map_pairs=len(common), total_maps=len(maps),
                                                    mean_difference=mean, ci95_low=lo, ci95_high=hi))
    write_csv(out / "communication-summary.csv", measures[0].keys(), measures)
    write_csv(out / "communication-scale-comparison.csv", comparisons[0].keys(), comparisons)
    report = f"""# Natural communication results

Validated {len(maps)} independently trained maps, {m['trials']} evaluation trials per layout and channel, and {m['nights']} scheduled nights. Build `{m['revision']}`.

- `colony-outcomes-by-map.csv` retains every colony, including extinction. Cause-specific death rates divide catches or starvation by the sum of beans starting each day.
- `communication-summary.csv` measures the trained population on home and held-out layouts. A positive food gap favors intact messages. A negative catch gap favors intact messages. The change since night zero compares each map against its own starting gap.
- `communication-scale-comparison.csv` subtracts the corresponding one-copy gap on the same maps. Late evaluations use only maps with live colonies in both compared arms. The eligible map counts report that selection; the survival outcome above includes all colonies.
- `encounters-by-map.csv` counts naturally occurring food and predator encounters. Zero eligible or matched encounters means that the corresponding behavioral test had no observations. `shuffle-by-map.csv` records how many messages could actually be changed by the shuffle.
- Intervals are exploratory 95% percentile intervals from 2,000 paired bootstrap resamples of independent maps. Trials, beans and messages are repeated measurements within a map. Empty estimates mean no eligible maps; an empty interval with one map means uncertainty could not be estimated.
"""
    (out / "README.md").write_text(report)
    print(f"Validated and summarized {len(maps)} maps in {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("map", "study"):
        cmd = commands.add_parser(command)
        cmd.add_argument("directory", type=Path)
        cmd.add_argument("--expected-nights", type=int)
        cmd.add_argument("--expected-trials", type=int)
        cmd.add_argument("--expected-revision")
        if command == "map":
            cmd.add_argument("--expected-map", type=int)
        else:
            cmd.add_argument("--first-seed", type=int, required=True)
            cmd.add_argument("--maps", type=int, required=True)
            cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "map":
            check_map(args.directory, args)
            print(f"PASS {args.directory}")
        else:
            require(args.maps > 0, "map count must be positive")
            summarize(args.directory, args)
    except (KeyError, OSError, EOFError, csv.Error, ValueError, TypeError) as exc:
        print(f"FAIL {args.directory}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
