"""Reproduce the two training schedules and find the first observable effect of a midday update."""
import argparse
import gzip
import json
import math
import os
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

from long_replay import ROOT, STOCK_FIELDS, TIMINGS, read_rows, require, same_payload, same_rows
from trace_replay import check_damage, exercise
sys.path.insert(0, str(ROOT / "analysis"))
from check_natural import digest
from read_trajectory import _frames, records


def boundary(nightly, midday, split, update):
    """Compare every raw decision byte before the update, then compare policies on identical inputs."""
    with gzip.open(nightly, "rb") as a, gzip.open(midday, "rb") as b:
        lhs, rhs = _frames(a), _frames(b)
        for frames in (lhs, rhs):
            require(next(frames)[0] == b"H", "missing trajectory header")
        for tick in range(split):
            left_tag, left = next(lhs)
            right_tag, right = next(rhs)
            require(left_tag == right_tag == b"T" and struct.unpack_from("<ii", left.data) == (0,tick),
                    f"missing day-zero tick {tick}")
            require(left.data == right.data, f"schedules differed before the first update at tick {tick}")

    def decisions(path):
        result = {}
        for r in records(path):
            if r["kind"] == "decision" and (r["day"],r["tick"]) == (0,split):
                result[r["bean"],r["life"]] = r
            if result and r["kind"] in ("tick","dusk"):
                break
        return result

    first, second = decisions(nightly), decisions(midday)
    require(first and first.keys() == second.keys(), "different actors immediately after the first update")
    # At split the controls have the same world, original weights, and recurrent
    # state used for the treatment bootstrap. Their actual next decision gives
    # an independent native forward value for each living bean.
    control_values = [row["value"] for row in first.values()]
    require((min(control_values), max(control_values)) ==
            (float(update["midday_bootstrap_min"]), float(update["midday_bootstrap_max"])),
            "midday prefix bootstrap disagrees with control V(next observation)")
    changed = sampled = 0
    for identity, left in first.items():
        right = second[identity]
        require(left["observation"] == right["observation"], f"{identity} got different midpoint inputs")
        changed += any(left[k] != right[k] for k in ("action_prob","target_prob","signal_prob"))
        sampled += any(left[k] != right[k] for k in ("action","target_id","signal"))
    require(changed > 0, "an entire morning of the midpoint update left every bean's policy identical")
    return len(first), changed, sampled


def frozen_heads(path, checkpoint):
    """Independently recompute the action and message heads for one bean at the start and end."""
    first = {}
    last = None
    for row in records(path):
        if row["kind"] == "header":
            memory, targets, signals = row["memory_units"], row["id_bits"], row["message_bits"]
        elif row["kind"] == "decision":
            if row["tick"] == 0:
                first[row["bean"]] = row
            last = row
    require(last and last["tick"] > 0, "no within-day frozen policy to verify")
    bean = last["bean"]
    with checkpoint.open("rb") as f:
        header = f.read(72)
        _, _, _, slots, _, _, params, _, _, _ = struct.unpack("<7QiQi", header)
        flags = f.read(slots)
        require(flags[bean] == 1, "selected frozen bean absent from saved policy")
        # Checkpoints pack parameter vectors for live slots in ascending order, before a uint64 digest.
        size = 4 * (3+targets+signals+1) * (memory+1)
        f.seek(-8 - 4*params*sum(flags[bean+1:]) - size, os.SEEK_END)
        weights = struct.unpack(f"<{size//4}f", f.read(size))
    for row in (first[bean],last):
        offset = 0
        hidden = row["memory_after"]
        for count, field in ((3,"action_prob"), (targets,"target_prob"), (signals,"signal_prob"), (1,"value")):
            bias = offset + count * memory
            logits = [weights[bias+i] + sum(w*h for w,h in zip(weights[offset+i*memory:offset+(i+1)*memory], hidden))
                      for i in range(count)]
            offset = bias + count
            if field == "action_prob":
                terms = [math.exp(v-max(logits)) for v in logits]
                values = [v/sum(terms) for v in terms]
            elif field == "value":
                values = logits
            else:
                values = [1/(1+math.exp(-v)) for v in logits]
            expected = (row["value"],) if field == "value" else row[field]
            require(all(math.isclose(x,y,abs_tol=2e-6,rel_tol=2e-6) for x,y in zip(values,expected)),
                    f"frozen {field} at tick {row['tick']} no longer matches checkpoint for bean {bean}")


def frozen_channels(case, trained_checkpoint, night, out, meta, native):
    checks = [r for r in read_rows(case/"evaluations.csv") if
              (r["nights"],r["layout"],r["trial"]) == (night,"heldout","1")]
    require(sorted(r["channel"] for r in checks) == ["intact","mute","shuffle"], "missing held-out intervention")
    original_hash = digest(trained_checkpoint)
    for expected in checks:
        channel = expected["channel"]
        trace = out / f"heldout-{channel}.gz"
        native("replay-trace", trained_checkpoint, trace, "heldout", "1", channel)
        exercise(trace, expected, meta["config"])
        frozen_heads(trace, trained_checkpoint)
        changed = 0
        sent, delivered = Counter(), Counter()
        for row in records(trace):
            if row["kind"] == "header":
                ticks = row["ticks_per_day"]
                city = (row["width"]//2,) * 2
            elif row["kind"] == "decision" and row["tick"]+1 < ticks and not row["caught"]:
                if channel == "mute":
                    require(not any(row["broadcast"]), "muted message reached the wire")
                elif channel == "intact":
                    require(row["broadcast"] == row["signal"], "intact message was changed")
                else:
                    group = (row["tick"], row["position_before"] == city, row["carrying"])
                    sent[group, tuple(row["signal"])] += 1
                    delivered[group, tuple(row["broadcast"])] += 1
                    changed += row["broadcast"] != row["signal"]
        if channel == "shuffle":
            require(sent == delivered, "shuffle changed a group's inventory of sampled messages")
            require(changed == int(expected["shuffled_messages"]) and changed > 0,
                    "shuffle did not change the recorded number of real messages")
        if channel == "intact":
            check_damage(trace, out)
    require(original_hash == digest(trained_checkpoint), "frozen evaluation mutated the saved checkpoint")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapdir",type=Path)
    parser.add_argument("outdir",type=Path)
    args = parser.parse_args()
    pair, out = args.mapdir.resolve(), args.outdir.resolve()
    out.mkdir(parents=True,exist_ok=False)
    cases = {arm: pair/arm for arm in ("nightly","midday")}
    metadata = {k: json.loads((p/"manifest.json").read_text()) for k,p in cases.items()}
    for name, info in metadata.items():
        require(info["training_schedule"] == name, f"incorrect schedule for {name}")
    for file in ("evaluations.csv","events.csv.gz"):
        baseline = [[r for r in read_rows(case/file) if r["nights"] == "0"] for case in cases.values()]
        require(baseline[0] == baseline[1], f"different day-zero frozen outcomes in {file}")
    meta = metadata["nightly"]
    for field in ("map","nights","trials","training_workers","overrides","config","binary_sha256"):
        require(meta[field] == metadata["midday"][field], f"unpaired settings: {field}")
    binary = ROOT/"build/natural_study"
    require(digest(binary) == meta["binary_sha256"], "binary differs from the recorded executable")
    env = dict(os.environ, ATEN_CPU_CAPABILITY="default", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    settings = [str(meta[k]) for k in ("map","nights","training_workers","trials")]

    def native(mode, checkpoint, dest, *extra):
        subprocess.run([binary, mode, checkpoint, dest,*settings,*extra,*meta["overrides"]], cwd=ROOT,env=env,check=True)

    initial = out/"independent-initial.bin"
    native("init",initial,initial)
    for arm, case in cases.items():
        folder = out/arm
        folder.mkdir()
        same_payload(initial,case/"checkpoints/day-0-copies-1.bin")
        rerun = folder/"trained"
        native("train-long" if arm == "nightly" else "train-midday",initial,rerun)
        for file in ("resolved.txt","arms.csv","checkpoints.csv","evaluations.csv","trajectory.bin.gz"):
            same_payload(case/file,rerun/file)
        same_rows(case/"days.csv",rerun/"days.csv",exclude=TIMINGS)
        same_payload(case/"events.csv.gz",rerun/"events.csv")
        if arm == "midday":
            same_payload(case/"midday-updates.csv",rerun/"midday-updates.csv")
            first_update = read_rows(case/"midday-updates.csv")[0]
            require(first_update["midday_weights_before"] != first_update["midday_weights_after"],
                    "first midday update did not change its learners' weights")
        checkpoints = read_rows(case/"checkpoints.csv")
        trained_night = max(int(r["nights"]) for r in checkpoints)
        require(trained_night > 0,"short gate requires a checkpoint after learning")
        for r in checkpoints:
            night = r["nights"]
            file = f"checkpoints/day-{int(night)}-copies-1.bin"
            require(r["filename"] == file and r["copies"] == "1", "invalid checkpoint index")
            same_payload(case/file,rerun/file)
            replay = folder/f"frozen-{night}"
            native("replay",case/file,replay)
            same_rows(case/"evaluations.csv",replay/"evaluations.csv",night=night)
            same_rows(case/"events.csv.gz",replay/"events.csv",night=night)
            if int(night) == trained_night:
                frozen_channels(case, case/file, night, folder, meta, native)

    split = int(meta["config"]["time.ticks_per_day"])//2
    total, changed, sampled = boundary(cases["nightly"]/"trajectory.bin.gz", cases["midday"]/"trajectory.bin.gz",split,
                                       read_rows(cases["midday"] / "midday-updates.csv")[0])
    stock = out/"stock"
    cmd = [ROOT/"build/bean_talk","--config","data/default.ini","--out",stock]
    for override in [*meta["overrides"],f"run.seed={meta['map']}",f"run.days={meta['nights']}",
                     "balance.trees_per_predator=12","output.checksum_every_day=true"]:
        cmd.extend(["--set",override])
    subprocess.run(cmd,cwd=ROOT,env=env,check=True)
    (stock_days,) = stock.glob("*/days.csv")
    same_rows(cases["nightly"]/"days.csv",stock_days,columns=STOCK_FIELDS)
    print(f"PASS map {meta['map']}: common initial checkpoint and {split} identical ticks. At tick {split}, "
          f"{changed}/{total} policies changed on identical inputs and {sampled} sampled decisions differed. "
          "Both training replays, frozen channels, checkpoint heads, stock nightly parity and damaged traces verified.")


if __name__ == "__main__":
    main()
