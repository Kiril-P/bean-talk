"""Re-run a saved held-out trial with full traces and verify its three channel interventions."""
import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from read_trajectory import TraceError, records


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(case, name):
    path = case / name
    stream = path.open("rt") if path.exists() else gzip.open(case / (name + ".gz"), "rt")
    with stream:
        return list(csv.DictReader(stream))


def exercise(path, expected, config):
    last = current = {}
    counts = dict(caught=0, pickups=0, deliveries=0, fruit_lost=0)
    listening = decisions = 0
    first = True
    for row in records(path):
        kind = row["kind"]
        if kind == "header":
            meta = row
            require(expected["channel"] in meta["provenance"], "missing intervention provenance")
        elif kind == "tick":
            require(row["roll_seed"] == int(expected["roll_seed"]), "wrong evaluation seed")
            if first:
                require(row["alive"] == int(expected["beans"]) and row["tick"] == 0, "wrong initial population")
                first = False
            last, current = current, {}
            tick = row
        elif kind == "decision":
            b = row["bean"]
            require(row["wire_before"] == (last[b]["broadcast"] if last else [0]*meta["message_bits"]),
                    "sender channel does not carry over")
            if last:
                require(b in last and last[b]["life"] == row["life"] and not last[b]["caught"], "life mismatch")
                listening += bool(row["heard"])
            for sender in row["heard"]:
                other = sender["bean"]
                if last:
                    prior = last[other]
                    require(prior["life"] == sender["life"] and prior["broadcast"] == sender["message"],
                            "heard bits differ from previous sender's broadcast")
                else:
                    require(not any(sender["message"]), "nonzero sunrise message")
            if row["caught"]:
                require(row["terminal"] and row["reward"] == 0 and not any(row["broadcast"]),
                        "incorrect catch transition")
            require(abs(sum(row["action_prob"]) - 1) < 1e-5, "invalid categorical head")
            require(all(0 <= x <= 1 for head in ("action_prob", "target_prob", "signal_prob") for x in row[head]),
                    "invalid policy probabilities")
            counts["caught"] += row["caught"]
            counts["pickups"] += row["picked"]
            counts["deliveries"] += row["delivered"]
            city = (meta["width"]//2,) * 2
            lost = (row["tick"]+1 == meta["ticks_per_day"] and row["carrying_after"] and row["position_after"] != city)
            counts["fruit_lost"] += bool(lost)
            current[b] = row
            decisions += 1
            if len(current) == tick["alive"]:
                deliveries = sum(r["delivered"] for r in current.values())
                weight = float(config["reward.teamwork_weight"])
                for r in current.values():
                    daily_loss = (float(config["reward.lost_at_day_end"])
                                  if r["tick"] + 1 == meta["ticks_per_day"] and r["carrying_after"]
                                  and r["position_after"] != city else 0)
                    own = r["picked"] * float(config["reward.pickup"]) + r["delivered"] * float(config["reward.delivery"])
                    reward = 0 if r["caught"] else (1-weight)*(own+daily_loss) + weight*deliveries/len(current)
                    require(math.isclose(reward, r["reward"], abs_tol=1e-12), "incorrect per-bean reward")
        elif kind == "dusk":
            for k, field in dict(caught="caught", pickups="fruit_picked", deliveries="fruit_delivered",
                                 fruit_lost="fruit_lost_day_end").items():
                require(counts[k] == row[field] == int(expected[k]), f"{k} differs from stored evaluation")
        elif kind == "night":
            raise ValueError("unexpected night in a frozen replay")
        elif kind == "end":
            require(row["days"] == 1 and row["decisions"] == decisions, "invalid footer")
    require(listening == int(expected["listening_decisions"]), "listener count differs")
    return decisions


def rejects(path):
    try:
        for _ in records(path, compact=True):
            pass
    except (TraceError, EOFError, gzip.BadGzipFile, struct.error):
        return
    raise ValueError("damaged archive accepted")


def check_damage(trace, folder):
    raw = gzip.decompress(trace.read_bytes())
    # Remove the mandatory E + 4-byte length + 24-byte counts, then recompress to
    # create a file with valid gzip CRC but uncertified data.
    require(raw[-29:-28] == b"E", "footer not found")
    damaged = folder / "damaged.gz"
    damaged.write_bytes(gzip.compress(raw[:-29]))
    rejects(damaged)
    damaged.write_bytes(trace.read_bytes()[:-4])
    rejects(damaged)
    # A NaN in the first observation is scientific corruption even if gzip CRC is valid.
    header_bytes = struct.unpack_from("<I", raw, 9)[0]
    meta = next(records(trace))
    first_tick = 8 + 5 + header_bytes
    require(raw[first_tick:first_tick+1] == b"T", "first tick missing")
    offset = (first_tick + 5 + struct.calcsize("<iiiQ") + 16 * meta["tree_count"] +
              28 * meta["pred_start_count"] + struct.calcsize("<iQ4i6BIiid") + 3 * meta["message_bits"])
    corrupt = bytearray(raw)
    struct.pack_into("<f", corrupt, offset, math.nan)
    damaged.write_bytes(gzip.compress(corrupt, compresslevel=1))
    rejects(damaged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/natural_study")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="config overrides for local runs without manifest")
    args = parser.parse_args()
    case = args.case.resolve()
    manifest = case / "manifest.json"
    cfg = dict(line.strip().split(" = ", 1) for line in (case / "resolved.txt").read_text().splitlines())
    overrides = json.loads(manifest.read_text())["overrides"] if manifest.exists() else args.overrides
    evals = [r for r in table(case, "evaluations.csv") if
             r["copies"] == "1" and r["layout"] == "heldout" and r["trial"] == "1"]
    night = max(int(r["nights"]) for r in evals)
    ckpts = [r for r in table(case, "checkpoints.csv") if int(r["nights"]) == night and r["copies"] == "1"]
    require(len(ckpts) == 1, "checkpoint index not unique")
    source = case / ckpts[0]["filename"]
    results = {}
    env = dict(os.environ, ATEN_CPU_CAPABILITY="default", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory() as temp:
        for channel in ("intact", "mute", "shuffle"):
            expected = [r for r in evals if int(r["nights"]) == night and r["channel"] == channel]
            require(len(expected) == 1, "missing or duplicated evaluation row")
            trace = Path(temp) / (channel + ".gz")
            cmd = [str(args.binary.resolve()), "replay-trace", str(source), str(trace), cfg["run.seed"],
                   cfg["run.days"], "1", "1", "heldout", "1", channel, *overrides]
            subprocess.run(cmd, check=True, env=env, cwd=ROOT)
            results[channel] = exercise(trace, expected[0], cfg)
            if channel == "intact":
                before = trace.read_bytes()
                duplicate = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True)
                require(duplicate.returncode != 0 and trace.read_bytes() == before, "duplicate overwrote trace")
                check_damage(trace, Path(temp))
    print(f"PASS frozen held-out trial 1, checkpoint {night}, decisions {results}")


if __name__ == "__main__":
    main()
