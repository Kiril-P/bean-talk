"""T1 Config (docs/IMPLEMENTATION.md section 22).

`bean_talk --print-config` must give the same derived values as analysis/balance.py for
default, debug and every overlay in data/exp/. Run from the repo root:

    python3 tests/t1_config.py build/bean_talk
"""

import glob
import math
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
import balance  # noqa: E402

# balance.py name -> --print-config key
PAIRS = {
    "width": "derived.width",
    "trees": "world.tree_count",
    "ticks": "time.ticks_per_day",
    "start": "beans.start_count",
    "predators": "predators.start_count",
    "pred_speed": "predators.max_move",
    "eat": "predators.eat_ticks",
    "talk": "comm.range",
    "msg_bits": "comm.message_bits",
    "max_beans": "derived.max_beans",
    "id_bits": "derived.id_bits",
    "max_strip_ranks": "derived.max_strip_ranks",
    "d_avg": "derived.d_avg",
    "d_max": "derived.d_max",
    "trips": "derived.trips",
    "spacing": "derived.spacing",
}


def config_sets():
    sets = [["data/default.ini"], ["data/default.ini", "data/debug.ini"]]
    for overlay in sorted(glob.glob("data/exp/*.ini")):
        sets.append(["data/default.ini", overlay])
    return sets


def printed(binary, files):
    args = [binary]
    for f in files:
        args += ["--config", f]
    out = subprocess.run(args + ["--print-config"], capture_output=True, text=True, check=True)
    values = {}
    for line in out.stdout.splitlines():
        key, _, value = line.partition(" = ")
        values[key] = value.split(" ;")[0]
    return values


def main():
    binary = sys.argv[1]
    failures = 0
    for files in config_sets():
        expected = balance.derive(balance.read(files))
        got = printed(binary, files)
        checks_py = [p for _, p, _ in balance.checks(expected)]
        checks_cpp = [v == "ok" for k, v in got.items() if k.startswith("check.")]
        for name, key in PAIRS.items():
            if float(got[key]) != float(expected[name]) and not (
                    math.isnan(float(got[key])) and math.isnan(float(expected[name]))):
                print(f"FAIL {' + '.join(files)}: {name} python {expected[name]!r} vs C++ {got[key]}")
                failures += 1
        if checks_py != checks_cpp:
            print(f"FAIL {' + '.join(files)}: balance checks python {checks_py} vs C++ {checks_cpp}")
            failures += 1
    print("T1: all configs agree" if failures == 0 else f"T1: {failures} mismatches")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
