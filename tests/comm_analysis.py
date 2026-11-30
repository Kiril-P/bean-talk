"""analysis/comm.py computes the message metrics (speaker MI with the t-1 pairing,
follow rate, spread, grouping) on synthetic run folders with known answers, and refuses
runs it cannot analyse correctly.

    python3 tests/comm_analysis.py     (from the repo root)
"""

import csv
import json
import math
import os
import random
import subprocess
import sys
import tempfile

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis", "comm.py")
HEADER = ["day", "tick", "bean", "x", "y", "carrying", "in_city", "nearest_tree", "nearest_tree_fruit",
          "predators_seen", "action_type", "target_id", "target_valid", "message_hex", "heard_ids"]
DEFAULTS = {"x": 0, "y": 0, "carrying": 0, "in_city": 0, "nearest_tree": 0, "nearest_tree_fruit": 0,
            "predators_seen": 0, "action_type": 1, "target_id": 0, "target_valid": 0,
            "message_hex": "0000", "heard_ids": ""}

failures = 0


def check(ok, what):
    global failures
    print(f"[{'ok' if ok else 'FAIL'}] {what}")
    failures += not ok


def make_run(root, name, days, seed=1, sha="abc1234", dirty=False, every=1, tree_count=5,
             type_bit=True, index_bits=3, radius=1):
    """days: one list per day of ticks; a tick is a list of row dicts (column names, 'bean' required)."""
    path = os.path.join(root, name)
    os.makedirs(path)
    cfg = {"run.name": name, "run.seed": seed, "world.tree_count": tree_count, "ids.type_bit": type_bit,
           "derived.index_bits": index_bits, "predators.catch_radius": radius,
           "output.comm_log_every": every, "comm.message_bits": 16}
    with open(os.path.join(path, "run.json"), "w") as f:
        json.dump({"git_sha": sha, "git_dirty": dirty, "config": cfg}, f)
    with open(os.path.join(path, "comm.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for d, ticks in enumerate(days):
            for t, rows in enumerate(ticks):
                for r in rows:
                    full = dict(DEFAULTS, day=d, tick=t, **r)
                    w.writerow(full[c] for c in HEADER)
    return path


def run(root, control, treatment=None, *flags):
    out = os.path.join(root, "out")
    cmd = [sys.executable, SCRIPT, "--control", *control, "--out", out, "--control-label", "notalk",
           "--no-plot"]
    if treatment:
        cmd += ["--treatment", *treatment, "--treatment-label", "talk"]
    cmd += flags  # last, so a flag can override a default above
    return subprocess.run(cmd, capture_output=True, text=True), out


def daily(out):
    with open(os.path.join(out, "daily.csv")) as f:
        return list(csv.DictReader(f))


def one_day(root, name, ticks, **kw):
    p = make_run(root, name, [ticks], **kw)
    proc, out = run(root, [p])
    check(proc.returncode == 0, f"{name}: exits 0 ({proc.stderr.strip()[:90]})")
    return daily(out)[0] if proc.returncode == 0 else {}


def signal_fixture(rng, beans, nticks, message):
    """Trees redraw every tick; message(tree_prev, tree_now, rng) builds the message at each tick."""
    trees = [[rng.randrange(5) for _ in range(beans)] for _ in range(nticks)]
    ticks = []
    for t in range(nticks):
        ticks.append([{"bean": b, "nearest_tree": trees[t][b],
                       "message_hex": message(trees[t - 1][b] if t else None, trees[t][b], rng)}
                      for b in range(beans)])
    return ticks


def speaker_mi():
    rng = random.Random(7)
    with tempfile.TemporaryDirectory() as root:
        # The message at t encodes the tree sensed at t-1 and says nothing about the tree at t
        # (trees redraw every tick), so only the t-1 pairing finds the signal.
        r = one_day(root, "lagged", signal_fixture(rng, 20, 40, lambda prev, now, g: f"{prev or 0:04x}"))
        h = float(r["h_tree"])
        check(r["speaker_n"] == str(20 * 39), "planted: pairs are beans x (ticks - 1), tick 0 skipped")
        check(abs(float(r["mi"]) - h) < 1e-9 and h > 2.0, f"planted: MI equals tree entropy ({h:.3f} bits)")
        check(float(r["mi_excess"]) > 1.0 and float(r["mi_p"]) < 0.05, "planted: excess clearly above the shuffle, p < 0.05")

    with tempfile.TemporaryDirectory() as root:
        r = one_day(root, "random", signal_fixture(rng, 20, 40, lambda prev, now, g: f"{g.randrange(16):04x}"))
        check(abs(float(r["mi_excess"])) < 0.03, f"random messages: excess near 0 ({float(r['mi_excess']):+.4f}), raw MI {float(r['mi']):.3f} is bias")

    with tempfile.TemporaryDirectory() as root:
        r = one_day(root, "constant", signal_fixture(rng, 20, 40, lambda prev, now, g: "ffff"))
        check(float(r["mi"]) == 0.0 and float(r["mi_excess"]) == 0.0 and float(r["mi_p"]) == 1.0,
              "constant message: MI exactly 0, p = 1")

    with tempfile.TemporaryDirectory() as root:
        # Outside the City only, and never the no-tree value -1.
        ticks = [[{"bean": 0, "nearest_tree": 2, "in_city": 1, "message_hex": "0001"},
                  {"bean": 1, "nearest_tree": -1, "message_hex": "0002"}],
                 [{"bean": 0, "message_hex": "0001"}, {"bean": 1, "message_hex": "0002"}]]
        r = one_day(root, "excluded", ticks)
        check(r["speaker_n"] == "0" and r["mi"] == "" and r["mi_p"] == "", "in-City and tree -1 speakers excluded; empty cells when no samples")


def follow_rows():
    t0 = [{"bean": 0, "nearest_tree": 9}, {"bean": 1, "nearest_tree": 2}, {"bean": 2, "nearest_tree": 3},
          {"bean": 3, "nearest_tree": -1}, {"bean": 4}, {"bean": 5}, {"bean": 6}, {"bean": 7},
          {"bean": 8, "action_type": 2, "target_id": 1, "target_valid": 1, "heard_ids": "1"}]  # tick 0: skipped
    goto = {"action_type": 2, "target_valid": 1}
    t1 = [dict(bean=0, target_id=2, heard_ids="1", **goto),        # speaker 1 sensed tree 2: follows
          dict(bean=1, target_id=4, heard_ids="0", **goto),        # speaker 0 sensed tree 9: no
          dict(bean=2, target_id=2, heard_ids="0;1", **goto),      # speaker 1 matches: follows
          dict(bean=3, target_id=4, heard_ids="3", **goto),        # speaker sensed -1: never a match
          dict(bean=4, target_id=9, heard_ids="0", **goto),        # 9 is a tree only without the type bit
          dict(bean=5, target_id=2, heard_ids="", **goto),         # heard nobody: excluded
          dict(bean=6, target_id=2, heard_ids="1", action_type=2, target_valid=0),  # invalid target
          dict(bean=7, target_id=2, heard_ids="1", action_type=1, target_valid=1)]  # not GO_TO
    return [t0, t1]


def follow():
    with tempfile.TemporaryDirectory() as root:
        # 12 trees, 3 index bits: with the type bit only IDs 0..7 are trees, so 9 is not.
        r = one_day(root, "follow-typebit", follow_rows(), tree_count=12, type_bit=True, index_bits=3)
        check(r["follow_n"] == "4" and float(r["follow_rate"]) == 0.5, "follow: 2 of 4 follow (type bit: ID 9 not a tree)")
        r = one_day(root, "follow-notype", follow_rows(), tree_count=12, type_bit=False)
        check(r["follow_n"] == "5" and float(r["follow_rate"]) == 0.6, "follow: 3 of 5 without the type bit (ID 9 is tree 9)")


def geometry():
    goto = {"action_type": 2, "target_valid": 1}
    t0 = [dict(bean=0, x=0, y=0, target_id=1, **goto), dict(bean=1, x=1, y=1, target_id=1, **goto),
          dict(bean=2, x=5, y=5, target_id=1, **goto), dict(bean=3, x=9, y=9, target_id=2, **goto),
          dict(bean=4, x=0, y=0, in_city=1)]  # in the City: not grouped, not a neighbour
    t1 = [dict(bean=b, x=3 * b, y=3 * b, target_id=b + 1, **goto) for b in range(4)]
    t2 = [dict(bean=0, x=0, y=0, target_id=1, **goto)]
    with tempfile.TemporaryDirectory() as root:
        r = one_day(root, "geometry", [t0, t1, t2])
        e0 = -(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25)) / 2
        check(abs(float(r["spread_entropy"]) - (e0 + 1.0) / 2) < 1e-12 and r["spread_ticks"] == "2",
              "spread: normalized entropy of [1,1,1,2] and [1,2,3,4], one-bean tick skipped")
        check(abs(float(r["spread_crowding"]) - 0.75) < 1e-12, "spread: crowding (3*2/4 = 1.5 and 0) averages 0.75")
        check(abs(float(r["grouping"]) - 0.5 / 3) < 1e-12 and r["grouping_ticks"] == "3",
              "grouping: 2 of 4 beans grouped (Chebyshev <= 1, in-City ignored), 0, 0 -> mean 1/6")
    with tempfile.TemporaryDirectory() as root:
        r = one_day(root, "radius", [t0], radius=4)
        check(float(r["grouping"]) == 1.0, "grouping: radius 4 chains (0,0),(1,1),(5,5),(9,9) so all 4 are grouped")


def groups_and_errors():
    rng = random.Random(3)
    with tempfile.TemporaryDirectory() as root:
        talk = signal_fixture(rng, 10, 20, lambda prev, now, g: f"{prev or 0:04x}")
        quiet = signal_fixture(rng, 10, 20, lambda prev, now, g: "0000")
        c = make_run(root, "c1", [quiet, quiet], seed=1)
        t = make_run(root, "t1", [talk, talk], seed=1)
        p, out = run(root, [c], [t], "--shuffles", "50")
        check(p.returncode == 0 and len(daily(out)) == 4, f"two groups: one daily row per run and day ({p.stderr.strip()[:90]})")
        with open(os.path.join(out, "summary.txt")) as f:
            s = f.read()
        check("talk - notalk:" in s and "n run-days 2" in s, "summary has per-label means and the treatment-minus-control block")
        check([r["label"] for r in daily(out)] == ["notalk"] * 2 + ["talk"] * 2, "daily.csv labels each row")

    def rejects(name, build, *flags, needle="error:"):
        with tempfile.TemporaryDirectory() as root:
            c, t = build(root)
            p, _ = run(root, c, t, *flags)
            check(p.returncode != 0 and needle in p.stderr, f"{name}: rejected ({p.stderr.strip()[:100]})")

    ok = [[{"bean": 0}], [{"bean": 0}]]
    rejects("comm_log_every = 10", lambda r: ([make_run(r, "c1", [ok], every=10)], None), needle="comm_log_every")
    rejects("mixed git_sha", lambda r: ([make_run(r, "c1", [ok])], [make_run(r, "t1", [ok], sha="def5678")]))
    rejects("dirty tree", lambda r: ([make_run(r, "c1", [ok], dirty=True)], None))
    rejects("missing comm.csv", lambda r: ([os.path.join(make_run(r, "c1", [ok]), "..", "nope")], None))
    with tempfile.TemporaryDirectory() as root:
        c, t = [make_run(root, "c1", [ok])], [make_run(root, "t1", [ok], sha="def5678")]
        p, out = run(root, c, t, "--allow-mixed-commits")
        with open(os.path.join(out, "summary.txt")) as f:
            check(p.returncode == 0 and "warning" in p.stderr and "MIXED COMMITS" in f.read(), "mixed sha accepted with the flag, warned and recorded")

    def malformed(root):
        p = make_run(root, "c1", [ok])
        with open(os.path.join(p, "comm.csv"), "a") as f:
            f.write("0,1,0,0,0,0,0,x,0,0,1,0,0,0000,\n")
        return [p], None
    rejects("malformed row", malformed, needle="c1")
    rejects("treatment labels equal", lambda r: ([make_run(r, "c1", [ok])], [make_run(r, "t1", [ok])]),
            "--treatment-label", "notalk")


speaker_mi()
follow()
geometry()
groups_and_errors()
sys.exit(1 if failures else 0)
