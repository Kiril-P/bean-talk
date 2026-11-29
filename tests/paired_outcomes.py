"""analysis/paired.py pairs runs by seed, refuses runs that are not comparable, and
computes the daily outcome metrics on synthetic run folders.

    python3 tests/paired_outcomes.py     (from the repo root)
"""

import csv
import json
import os
import subprocess
import sys
import tempfile

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis", "paired.py")
HEADER = ["day", "beans_start", "caught", "fruit_picked", "fruit_delivered", "fruit_lost_day_end",
          "fed", "starved", "births", "beans_end", "trips_mean", "reward_mean",
          "message_ones_frac", "weights_hash"]

failures = 0


def check(ok, what):
    global failures
    print(f"[{'ok' if ok else 'FAIL'}] {what}")
    failures += not ok


def make_run(root, name, seed, rows, days=4, sha="abc1234", dirty=False, extinct=None,
             days_run=None, extra=None, max_beans=100):
    """rows: (beans_start, fruit_delivered, beans_end) per day."""
    path = os.path.join(root, name)
    os.makedirs(path)
    cfg = {"run.name": name, "run.seed": seed, "run.days": days, "derived.max_beans": max_beans,
           "output.dir": path, "comm.beans_talk": True}
    cfg.update(extra or {})
    meta = {"git_sha": sha, "git_dirty": dirty, "days_run": len(rows) if days_run is None else days_run,
            "extinct_on_day": extinct, "config": cfg}
    with open(os.path.join(path, "run.json"), "w") as f:
        json.dump(meta, f)
    with open(os.path.join(path, "days.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for d, (bs, fd, be) in enumerate(rows):
            w.writerow([d, bs, 0, 0, fd, 0, 0, 0, 0, be, 0, 0, 0, ""])
    return path


def run(root, control, treatment, *flags):
    out = os.path.join(root, "out")
    p = subprocess.run([sys.executable, SCRIPT, "--control", *control, "--treatment", *treatment,
                        "--out", out, "--control-label", "frozen", "--treatment-label", "train",
                        "--no-plot", *flags], capture_output=True, text=True)
    return p, out


def rejects(name, build, *flags):
    with tempfile.TemporaryDirectory() as root:
        c, t = build(root)
        p, _ = run(root, c, t, *flags)
        check(p.returncode != 0 and "error:" in p.stderr, f"{name}: rejected ({p.stderr.strip()[:90]})")
        return p


OK_ROWS = [(10, 20, 10), (10, 30, 10), (10, 10, 10), (10, 40, 10)]


def happy():
    with tempfile.TemporaryDirectory() as root:
        # seed 1: treatment dies on day 2; seed 2: both survive.
        c1 = make_run(root, "c1", 1, OK_ROWS)
        c2 = make_run(root, "c2", 2, [(10, 10, 10), (10, 20, 10), (10, 30, 10), (10, 40, 10)])
        t1 = make_run(root, "t1", 1, [(10, 30, 10), (10, 30, 5), (5, 0, 0)], extinct=2,
                      extra={"comm.beans_talk": False})
        t2 = make_run(root, "t2", 2, [(10, 20, 20), (20, 40, 20), (20, 60, 20), (20, 80, 20)],
                      extra={"comm.beans_talk": False})
        p, out = run(root, [c1, c2], [t1, t2])
        check(p.returncode == 0, f"happy path exits 0 ({p.stderr.strip()[:90]})")
        with open(os.path.join(out, "daily.csv")) as f:
            rows = list(csv.DictReader(f))
        check(len(rows) == 4, "one daily row per run.days")
        r = rows[0]
        check(float(r["survival_train"]) == 1.0 and float(r["survival_frozen"]) == 1.0, "day 0: both groups fully alive")
        # day 0 fruit/bean: control (2, 1) mean 1.5; treatment (3, 2) mean 2.5; diffs 1, 1.
        check(float(r["fruit_per_bean_frozen"]) == 1.5 and float(r["fruit_per_bean_train"]) == 2.5, "day 0: fruit per bean means")
        check(float(r["fruit_diff_mean"]) == 1.0 and float(r["fruit_diff_sd"]) == 0.0, "day 0: diff mean and sd")
        check(r["pairs_both_alive"] == "2", "day 0: two pairs both alive")
        r = rows[1]
        check(float(r["survival_train"]) == 1.0 and float(r["beans_train"]) == 12.5, "day 1: train beans (5+20)/2")
        r = rows[2]
        check(float(r["survival_train"]) == 0.5 and float(r["survival_frozen"]) == 1.0, "day 2: survival drops after extinction")
        check(float(r["beans_train"]) == 10.0 and float(r["ceiling_frac_train"]) == 0.1, "day 2: dead run counts as 0 beans, ceiling_frac")
        # extinction day: seed 1 treatment has beans_start 5 and 0 fruit, so it still counts as a pair.
        check(r["pairs_both_alive"] == "2", "day 2: extinction day itself still has beans_start > 0")
        r = rows[3]
        check(r["pairs_both_alive"] == "1", "day 3: only the both-alive pair counts")
        check(float(r["fruit_per_bean_train"]) == 4.0 and float(r["fruit_per_bean_frozen"]) == 4.0, "day 3: fruit uses seed 2 only")
        check(float(r["fruit_diff_mean"]) == 0.0 and r["fruit_diff_sd"] == "", "day 3: sd empty for n=1")
        check(float(r["survival_train"]) == 0.5, "day 3: extinct run stays dead")
        with open(os.path.join(out, "summary.txt")) as f:
            s = f.read()
        check("comm.beans_talk: true -> false" in s, "summary reports the config difference")
        check("seeds: 1, 2" in s and "abc1234" in s, "summary lists seeds and commit")
        check("final-day survival: frozen 1.000, train 0.500" in s, "summary final-day survival")
        check("pairs per day: 1 to 2" in s, "summary n range")
        check("run.seed" not in s and "output." not in s, "ignored keys are not reported as differences")


def errors():
    def pair(root, **t_kw):
        c = [make_run(root, "c1", 1, OK_ROWS), make_run(root, "c2", 2, OK_ROWS)]
        t = [make_run(root, "t1", 1, OK_ROWS, **t_kw), make_run(root, "t2", 2, OK_ROWS)]
        return c, t

    rejects("unmatched seed", lambda r: ([make_run(r, "c1", 1, OK_ROWS)], [make_run(r, "t3", 3, OK_ROWS)]))
    rejects("duplicate seed", lambda r: ([make_run(r, "c1", 1, OK_ROWS), make_run(r, "c1b", 1, OK_ROWS)],
                                         [make_run(r, "t1", 1, OK_ROWS)]))
    rejects("truncated run", lambda r: ([make_run(r, "c1", 1, OK_ROWS)],
                                          [make_run(r, "t1", 1, OK_ROWS[:2])]))
    rejects("mixed git_sha", lambda r: pair(r, sha="def5678"))
    with tempfile.TemporaryDirectory() as root:
        c, t = pair(root, sha="def5678")
        p, out = run(root, c, t, "--allow-mixed-commits")
        with open(os.path.join(out, "summary.txt")) as f:
            s = f.read()
        check(p.returncode == 0 and "warning" in p.stderr and "MIXED COMMITS" in s, "mixed sha accepted with the flag, warned and recorded")
    rejects("dirty run", lambda r: pair(r, dirty=True))
    rejects("inconsistent config difference", lambda r: (
        [make_run(r, "c1", 1, OK_ROWS), make_run(r, "c2", 2, OK_ROWS)],
        [make_run(r, "t1", 1, OK_ROWS, extra={"comm.beans_talk": False}), make_run(r, "t2", 2, OK_ROWS)]))
    rejects("mismatched run.days", lambda r: ([make_run(r, "c1", 1, OK_ROWS)],
                                            [make_run(r, "t1", 1, OK_ROWS[:3], days=3)]))
    rejects("extinct_on_day not matching last row", lambda r: ([make_run(r, "c1", 1, OK_ROWS)],
                                                             [make_run(r, "t1", 1, OK_ROWS, extinct=3)]))
    rejects("days_run disagrees with rows", lambda r: ([make_run(r, "c1", 1, OK_ROWS)],
                                                     [make_run(r, "t1", 1, OK_ROWS, days_run=5)]))
    rejects("missing run folder", lambda r: ([make_run(r, "c1", 1, OK_ROWS)], [os.path.join(r, "nope")]))


happy()
errors()
sys.exit(1 if failures else 0)
