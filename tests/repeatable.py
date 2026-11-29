"""Same binary, same config, run twice: days.csv, comm.csv and the final weights hash
must be byte-identical. This is the serial half of T2 (docs/IMPLEMENTATION.md 20.1); the
thread and rank variants (T2a-d) are added at M3 and M4.

    python3 tests/repeatable.py build/bean_talk
"""

import filecmp
import glob
import os
import subprocess
import sys
import tempfile


def start(binary, out, seed):
    return subprocess.Popen([binary, "--config", "data/default.ini", "--config",
                             "data/debug.ini", "--set", f"run.seed={seed}",
                             # a short instinct: its code path is still repeated (T8 tests it)
                             "--set", "instinct.steps=50", "--out", out],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def folder(proc, out):
    if proc.wait() != 0:
        sys.exit(f"bean_talk failed with exit code {proc.returncode}")
    (f,) = glob.glob(os.path.join(out, "*"))
    return f


def main():
    binary = sys.argv[1]
    failed = 0
    for seed in (2, 5):  # seeds checked; with the instinct, colonies outlive day 0
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            # The two runs of a seed go side by side (each starts with the instinct).
            pa, pb = start(binary, a, seed), start(binary, b, seed)
            fa, fb = folder(pa, a), folder(pb, b)
            for name in ("days.csv", "comm.csv", "final_weights_hash.txt"):
                same = filecmp.cmp(os.path.join(fa, name), os.path.join(fb, name), shallow=False)
                print(f"[{'ok' if same else 'FAIL'}] seed {seed}: {name}")
                failed += not same
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
