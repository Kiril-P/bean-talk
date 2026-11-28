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


def run(binary, out, seed):
    subprocess.run([binary, "--config", "data/default.ini", "--config", "data/debug.ini",
                    "--set", f"run.seed={seed}", "--out", out],
                   check=True, capture_output=True)
    (folder,) = glob.glob(os.path.join(out, "*"))
    return folder


def main():
    binary = sys.argv[1]
    failed = 0
    for seed in (2, 5):  # seeds whose day-0 colony survives, so more than one day runs
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            fa, fb = run(binary, a, seed), run(binary, b, seed)
            for name in ("days.csv", "comm.csv", "final_weights_hash.txt"):
                same = filecmp.cmp(os.path.join(fa, name), os.path.join(fb, name), shallow=False)
                print(f"[{'ok' if same else 'FAIL'}] seed {seed}: {name}")
                failed += not same
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
