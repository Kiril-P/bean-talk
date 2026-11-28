"""T7 Balance (docs/IMPLEMENTATION.md section 22): every config in data/ passes
analysis/balance.py. Run from the repo root: python3 tests/t7_balance.py"""

import glob
import subprocess
import sys

sets = [["data/default.ini"], ["data/default.ini", "data/debug.ini"]]
sets += [["data/default.ini", f] for f in sorted(glob.glob("data/exp/*.ini"))]

failed = 0
for files in sets:
    r = subprocess.run([sys.executable, "analysis/balance.py", *files], capture_output=True, text=True)
    status = "ok" if r.returncode == 0 else "FAIL"
    print(f"[{status}] {' + '.join(files)}")
    if r.returncode != 0:
        print(r.stdout)
        failed += 1
sys.exit(1 if failed else 0)
