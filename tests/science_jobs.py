"""The science job arrays in slurm/ run what they claim: every array task gives a config
the simulation accepts, every seed runs in every condition exactly once, and the
conditions differ only in the experiment's own key (docs/IMPLEMENTATION.md section 19).
Uses each script's DRY_RUN=1 mode, so nothing is simulated.

    python3 tests/science_jobs.py build/bean_talk     (from the repo root)
"""

import os
import subprocess
import sys

failures = 0

# script -> (conditions in array order, the keys that may differ from condition 0)
JOBS = {
    "slurm/33_comm.sbatch": (["comm-notalk", "comm-talk"], {"comm.beans_talk"}),
}
IGNORED = {"run.name", "run.seed"}
# script -> config values every task must resolve to (analysis/comm.py needs every tick logged)
REQUIRED = {
    "slurm/33_comm.sbatch": {"output.comm_log_every": "1"},
}


def check(ok, what):
    global failures
    print(f"[{'ok' if ok else 'FAIL'}] {what}")
    failures += not ok


def dry_run(script, index, seeds):
    env = dict(os.environ, DRY_RUN="1", SLURM_ARRAY_TASK_ID=str(index), SEEDS=str(seeds))
    return subprocess.run(["bash", script], capture_output=True, text=True, env=env)


def resolved_config(binary, args):
    r = subprocess.run([binary, *args, "--print-config"], capture_output=True, text=True)
    if r.returncode != 0:
        return None, r.stderr.strip()
    cfg = {}
    for line in r.stdout.splitlines():
        key, sep, value = line.partition(" = ")
        if sep:
            cfg[key.strip()] = value.strip()
    return cfg, ""


def check_job(binary, script, conditions, keys, seeds):
    tag = f"{script} SEEDS={seeds}"
    runs = {}  # (name, seed) -> config
    for i in range(len(conditions) * seeds):
        r = dry_run(script, i, seeds)
        if r.returncode != 0:
            check(False, f"{tag} task {i} dry run: {r.stderr.strip()}")
            continue
        cfg, err = resolved_config(binary, r.stdout.splitlines())
        if cfg is None:
            check(False, f"{tag} task {i} config rejected by bean_talk: {err}")
            continue
        key = (cfg.get("run.name"), cfg.get("run.seed"))
        check(key not in runs, f"{tag} task {i} is a new run {key}")
        for k, v in REQUIRED.get(script, {}).items():
            check(cfg.get(k) == v, f"{tag} task {i}: {k} = {cfg.get(k)}, required {v}")
        runs[key] = cfg

    want = {(c, str(s)) for c in conditions for s in range(1, seeds + 1)}
    check(set(runs) == want, f"{tag}: every condition runs seeds 1..{seeds} exactly once")

    for name in conditions[1:]:
        for s in range(1, seeds + 1):
            a, b = runs.get((conditions[0], str(s))), runs.get((name, str(s)))
            if a is None or b is None:
                continue
            diff = {k for k in set(a) | set(b) if k not in IGNORED and a.get(k) != b.get(k)}
            if diff != keys:
                check(False, f"{tag}: {name} seed {s} differs from {conditions[0]} in {sorted(diff)}, "
                             f"expected {sorted(keys)}")
                break
        else:
            check(True, f"{tag}: {name} differs from {conditions[0]} only in {sorted(keys)}")

    r = dry_run(script, len(conditions) * seeds, seeds)
    check(r.returncode != 0, f"{tag}: an array index past the last task is rejected")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python3 tests/science_jobs.py <path to bean_talk>")
    binary = sys.argv[1]
    for script, (conditions, keys) in JOBS.items():
        for seeds in (10, 3):  # the default, and a non-default count via SEEDS
            check_job(binary, script, conditions, keys, seeds)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
