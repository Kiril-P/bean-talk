"""Run both fruit distributions for one independently trained, paired simulation map."""
import argparse
import fcntl
import gzip
import hashlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

from check_long import ECOLOGIES, certify, check_ecology, check_map, schedule
from check_natural import digest, require, resolved_config
from run_natural import read_rows, timestamp


REPO = Path(__file__).resolve().parents[1]
FRUIT_KEY = 'world.fruit_distribution'


def main(*, arms=None, map_check=check_map, arm_check=check_ecology, archive_check=None,
         experiment='long-natural-communication', description=__doc__):
    if arms is None:
        arms = {eco:(eco,'train-long') for eco in ECOLOGIES}
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--binary', type=Path, default=REPO / 'build/natural_study')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--map', type=int, required=True)
    p.add_argument('--nights', type=int, default=300)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--trials', type=int, default=10)
    p.add_argument('--set', dest='overrides', action='append', default=[])
    a = p.parse_args()
    require(0 < a.map <= 2**32-1 and 1 <= a.nights <= 300 and 1 <= a.trials <= 99 and 1 <= a.workers <= 16,
            'invalid map, horizon, workers or trials')
    keys = [v.partition('=')[0] for v in a.overrides]
    require(len(keys) == len(set(keys)) and all('=' in v for v in a.overrides) and
            not set(keys) & {FRUIT_KEY, 'run.seed', 'run.days', 'balance.trees_per_predator'}, 'invalid or redundant override')
    binary = a.binary.resolve()
    revision = subprocess.check_output(['git', '-C', REPO, 'rev-parse', 'HEAD'], text=True).strip()
    short, dirty = subprocess.check_output([binary, 'version'], text=True).split()
    require(dirty == 'clean' and revision.startswith(short), 'binary must match the clean checked-out study revision')
    binary_hash = digest(binary)
    root = a.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    attempts, cache = root / '.attempts', root / '.initial'
    for path in (attempts, cache):
        path.mkdir(exist_ok=True)
    run_key = hashlib.sha256(json.dumps([experiment,revision,binary_hash,a.nights,a.trials,a.workers,a.overrides]).encode()).hexdigest()[:20]
    pending = attempts / f'map-{a.map}-{run_key}'
    target = root / f'map-{a.map}'
    def checked(directory):
        results = map_check(directory, a.map, a.nights, a.trials, revision)
        for arm, (meta, *_) in results.items():
            eco, _ = arms[arm]
            require(meta['binary_sha256'] == binary_hash and meta['training_workers'] == a.workers and
                    meta['overrides'] == [*a.overrides, f'{FRUIT_KEY}={eco}'], 'existing run has different settings')
    # Native initialization and each completed ecology survive an interrupted job.
    # Map promotion is atomic and serialized across retries for the same seed.
    with (cache / f'{a.map}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            checked(target)
            print(f'PASS existing map {target}', flush=True)
            return
        pending.mkdir(exist_ok=True)
        for arm, (eco, native_mode) in arms.items():
            if (pending / arm).exists():
                continue
            work = Path(tempfile.mkdtemp(prefix=f'{a.map}-{arm}-', dir=attempts))
            overrides = [*a.overrides, f'{FRUIT_KEY}={eco}']
            initial = cache / f'{a.map}-{run_key}-{eco}.bin'
            args = [str(a.map), str(a.nights), str(a.workers), str(a.trials), *overrides]
            def native(mode, destination):
                command = [str(binary), mode, str(initial), str(destination), *args]
                print('+', *command, flush=True)
                subprocess.run(command, cwd=REPO, check=True)
            start = timestamp()
            if not initial.exists():
                native('init', initial)
            native(native_mode, work)
            events = work / 'events.csv'
            with events.open('rb') as src, gzip.open(work / 'events.csv.gz', 'wb', compresslevel=4) as dst:
                shutil.copyfileobj(src, dst)
            events.unlink()
            config, _ = resolved_config(work / 'resolved.txt')
            initial_row = next(r for r in read_rows(work / 'checkpoints.csv') if r['nights'] == '0')
            meta = dict(format_version=1, experiment=experiment, ecology=eco, copies=[1],
                        map=a.map, nights=a.nights, checkpoints=schedule(a.nights), trials=a.trials,
                        initial_weights_hash=initial_row['weights_hash'], training_workers=a.workers,
                        revision=revision, binary_sha256=binary_hash, config=config, overrides=overrides,
                        host=socket.gethostname(), job=os.getenv('SLURM_JOB_ID','local'), started=start, finished=timestamp())
            if arm != eco:
                meta['training_schedule'] = arm
            (work / 'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
            if archive_check is None:
                certify(work, meta)
            else:
                certify(work, meta, archive_check)
            with (work / 'checksums.sha256').open('w') as stream:
                for path in sorted(work.rglob('*')):
                    if path.is_file() and path.name != 'checksums.sha256':
                        stream.write(f'{digest(path)}  {path.relative_to(work)}\n')
            arm_check(work, arm, a.map, a.nights, a.trials, revision)
            work.rename(pending / arm)
        checked(pending)
        pending.rename(target)
        print(f'PASS {target}', flush=True)


if __name__ == '__main__':
    main()
