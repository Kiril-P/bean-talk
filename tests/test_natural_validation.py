"""Exercise the result gate with quiet, extinct, incomplete, corrupt and mixed-map runs."""
import argparse
import csv
import gzip
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stdout

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import check_natural as check


def table(path, fields, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def seal(path):
    files = [p for p in path.rglob("*") if p.is_file() and p.name != "checksums.sha256"]
    (path / "checksums.sha256").write_text("".join(
        f"{check.digest(p)}  {p.relative_to(path)}\n" for p in sorted(files)))


def fixture(path, seed, extinct=False):
    path.mkdir()
    (path / "checkpoints").mkdir()
    cfg = {"run.seed":seed, "run.days":1, "comm.beans_talk":True, "comm.ablation":"none",
           "predators.start_count":3, "time.ticks_per_day":2, "beans.start_count":1,
           "derived.max_beans":1, "world.tree_count":2, "brain.memory_units":1, "comm.message_bits":1}
    (path / "resolved.txt").write_text("".join(f"{k} = {json.dumps(v) if not isinstance(v,str) else v}\n" for k,v in cfg.items()))
    config_hash = check.resolved_config(path / "resolved.txt")[1]
    weights = "00000000000000ef"
    meta = dict(copies=[1,4,16], checkpoints=[0,1], trials=1, map=seed, nights=1, training_workers=2,
                revision="a"*40, config=cfg, initial_weights_hash=weights)
    (path / "manifest.json").write_text(json.dumps(meta))
    arms, days, snapshots, evals = [], [], [], []
    for copies in meta["copies"]:
        live = int(not(extinct and copies == 16))
        common = dict(map=seed,copies=copies)
        arms.append(dict(**common,days_run=1,beans_end=live,weights_hash=weights))
        days.append(dict(**common,day=0,beans_start=1,caught=1-live,fruit_picked=1,fruit_delivered=live,
                         starved=0,births=0,beans_end=live,fed=live,trained_ticks=2*copies*live,
                         trained_episodes=copies*live,truncated_episodes=0,rollout_seconds=0.2,
                         training_seconds=.02,weights_hash=weights))
        for night in range(1+live):
            path_rel=f"checkpoints/day-{night}-copies-{copies}.bin"
            blob=struct.pack("<7QiQi",0x42544e4154555231,seed,config_hash,1,2,3,1,night,1,1)
            blob+=bytes([1])+bytes(18+1+4 -1 + 2*13 + 3*28 + 4+8)
            (path / path_rel).write_bytes(blob)
            snapshots.append(dict(**common,nights=night,weights_hash=weights,bytes=len(blob),filename=path_rel))
            for j,layout in enumerate(check.LAYOUTS):
                for mode in check.CHANNELS:
                    r=dict(**common,nights=night,layout=layout,layout_seed=seed+j,
                           trial=1,roll_seed=1000+seed+j,channel=mode)
                    r.update(dict.fromkeys(check.EVAL_COUNTS,0))
                    r["beans"]=1
                    evals.append(r)
    for name, rows in (("arms.csv",arms),("days.csv",days),("checkpoints.csv",snapshots),("evaluations.csv",evals)):
        table(path / name,rows[0].keys(),rows)
    with gzip.open(path / "events.csv.gz","wt") as f:
        csv.writer(f).writerow(check.EVENT_FIELDS)
    seal(path)


class NaturalValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.p = self.root / "map-201"
        fixture(self.p,201,extinct=True)
        self.args=argparse.Namespace(expected_nights=1,expected_revision="a"*40)
    def tearDown(self):
        self.tmp.cleanup()
    def test_extinction_and_zero_opportunities(self):
        m, arms, evaluations=check.check_map(self.p,self.args)
        self.assertEqual(arms[16]["predator_deaths"],1)
        self.assertEqual(arms[16]["alive_at_horizon"],0)
        self.assertNotIn((16,1,"home",1,"intact"), evaluations)
    def test_missing_control_or_extinction(self):
        path=self.p/"evaluations.csv"
        lines=path.read_text().splitlines()
        path.write_text("\n".join(lines[:-1])+"\n")
        seal(self.p)
        with self.assertRaisesRegex(ValueError,"paired evaluation"):
            check.check_map(self.p,self.args)
    def test_duplicate_and_nonfinite_metrics(self):
        days=self.p/"days.csv"
        original=days.read_text()
        days.write_text(original+original.splitlines()[-1]+"\n")
        seal(self.p)
        with self.assertRaisesRegex(ValueError,"duplicate key"):
            check.check_map(self.p,self.args)
        days.write_text(original.replace("0.02","nan"))
        seal(self.p)
        with self.assertRaisesRegex(ValueError,"training_seconds"):
            check.check_map(self.p,self.args)
    def test_binary_truncation_even_if_resealed(self):
        p=self.p/"checkpoints/day-0-copies-1.bin"
        p.write_bytes(p.read_bytes()[:-10])
        c=self.p/"checkpoints.csv"
        with c.open() as f:
            rows=list(csv.DictReader(f))
        rows[0]["bytes"]=p.stat().st_size
        table(c,rows[0].keys(),rows)
        seal(self.p)
        with self.assertRaisesRegex(ValueError,"incomplete checkpoint"):
            check.check_map(self.p,self.args)
    def test_postseal_corruption(self):
        p=self.p/"checkpoints/day-0-copies-1.bin"
        data=bytearray(p.read_bytes());data[-1]^=1;p.write_bytes(data)
        with self.assertRaisesRegex(ValueError,"SHA-256"):
            check.check_map(self.p,self.args)
    def test_gzip_truncation(self):
        p=self.p/"events.csv.gz";p.write_bytes(p.read_bytes()[:-5]);seal(self.p)
        with self.assertRaises((ValueError,EOFError,OSError)):
            check.check_map(self.p,self.args)
    def test_complete_study_needs_all_maps_and_ignores_failed_attempts(self):
        self.args.first_seed=201;self.args.maps=2;self.args.out=self.root/"summary"
        with self.assertRaisesRegex(ValueError,"missing"):
            check.summarize(self.root,self.args)
        fixture(self.root/"map-202",202)
        (self.root/".attempts/x").mkdir(parents=True)
        (self.root/".attempts/x/manifest.json").write_text("{}")
        with redirect_stdout(io.StringIO()):
            check.summarize(self.root,self.args)
        with (self.args.out/"communication-scale-comparison.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len({r["eligible_map_pairs"] for r in rows if r["copies"]=="16"}),2)


if __name__ == "__main__":
    unittest.main()
