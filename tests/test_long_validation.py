"""Exercise terminal-action coverage and survivorship in the long paired trial."""
import copy
import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
import check_long as check


class ArchiveCensus(unittest.TestCase):
    def setUp(self):
        self.config = {'time.ticks_per_day':2,'derived.max_beans':2,'comm.message_bits':1,
                       'world.tree_count':2,'world.fruit_per_tree':2,check.FRUIT_KEY:'uneven'}
        self.days = [dict(day=0,beans_start=2,caught=1,fruit_picked=1,fruit_delivered=1,fruit_lost_day_end=0,
                          fed=1,starved=0,births=1,beans_end=2,trained_ticks=2)]
        self.mornings = {0:{0:7,1:8},1:{0:9,1:8}}
        def decision(t,b,life,caught=False,picked=False,delivered=False):
            return dict(kind='decision',day=0,tick=t,bean=b,life=life,caught=caught,picked=picked,delivered=delivered,reward=0)
        self.events = [dict(kind='header',seed=401,ticks_per_day=2,max_beans=2,message_bits=1,provenance='fixture'),
                       dict(kind='tick',day=0,tick=0,roll_seed=401,alive=2,trees=[dict(x=0,y=1,fruit=3),dict(x=3,y=2,fruit=1)]),
                       decision(0,0,7,caught=True), decision(0,1,8,picked=True),
                       dict(kind='tick',day=0,tick=1,alive=1,roll_seed=401), decision(1,1,8,delivered=True),
                       dict(kind='dusk',day=0,survivors=1,beans_start=2,caught=1,fruit_picked=1,fruit_delivered=1,fruit_lost_day_end=0),
                       dict(kind='night',day=0,fed=[dict(bean=1,life=8)],starved=[],births=[dict(bean=0,life=9,parent=1,parent_life=8)]),
                       dict(kind='end',days=1,ticks=2,decisions=3)]

    def run_check(self):
        return check.check_records(self.events,self.days,self.mornings,self.config,401,'fixture')

    def test_terminal_action_and_reborn_slot_count_separately(self):
        actual=self.run_check()
        self.assertEqual((actual['decisions'],actual['caught'],actual['births'],actual['trained_ticks']),(3,1,1,2))

    def test_missing_catch_and_actor_swaps_are_rejected(self):
        original=copy.deepcopy(self.events)
        del self.events[2]
        with self.assertRaisesRegex(ValueError,'expected trajectory decision'):
            self.run_check()
        self.events=original
        self.events[5]['life']=7
        with self.assertRaisesRegex(ValueError,'dead actor'):
            self.run_check()

    def test_wrong_seed_or_ecology_rejected(self):
        self.events[1]['roll_seed']=432
        with self.assertRaisesRegex(ValueError,'rollout seed'):
            self.run_check()
        self.events[1]['roll_seed']=401
        self.events[1]['trees'][0]['fruit']=2
        with self.assertRaisesRegex(ValueError,'fruit distribution'):
            self.run_check()

    def test_missing_footer_and_spurious_records(self):
        original=self.events.pop()
        with self.assertRaisesRegex(ValueError,'expected trajectory end'):
            self.run_check()
        self.events.extend([original,original])
        with self.assertRaisesRegex(ValueError,'follow archive footer'):
            self.run_check()

    def test_census_substitution_and_invalid_birth(self):
        self.days[0]['caught']=0
        with self.assertRaisesRegex(ValueError,'dusk'):
            self.run_check()
        self.days[0]['caught']=1
        self.events[-2]['births'][0]['life']=7
        with self.assertRaisesRegex(ValueError,'invalid birth'):
            self.run_check()

    def test_nonfinite_rewards(self):
        self.events[3]['reward']=float('nan')
        with self.assertRaisesRegex(ValueError,'nonfinite'):
            self.run_check()


class PairedReport(unittest.TestCase):
    @staticmethod
    def check_fixture(_directory,seed,*unused):
        pair={}
        for eco in check.ECOLOGIES:
            meta=dict(revision='a'*40,binary_sha256='b'*64,map=seed,trials=1,nights=300,training_workers=1,config={})
            # Both survive on 401. On 402 the uneven colony dies after night 100.
            alive=not(seed==402 and eco=='uneven')
            life=dict(predator_deaths=5,starvation_deaths=6,alive_at_horizon=int(alive),days_alive=300 if alive else 104,
                      fruit_delivered=1000,bean_days=2000)
            rows={}
            for n in check.schedule(300):
                if n>100 and not alive:
                    continue
                for layout in check.LAYOUTS:
                    for channel in check.CHANNELS:
                        # At night zero, each ecology already has a distinct intact gap.
                        diff = (2 if eco=='uniform' else 8) + ((4 if n>=200 else 1) if eco=='uneven' else 0)
                        r=dict.fromkeys(check.ENCOUNTER_FIELDS+['listening_decisions','shuffled_messages','shuffle_candidates'],0)
                        r.update(beans=10,deliveries=20+(diff if channel=='intact' else 0),caught=0)
                        rows[1,n,layout,1,channel]=r
            pair[eco]=(meta,life,rows,{},dict(decisions=100),[])
        return pair

    def test_primary_uses_same_surviving_maps_and_corrects_initial_gap(self):
        with tempfile.TemporaryDirectory() as t:
            stage=Path(t)
            for seed in [401,402]:
                (stage/f'map-{seed}').mkdir()
            out=stage/'summary'
            with patch.object(check,'check_map',side_effect=self.check_fixture),redirect_stdout(io.StringIO()):
                check.summarize(stage,401,2,300,1,None,out)
            def rows(name):
                with (out/name).open() as f:
                    return list(csv.DictReader(f))
            primary=next(r for r in rows('paired-ecology-effects.csv') if (r['nights'],r['control'],r['layout'],r['metric'],r['estimand'])==
                         ('200','shuffle','heldout','fruit_per_starting_bean','change_since_night_zero'))
            self.assertEqual((primary['eligible_maps'],primary['scheduled_maps'],primary['ci95_low']),('1','2',''))
            self.assertAlmostEqual(float(primary['mean']),0.3)
            for night in ('200', '300'):
                late=next(r for r in rows('paired-duration-effects.csv') if (r['nights'],r['ecology'],r['layout'],r['control'],r['metric'])==
                          (night,'uneven','heldout','shuffle','fruit_per_starting_bean'))
                self.assertEqual(late['eligible_maps'],'1')
                self.assertAlmostEqual(float(late['mean']),0.3)
            surv=next(r for r in rows('paired-colony-outcomes.csv') if r['metric']=='alive_at_horizon')
            self.assertEqual(surv['eligible_maps'],'2')
            self.assertAlmostEqual(float(surv['mean']),-0.5)

    def test_all_extinct_valid_late_estimates_are_empty(self):
        def extinct(directory, seed, *args):
            pair = self.check_fixture(directory, seed, *args)
            for _, life, rows, *_ in pair.values():
                life.update(alive_at_horizon=0, days_alive=100)
                for key in [key for key in rows if key[1] > 100]:
                    del rows[key]
            return pair
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            (stage/'map-401').mkdir()
            out = stage/'summary'
            with patch.object(check, 'check_map', side_effect=extinct), redirect_stdout(io.StringIO()):
                check.summarize(stage,401,1,300,1,None,out)
            with (out/'paired-duration-effects.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual({r['nights'] for r in rows}, {'200','300'})
            self.assertEqual({(r['eligible_maps'],r['scheduled_maps'],r['mean'],r['ci95_low']) for r in rows}, {('0','1','','')})
            self.assertIn('primary communication effect is unmeasured', (out/'README.md').read_text())


if __name__ == '__main__':
    unittest.main()
