"""Exercise schedule-specific ledger checks, missing late cohorts and primary map pairing."""
import csv
import io
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
import check_midday as verify


class Ledger(unittest.TestCase):
    def setUp(self):
        # Life 8 is eaten during the afternoon. Life 9 survives the day but starves.
        self.events = []
        for tick in range(4):
            lives = [7,8,9] if tick <= 2 else [7,9]
            for life in lives:
                self.events.append(dict(kind='decision',tick=tick,life=life,reward=tick+1 if life==7 else 0,
                                        caught=life==8 and tick==2))
        self.events += [dict(kind='night',day=0,fed=[{'life':7}],starved=[{'life':9}]),dict(kind='end',days=1)]
        self.row = dict(day=0,split_tick=2,midday_bootstrap_min=-0.2,midday_bootstrap_max=1.1,
                        night_reward_sum=10,night_second_half_reward_sum=7)
        for phase,n,epochs,ticks in [('midday',3,2,2),('night',1,3,4)]:
            for key, value in dict(learners=n,epochs=epochs,samples=n*ticks,presentations=n*ticks*epochs,
                                   adam_steps=n*epochs,weights_before='0'*16,weights_after='f'*16).items():
                self.row[f'{phase}_{key}'] = value

    def test_midday_and_night_have_distinct_learner_populations(self):
        effort=Counter()
        list(verify.audit_updates(self.events,[self.row],4,effort))
        self.assertEqual(effort,{'midday_learners_later_caught':1,'midday_learners_later_starved':1})

    def test_rows_missing_or_repeated(self):
        for rows in ([],[self.row,self.row]):
            with self.assertRaisesRegex(ValueError,'ledger'):
                list(verify.audit_updates(self.events,rows,4,Counter()))

    def test_incorrect_learner_selection_epoch_work_and_rewards_fail(self):
        for key,bad in [('midday_learners',1),('night_epochs',4),('midday_presentations',6),('night_adam_steps',4),
                        ('split_tick',1),('night_reward_sum',7),('night_second_half_reward_sum',3),('midday_bootstrap_min',2)]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                list(verify.audit_updates(self.events,[dict(self.row,**{key:bad})],4,Counter()))

    def test_quiet_updates_require_unchanged_weights(self):
        row=dict(day=1)
        for k,v in dict(learners=0,samples=0,presentations=0,adam_steps=0,epochs=2,weights_before='a'*16,weights_after='a'*16).items():
            row['midday_'+k]=v
        verify.check_update(row,'midday',0,2,2)
        row['midday_weights_after']='b'*16
        with self.assertRaisesRegex(ValueError,'without midday learners'):
            verify.check_update(row,'midday',0,2,2)


class Report(unittest.TestCase):
    def pair(self,directory,seed,*unused):
        pairs = {}
        for arm in verify.SCHEDULES:
            meta=dict(revision='a'*40,binary_sha256='b'*64,map=seed,trials=1,nights=300,training_workers=1,config={})
            survives = arm=='nightly' or (seed==501 and not self.all_dead)
            life=dict(predator_deaths=5,starvation_deaths=3,bean_days=400,alive_at_horizon=int(survives),days_alive=300 if survives else 50,fruit_delivered=500)
            life.update(dict.fromkeys(verify.EFFORT_FIELDS,0))
            rows={}
            for n in verify.long.schedule(300):
                if n>50 and not survives:
                    continue
                for layout in verify.long.LAYOUTS:
                    for channel in verify.long.CHANNELS:
                        # Identical pretreatment gap. At 100 the difference is +4 fruit / 10 beans.
                        diff = 2 if n==0 else (7 if arm=='midday' else 3)
                        r=dict.fromkeys(verify.long.ENCOUNTER_FIELDS+['listening_decisions','shuffled_messages','shuffle_candidates'],0)
                        r.update(beans=10,deliveries=20+(diff if channel=='intact' else 0),caught=0)
                        rows[1,n,layout,1,channel]=r
            pairs[arm]=(meta,life,rows,{},dict(decisions=100),[])
        return pairs

    def test_primary_common_maps_and_unmeasured_endpoint(self):
        for all_dead in [False,True]:
            self.all_dead=all_dead
            with self.subTest(all_dead=all_dead),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                for seed in [501,502]:
                    (root/f'map-{seed}').mkdir()
                out=root/'summary'
                with patch.object(verify,'check_map',side_effect=self.pair),redirect_stdout(io.StringIO()):
                    verify.summarize(root,501,2,300,1,None,out)
                with (out/'primary-by-map.csv').open() as f:
                    rows=list(csv.DictReader(f))
                self.assertEqual([r['eligible_pair'] for r in rows],['0' if all_dead else '1','0'])
                self.assertEqual(rows[1]['midday_intact'],'')
                with (out/'paired-schedule-effects.csv').open() as f:
                    primary=next(r for r in csv.DictReader(f) if (r['nights'],r['layout'],r['control'],r['metric'],r['estimand'])==
                                 ('100','heldout','shuffle','fruit_per_starting_bean','change_since_night_zero'))
                self.assertEqual(primary['eligible_maps'],'0' if all_dead else '1')
                self.assertEqual(primary['scheduled_maps'],'2')
                if all_dead:
                    self.assertEqual(primary['mean'],'')
                    self.assertIn('effect is unmeasured',(out/'README.md').read_text())
                else:
                    self.assertAlmostEqual(float(primary['mean']),0.4)
                with (out/'training-effort-by-map.csv').open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))),4)


if __name__ == '__main__':
    unittest.main()
