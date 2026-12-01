"""Validate learning schedules and estimate whether a midday update makes messages more useful."""
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict

import check_long as long
from check_natural import csv_rows, digest, finite, integer, require, weights, write_csv
from read_trajectory import records


SCHEDULES = ('nightly', 'midday')
EXPERIMENT = 'midday-natural-communication'
LEDGER = 'midday-updates.csv'
UPDATE_FIELDS = ('learners', 'epochs', 'samples', 'presentations', 'adam_steps', 'weights_before', 'weights_after')
LEDGER_FIELDS = ['map','copies','day','split_tick','midday_bootstrap_min','midday_bootstrap_max',
                 'night_reward_sum','night_second_half_reward_sum'] + [f'{phase}_{key}' for phase in ('midday','night') for key in UPDATE_FIELDS]
EFFORT_FIELDS = ['midday_learners','night_learners','midday_samples','night_samples','midday_presentations',
                 'night_presentations','midday_adam_steps','night_adam_steps','total_presentations','total_adam_steps',
                 'midday_learners_later_caught','midday_learners_later_starved']


def load_ledger(directory, meta):
    rows = list(csv_rows(directory/LEDGER, LEDGER_FIELDS))
    for i, row in enumerate(rows):
        require(int(row['day']) == i and int(row['copies']) == 1 and int(row['map']) == meta['map'],
                f'wrong or duplicate ledger day {i}')
    return rows


def check_update(row, phase, learners, length, epochs):
    expected = dict(learners=learners, epochs=epochs, samples=learners*length,
                    presentations=learners*length*epochs, adam_steps=learners*epochs)
    for key, value in expected.items():
        name = f'{phase}_{key}'
        require(integer(row[name], name) == value, f'incorrect {name} on day {row["day"]}')
    before, after = (weights(row[f'{phase}_weights_{point}']) for point in ('before','after'))
    require(learners or before == after, f'weights changed without {phase} learners')


def audit_updates(source, ledger, ticks, effort):
    """Reconstruct the two learner cohorts and the fed cohort's returns from its actual decisions."""
    split = ticks // 2
    require(ticks >= 2 and ticks % 2 == 0, 'midday requires an even daylight duration')
    midday = set()
    caught_later = set()
    rewards = defaultdict(float)
    late_rewards = defaultdict(float)
    completed = 0
    for event in source:
        kind = event['kind']
        if kind == 'decision':
            actor = event['life']
            tick = event['tick']
            if tick == split:
                midday.add(actor)  # Every living actor decides on the first tick after the update.
            if tick >= split:
                late_rewards[actor] += event['reward']
                if event['caught']:
                    caught_later.add(actor)
            rewards[actor] += event['reward']
        elif kind == 'night':
            day = event['day']
            require(day == completed and day < len(ledger), f'missing midpoint ledger for day {day}')
            row = ledger[day]
            fed = {a['life'] for a in event['fed']}
            starved = {a['life'] for a in event['starved']}
            require(midday == fed | starved | caught_later, 'midday survivors not accounted for at night')
            require(integer(row['split_tick'],'split_tick') == split, 'incorrect midpoint boundary')
            check_update(row, 'midday', len(midday), split, 2)
            check_update(row, 'night', len(fed), ticks, 3)
            lo,hi = (finite(row['midday_bootstrap_'+k],'bootstrap '+k) for k in ('min','max'))
            require(lo <= hi and (midday or lo == hi == 0), 'invalid midpoint bootstrap bounds')
            for name, actual in (('night_reward_sum',rewards), ('night_second_half_reward_sum',late_rewards)):
                recorded = finite(row[name],name)
                require(math.isclose(recorded,math.fsum(actual[b] for b in fed),rel_tol=1e-8,abs_tol=1e-7),
                        f'{name} does not match archived fed-bean rewards on day {day}')
            effort['midday_learners_later_caught'] += len(caught_later)
            effort['midday_learners_later_starved'] += len(starved)
            midday.clear()
            caught_later.clear()
            rewards.clear()
            late_rewards.clear()
            completed += 1
        elif kind == 'end':
            require(len(ledger) == completed == event['days'], 'missing or extra daily updates in ledger')
        yield event


def verify_trajectory(directory, meta):
    arm = meta['training_schedule']
    require(arm in SCHEDULES, 'unknown training schedule')
    if arm == 'nightly':
        return long.validate_archive(directory,meta)
    rows = load_ledger(directory,meta)
    efforts = Counter(midday_learners_later_caught=0,midday_learners_later_starved=0)
    def observe(source):
        return audit_updates(source,rows,meta['config']['time.ticks_per_day'],efforts)
    counts = long.validate_archive(directory,meta,observe=observe,provenance_suffix=' mode=midday')
    counts.update(efforts)
    counts['ledger_sha256'] = digest(directory/LEDGER)
    return counts


def pre_update_hash(directory):
    """Hash the actual initial daylight observations, signals, actions and rewards up to the update."""
    h = hashlib.sha256()
    split = None
    stream = records(directory/long.ARCHIVE)
    try:
        for r in stream:
            if r['kind'] == 'header':
                split = r['ticks_per_day']//2
            elif r['kind'] == 'tick' and r['tick'] == split:
                return h.hexdigest()
            else:
                h.update(json.dumps(r,sort_keys=True,allow_nan=False,separators=(',',':')).encode())
                h.update(b'\n')
    finally:
        stream.close()
    raise ValueError('archive ended before the midpoint of day zero')


def check_arm(directory, arm, seed, nights, trials, revision, full_archive=False):
    require(arm in SCHEDULES, 'invalid schedule')
    result = long.check_ecology(directory,'uneven',seed,nights,trials,revision,full_archive,
                                experiment=EXPERIMENT, extra_files=(LEDGER,) if arm=='midday' else (),
                                archive_check=verify_trajectory)
    meta, life, *_ = result
    require(meta['training_schedule'] == arm and meta['config']['ppo.epochs'] == 4, 'wrong training schedule or epoch budget')
    require(meta['config']['time.ticks_per_day']%2==0 and meta['config']['time.ticks_per_day']>=2,'invalid split duration')
    receipt = long.load_json(directory/long.RECEIPT)['counts']
    counter = Counter(dict.fromkeys(EFFORT_FIELDS,0))
    if arm == 'midday':
        require(receipt['ledger_sha256'] == digest(directory/LEDGER), 'ledger changed since archive reconciliation')
        counter['midday_learners_later_caught'] = integer(receipt['midday_learners_later_caught'],'post-midday catches')
        counter['midday_learners_later_starved'] = integer(receipt['midday_learners_later_starved'],'post-midday starvation')
        ledger = load_ledger(directory,meta)
        require(len(ledger)==receipt['days'],'ledger length differs from archive')
        for row in ledger:
            for phase in ('midday','night'):
                for field in ('learners','samples','presentations','adam_steps'):
                    key = f'{phase}_{field}'
                    counter[key] += integer(row[key], key)
    else:
        counter['night_learners'] = sum(int(r['fed']) for r in csv_rows(directory/'days.csv',('fed',)))
        counter['night_samples'] = receipt['trained_ticks']
        counter['night_presentations'] = counter['night_samples']*meta['config']['ppo.epochs']
        counter['night_adam_steps'] = counter['night_learners']*meta['config']['ppo.epochs']
    require(counter['night_samples']==receipt['trained_ticks'], 'night learner sample count differs from trace')
    counter['total_adam_steps'] = counter['midday_adam_steps']+counter['night_adam_steps']
    counter['total_presentations'] = counter['midday_presentations']+counter['night_presentations']
    life.update(counter)
    return result


def check_map(directory,seed=None,nights=None,trials=None,revision=None,full_archive=False):
    require({p.name for p in directory.iterdir()}==set(SCHEDULES),'expected precisely nightly and midday schedules')
    result = {arm:check_arm(directory/arm,arm,seed,nights,trials,revision,full_archive) for arm in SCHEDULES}
    control, treatment = result.values()
    for key in ('map','nights','checkpoints','trials','training_workers','revision','binary_sha256','initial_weights_hash','config','overrides'):
        require(control[0][key]==treatment[0][key],f'paired schedules differ in {key}')
    require(control[3]==treatment[3] and control[5]==treatment[5], 'paired maps or evaluation seeds differ')
    initial = 'checkpoints/day-0-copies-1.bin'
    require(digest(directory/'nightly'/initial)==digest(directory/'midday'/initial),'initial morning bytes differ')
    require(pre_update_hash(directory/'nightly')==pre_update_hash(directory/'midday'),'behavior diverged before first update')
    initial_evals = [{k:v for k,v in arm[2].items() if k[1]==0} for arm in (control,treatment)]
    require(initial_evals[0]==initial_evals[1], 'day-zero frozen evaluation results differ')
    return result


def report(out, reference, map_count, comparisons, outcomes, estimates):
    fields = ['map','schedule',*EFFORT_FIELDS]
    write_csv(out/'training-effort-by-map.csv',fields,({f:r[f] for f in fields} for r in outcomes))
    focus = [r for r in comparisons if r['nights']==100 and r['layout']=='heldout' and r['control']=='shuffle' and
             r['metric']=='fruit_per_starting_bean' and r['estimand']=='change_since_night_zero']
    day100 = {(int(r['map']),r['schedule']):r for r in csv_rows(out/'communication-by-map.csv',('map','schedule','nights','layout','control','metric'))
              if r['nights']=='100' and r['layout']=='heldout' and r['control']=='shuffle' and r['metric']=='fruit_per_starting_bean'}
    primary_maps = []
    for seed in sorted({r['map'] for r in outcomes}):
        data = dict(map=seed,eligible_pair=int(all((seed,arm) in day100 for arm in SCHEDULES)))
        for arm in SCHEDULES:
            row=day100.get((seed,arm),{})
            for k in ('intact','control_value','intact_minus_control','change_since_night_zero'):
                data[f'{arm}_{k}']=row.get(k,'')
        primary_maps.append(data)
    write_csv(out/'primary-by-map.csv',primary_maps[0].keys(),primary_maps)
    if not focus:
        headline = 'This validation run ends before the primary measurement at night 100.'
    elif not focus[0]['eligible_maps']:
        headline = 'No map had a living colony under both schedules at night 100. The primary communication effect is unmeasured.'
    else:
        r = focus[0]
        interval=(f"95% interval {r['ci95_low']:.4f} to {r['ci95_high']:.4f}" if r['ci95_low']!='' else 'one map; interval unavailable')
        headline=(f"At night 100 the midday schedule changed the learned food advantage of intact messages by "
                  f"{r['mean']:+.4f} fruit per starting bean relative to nightly training ({interval}). "
                  f"{r['eligible_maps']} of {map_count} paired maps had survivors under both schedules.")
    (out/'README.md').write_text(f'''# Does learning during the day help beans communicate?

{headline}

Each of {map_count} new map pairs trained for up to {reference[3]} nights. The two colonies began with identical weights, world state and uneven fruit. We verified every recorded decision preceding their first opportunity to learn differently. Each live checkpoint has {reference[2]} daylight trials for each layout and message condition. Learning was frozen during those trials. Build `{reference[0]}`.

The primary test compares intact and shuffled messages on unfamiliar maps. For each schedule we subtract its pretraining gap from its night-100 gap, then compare the changes on the same surviving maps. Positive values mean that midday training increased this learned food advantage. Check the intact and shuffled rates in `primary-by-map.csv` to see whether real messages actually helped each schedule. A schedule can improve relative to the other while both have zero or negative food advantages.

`paired-schedule-effects.csv` reports the same comparisons against silence, for predator catches and at exploratory checkpoints. A negative intact-minus-control catch difference means fewer predator deaths with intact messages. `communication-by-schedule.csv` shows estimates within each surviving group. `paired-duration-effects.csv` follows the same colonies from night 100 to 200 or 300. Those differences include reproduction and selection. Empty late estimates indicate no eligible survivors. `encounters-by-map.csv` counts natural food and warning opportunities, alternative messages and behavioral responses.

`colony-outcomes-by-map.csv` includes every colony through extinction or the scheduled horizon and distinguishes predator deaths from starvation. `training-effort-by-map.csv` counts actual learner updates, decisions used for training, sample presentations across epochs, and per-bean Adam steps. The nightly schedule makes four passes over each fed bean's entire day. The other schedule makes two passes over the morning for each bean still alive at midday, then three over the full day for each fed bean. A bean can train at midday and later die or starve. Its midday work is counted in the table. `days.csv` counts fed nighttime samples only. The comparison tests these two training schedules together, including any resulting difference in total work.

Intervals are exploratory 95% percentile intervals from 2,000 map-level bootstrap resamples. Each independent map has equal weight. Repeated trials, individual beans and signals share a map. An estimate with one paired map has an empty interval. Secondary comparisons have no multiplicity correction.
''')
    print(headline,flush=True)


def summarize(directory,first_seed,map_count,nights,trials,revision,out):
    long.summarize(directory,first_seed,map_count,nights,trials,revision,out,pair_check=check_map,
                   group_names=SCHEDULES,label='schedule',report=report)


if __name__ == '__main__':
    sys.exit(long.main(map_check=check_map,study_check=summarize,description=__doc__))
