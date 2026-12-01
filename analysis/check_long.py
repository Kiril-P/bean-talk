"""Verify paired long-study maps and report the prespecified communication contrasts."""
import argparse
import csv
import json
import math
import re
import statistics
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

from check_natural import (CHANNELS, ENCOUNTER_FIELDS, LAYOUTS, bootstrap, check_digests,
                           check_evaluations, check_training, csv_rows, digest, integer, reject_constant,
                           require, resolved_config, unique_dict, weights, write_csv)


ECOLOGIES = ('uniform', 'uneven')
FRUIT_KEY = 'world.fruit_distribution'
ARCHIVE = 'trajectory.bin.gz'
RECEIPT = 'trajectory-check.json'
FIXED = ('manifest.json','resolved.txt','arms.csv','days.csv','checkpoints.csv','evaluations.csv','events.csv.gz',ARCHIVE,RECEIPT)
METRICS = {'fruit_per_starting_bean':'deliveries','predator_catches_per_starting_bean':'caught'}


def schedule(horizon):
    return sorted({0, horizon} | {n for n in (10,30,100,200) if n < horizon})


def load_json(path):
    with path.open() as stream:
        return json.load(stream, object_pairs_hook=unique_dict, parse_constant=reject_constant)


def morning_roster(directory, config, night):
    path = directory / f'checkpoints/day-{night}-copies-1.bin'
    slots, trees, predators, bits = (config[k] for k in ('derived.max_beans','world.tree_count','predators.start_count','comm.message_bits'))
    with path.open('rb') as f:
        f.seek(72)
        alive = f.read(slots)
        require(len(alive) == slots and set(alive) <= {0, 1}, 'invalid checkpoint roster')
        f.seek(slots * (9 + bits) + trees * 13 + predators * 28, 1)
        births = struct.unpack(f'<{slots}Q', f.read(slots * 8))
    return {i: births[i] for i in range(slots) if alive[i]}


def check_records(records, days, mornings, config, seed, provenance):
    """Consume each record exactly once, including decisions on fatal predator ticks."""
    records = iter(records)
    def take(kind):
        r = next(records, None)
        require(r is not None and r['kind'] == kind, f'expected trajectory {kind}, found {r and r.get("kind")}')
        return r
    hdr = take('header')
    ticks = config['time.ticks_per_day']
    require(hdr['seed'] == seed and hdr['ticks_per_day'] == ticks and hdr['max_beans'] == config['derived.max_beans'] and
            hdr['message_bits'] == config['comm.message_bits'] and hdr['provenance'] == provenance,
            'trajectory header configuration or build mismatch')
    roster = dict(mornings[0])
    known = set(roster.values())
    require(len(known) == len(roster), 'duplicate life numbers at sunrise')
    tree_count, fruit = config['world.tree_count'], config['world.fruit_per_tree']
    expected_stock = [fruit] * tree_count
    if config[FRUIT_KEY] == 'uneven':
        expected_stock = sorted([1, 2 * fruit - 1] * (tree_count // 2) + [fruit] * (tree_count % 2))
    geometry = None
    totals = Counter(days=0,ticks=0,decisions=0,caught=0,picked=0,delivered=0,starved=0,births=0,trained_ticks=0)
    for i, d in enumerate(days):
        require(i == int(d['day']) and len(roster) == int(d['beans_start']), 'trajectory sunrise disagrees with day census')
        if i in mornings:
            require(roster == mornings[i], f'saved sunrise disagrees with trajectory on day {i}')
        counts = Counter()
        for t in range(ticks):
            event = take('tick')
            require((event['day'],event['tick'],event['alive']) == (i,t,len(roster)), f'incorrect tick or census day {i}, tick {t}')
            require(event['roll_seed'] == seed, 'training tick used another rollout seed')
            if t == 0:
                trees = event['trees']
                require(sorted(tree['fruit'] for tree in trees) == expected_stock, f'incorrect fruit distribution on day {i}')
                layout = [(tree['x'], tree['y']) for tree in trees]
                if geometry is None:
                    geometry = layout
                require(layout == geometry, f'geometry changed during training on day {i}')
            seen = set()
            for _ in range(len(roster)):
                r = take('decision')
                b = r['bean']
                require(r['day'] == i and r['tick'] == t and b in roster and b not in seen and r['life'] == roster[b],
                        f'missing, duplicate, or dead actor on day {i}, tick {t}')
                require(math.isfinite(r['reward']), 'nonfinite archived reward')
                seen.add(b)
                for name in ('caught','picked','delivered'):
                    require(r[name] in (0,1), f'invalid decision flag {name}')
                    counts[name] += r[name]
                if r['caught']:
                    require(r['reward'] == 0, 'caught bean has nonzero reward')
                    del roster[b]
            totals['ticks'] += 1
            totals['decisions'] += len(seen)
        dusk = take('dusk')
        require(dusk['day'] == i and dusk['survivors'] == len(roster) and
                all(dusk[k] == int(d[k]) for k in ('beans_start','caught','fruit_picked','fruit_delivered','fruit_lost_day_end')),
                f'dusk census or fruit mismatch on day {i}')
        night = take('night')
        require(night['day'] == i, 'out of order night')
        for name, col in [('caught','caught'),('picked','fruit_picked'),('delivered','fruit_delivered')]:
            require(counts[name] == int(d[col]), f'archive disagrees with day {i} {col}')
        def roster_from(entries):
            result = {e['bean']:e['life'] for e in entries}
            require(len(result) == len(entries), 'duplicate identity at night')
            return result
        fed = roster_from(night['fed'])
        starved = roster_from(night['starved'])
        require(fed.keys().isdisjoint(starved) and {**fed,**starved} == roster, 'survivors do not partition into fed and starved')
        require((len(fed),len(starved),len(night['births'])) == tuple(int(d[k]) for k in ('fed','starved','births')),
                'night does not match daily training and mortality')
        roster = dict(fed)
        for child in night['births']:
            b, life = child['bean'], child['life']
            require(child['parent'] in fed and child['parent_life'] == fed[child['parent']] and
                    0 <= b < config['derived.max_beans'] and b not in roster and life not in known, 'invalid birth lineage')
            roster[b] = life
            known.add(life)
        require(len(roster) == int(d['beans_end']) and int(d['trained_ticks']) == len(fed)*ticks, 'incorrect end census or PPO sample count')
        totals.update(counts)
        totals.update(days=1, starved=len(starved), births=len(night['births']), trained_ticks=len(fed)*ticks)
    if len(days) in mornings:
        require(roster == mornings[len(days)], 'final saved roster disagrees with archive')
    end = take('end')
    for field in ('days','ticks','decisions'):
        require(end[field] == totals[field], f'archive footer {field} mismatch')
    require(next(records, None) is None, 'records follow archive footer')
    return dict(totals,tree_coordinates=[list(xy) for xy in geometry])


def validate_archive(directory, meta, observe=None, provenance_suffix=""):
    from read_trajectory import records
    names = 'day beans_start caught fruit_picked fruit_delivered fruit_lost_day_end fed starved births beans_end trained_ticks'.split()
    days = list(csv_rows(directory/'days.csv', names))
    cfg, identity = resolved_config(directory/'resolved.txt')
    saved = [int(r['nights']) for r in csv_rows(directory/'checkpoints.csv', ['nights'])]
    mornings = {n:morning_roster(directory,cfg,n) for n in saved}
    # Native git_sha() is a build-time short or full hex prefix of the recorded revision.
    stream = iter(records(directory/ARCHIVE, compact=True))
    header = next(stream, None)
    require(header and header.get('kind') == 'header', 'missing archive header')
    provenance = header['provenance']
    match = re.fullmatch(r'([a-f0-9]{7,40}) config=([a-f0-9]{16})' + re.escape(provenance_suffix), provenance)
    require(match and meta['revision'].startswith(match[1]) and int(match[2],16) == identity, 'archive build/config identity mismatch')
    from itertools import chain
    source = chain([header],stream)
    if observe is not None:
        source = observe(source)
    return check_records(source,days,mornings,cfg,meta['map'],provenance)


def certify(directory, meta, archive_check=validate_archive):
    counts = archive_check(directory, meta)
    receipt = dict(format_version=1, map=meta['map'], ecology=meta['ecology'], revision=meta['revision'],
                   archive_sha256=digest(directory/ARCHIVE), days_sha256=digest(directory/'days.csv'), counts=counts)
    (directory/RECEIPT).write_text(json.dumps(receipt,indent=2)+'\n')


def check_ecology(directory, eco, seed, nights, trials, revision, full_archive=False, *,
                  experiment="long-natural-communication", extra_files=(), archive_check=validate_archive):
    meta = load_json(directory/'manifest.json')
    cfg, identity = resolved_config(directory/'resolved.txt')
    for key in ('map','nights','trials','training_workers'):
        require(type(meta[key]) is int and meta[key]>0, f'invalid {key}')
    require(meta['format_version'] == 1 and meta['experiment'] == experiment and
            meta['ecology'] == eco and cfg[FRUIT_KEY] == eco and meta['copies'] == [1], 'wrong study arm')
    require(meta['nights'] <= 300 and meta['checkpoints'] == schedule(meta['nights']), 'wrong checkpoint schedule')
    require(cfg == meta['config'] and cfg['run.days'] == meta['nights'] and cfg['run.seed'] == meta['map'], 'wrong config')
    require(cfg['comm.beans_talk'] is True and cfg['comm.ablation']=='none' and cfg['predators.start_count']==3,
            'unexpected communication or predator settings')
    require(re.fullmatch(r'[0-9a-f]{40}',meta['revision']) and re.fullmatch(r'[0-9a-f]{64}',meta['binary_sha256']), 'invalid build identity')
    for key, expected in [('map',seed),('nights',nights),('trials',trials),('revision',revision)]:
        require(expected is None or expected == meta[key],f'expected {key}={expected}, received {meta[key]}')
    active, outcomes, checkpoints = check_training(directory,meta,identity)
    rows = check_evaluations(directory,directory/'events.csv.gz',meta,active)
    expected_paths = {directory/f for f in (*FIXED, *extra_files)} | checkpoints
    actual_paths = {p for p in directory.rglob('*') if p.is_file()}
    require(actual_paths == expected_paths | {directory/'checksums.sha256'}, 'missing or unexpected ecology artifact')
    check_digests(directory,expected_paths)
    receipt = load_json(directory/RECEIPT)
    hashes = {line[66:]:line[:64] for line in (directory/'checksums.sha256').read_text().splitlines()}
    require(receipt['format_version'] == 1 and receipt['map'] == meta['map'] and receipt['ecology'] == eco and
            receipt['revision'] == meta['revision'] and receipt['archive_sha256'] == hashes[ARCHIVE] and
            receipt['days_sha256'] == hashes['days.csv'], 'stale archive validation receipt')
    counts = receipt['counts']
    for key in 'days ticks decisions caught picked delivered starved births trained_ticks'.split():
        integer(counts[key],key)
    life = outcomes[1]
    require(counts['days'] == life['days_alive'] + int(not life['alive_at_horizon']) and counts['caught']==life['predator_deaths'] and
            counts['starved']==life['starvation_deaths'] and counts['delivered']==life['fruit_delivered'] and
            counts['ticks']==counts['days']*cfg['time.ticks_per_day'] and counts['decisions']>=counts['trained_ticks'],
            'archive receipt and colony outcomes disagree')
    if full_archive:
        require(counts == archive_check(directory,meta), 'archive recount differs from recorded verification')
    # Retain exact rollout/layout identities for pairing across both ecology directories.
    seeds = {(r['layout'],int(r['trial'])):(r['layout_seed'],r['roll_seed']) for r in csv_rows(directory/'evaluations.csv',('layout','trial','layout_seed','roll_seed'))}
    sizes = dict(archive=(directory/ARCHIVE).stat().st_size, checkpoints=sum(p.stat().st_size for p in checkpoints),
                 total=sum(p.stat().st_size for p in actual_paths), decisions=counts['decisions'], archive_days=counts['days'])
    return meta, life, rows, seeds, sizes, counts['tree_coordinates']


def check_map(directory, seed=None, nights=None, trials=None, revision=None, full_archive=False):
    require({p.name for p in directory.iterdir()} == set(ECOLOGIES), 'expected precisely uniform and uneven arms')
    results = {eco:check_ecology(directory/eco,eco,seed,nights,trials,revision,full_archive) for eco in ECOLOGIES}
    a,b = results.values()
    for key in ('map','nights','checkpoints','trials','revision','binary_sha256','training_workers','initial_weights_hash'):
        require(a[0][key]==b[0][key], f'ecology pair differs in {key}')
    config = lambda m:{k:v for k,v in m['config'].items() if k != FRUIT_KEY}
    require(config(a[0])==config(b[0]) and a[3] == b[3] and a[5] == b[5], 'ecology pair differs in resolved settings or replay seeds')
    return results


def summarize(directory, first_seed, map_count, nights, trials, revision, out, *,
              pair_check=None, group_names=ECOLOGIES, label='ecology', report=None):
    baseline, treatment = group_names
    require(map_count>0,'empty map set')
    want = {f'map-{s}' for s in range(first_seed,first_seed+map_count)}
    actual = {p.name for p in directory.glob('map-*')}
    require(want==actual, f'study map directories incomplete: missing {sorted(want-actual)}, extra {sorted(actual-want)}')
    reference = None
    outcomes, per_map, encounters, storage, survival, duration, ecology, estimates = [], [], [], [], [], [], [], []
    gaps = defaultdict(dict)
    for seed in range(first_seed,first_seed+map_count):
        pair = (pair_check or check_map)(directory/f'map-{seed}',seed,nights,trials,revision)
        for eco,(m,life,rows,_,sizes,_) in pair.items():
            sig = (m['revision'],m['binary_sha256'],m['trials'],m['nights'],m['training_workers'],
                   {k:v for k,v in m['config'].items() if k not in ('run.seed',FRUIT_KEY)})
            if reference is None:
                reference = sig
            require(sig==reference, 'study mixes incompatible binary, settings or schedules')
            outcomes.append(dict(map=seed,**{label:eco},**life,
                            predator_deaths_per_100_bean_days=100*life['predator_deaths']/life['bean_days'],
                            starvation_deaths_per_100_bean_days=100*life['starvation_deaths']/life['bean_days']))
            storage.append(dict(map=seed,**{label:eco},**sizes))
            for night,layout in sorted({(k[1],k[2]) for k in rows}):
                group = [rows[1,night,layout,t,'intact'] for t in range(1,m['trials']+1)]
                shuf = [rows[1,night,layout,t,'shuffle'] for t in range(1,m['trials']+1)]
                encounters.append(dict(map=seed,**{label:eco},nights=night,layout=layout,
                                **{k:sum(r[k] for r in group) for k in ['listening_decisions',*ENCOUNTER_FIELDS]},
                                **{k:sum(r[k] for r in shuf) for k in ('shuffled_messages','shuffle_candidates')}))
                for control in ('mute','shuffle'):
                    for metric, field in METRICS.items():
                        def rate(channel, n):
                            rs=[rows[1,n,layout,t,channel] for t in range(1,m['trials']+1)]
                            return statistics.mean(r[field]/r['beans'] for r in rs)
                        intact,other = rate('intact',night),rate(control,night)
                        gap = intact-other
                        corrected = gap-(rate('intact',0)-rate(control,0))
                        gaps[(eco,night,layout,control,metric)][seed] = (gap,corrected)
                        per_map.append(dict(map=seed,**{label:eco},nights=night,layout=layout,control=control,
                                           metric=metric,intact=intact,control_value=other,intact_minus_control=gap,
                                           change_since_night_zero=corrected))
    horizon = reference[3]
    def estimate(values):
        values = list(values)
        mean, low, high = bootstrap(values)
        return dict(eligible_maps=len(values),scheduled_maps=map_count,mean=mean,ci95_low=low,ci95_high=high)
    for night in schedule(horizon):
        for layout in LAYOUTS:
            for control in ('mute','shuffle'):
                for metric in METRICS:
                    key = (layout,control,metric)
                    spec = dict(nights=night,layout=layout,control=control,metric=metric)
                    uniform = gaps[(baseline,night)+key]
                    uneven = gaps[(treatment,night)+key]
                    common = sorted(uniform.keys() & uneven.keys())
                    for idx,measure in enumerate(('intact_minus_control','change_since_night_zero')):
                        ecology.append(dict(**spec,estimand=measure,**estimate(uneven[s][idx]-uniform[s][idx] for s in common)))
                        for eco,ids in [(baseline,uniform),(treatment,uneven)]:
                            estimates.append(dict(**{label:eco},**spec,estimand=measure,**estimate(x[idx] for x in ids.values())))
                    if night in (200,300):
                        for eco,after in [(baseline,uniform),(treatment,uneven)]:
                            before=gaps[(eco,100)+key]
                            same=sorted(before.keys() & after.keys())
                            duration.append(dict(**{label:eco},from_night=100,**spec,
                                                 **estimate(after[s][0]-before[s][0] for s in same)))
    lookup = {(r[label],r['map']):r for r in outcomes}
    for k in outcomes[0].keys()-{'map',label}:
        survival.append(dict(metric=k,**estimate(lookup[treatment,s][k]-lookup[baseline,s][k] for s in range(first_seed,first_seed+map_count))))
    out.mkdir(parents=True,exist_ok=True)
    for filename, rows in [('colony-outcomes-by-map.csv',outcomes),('communication-by-map.csv',per_map),
                           (f'communication-by-{label}.csv',estimates),(f'paired-{label}-effects.csv',ecology),
                           ('paired-colony-outcomes.csv',sorted(survival,key=lambda r:r['metric'])),('encounters-by-map.csv',encounters),
                           ('archive-storage-by-map.csv',storage)]:
        write_csv(out/filename,rows[0].keys(),rows)
    write_csv(out/'paired-duration-effects.csv',[label,'from_night','nights','layout','control','metric','eligible_maps','scheduled_maps','mean','ci95_low','ci95_high'],duration)
    if report is not None:
        report(out, reference, map_count, ecology, outcomes, estimates)
        print(f'PASS {map_count} paired maps in {out}', flush=True)
        return
    primary = next((r for r in ecology if r['nights']==200 and r['layout']=='heldout' and r['control']=='shuffle' and
                   r['metric']=='fruit_per_starting_bean' and r['estimand']=='change_since_night_zero'),None)
    if primary is None:
        headline = 'This validation run ends before the primary measurement at night 200.'
    elif not primary['eligible_maps']:
        headline = 'No map retained a living colony in both fruit settings at night 200. The primary communication effect is unmeasured.'
    else:
        ci = (f"95% interval {primary['ci95_low']:.4f} to {primary['ci95_high']:.4f}" if primary['ci95_low']!='' else 'one eligible map; interval unavailable')
        headline = (f"At night 200 the uneven fruit setting changed the learned food advantage of intact messages by "
                    f"{primary['mean']:+.4f} fruit per starting bean relative to uniform fruit ({ci}). "
                    f"{primary['eligible_maps']} of {map_count} paired maps had surviving colonies in both settings.")
    (out/'README.md').write_text(f'''# Long natural-communication experiment

{headline}

We trained {map_count} independent map pairs for up to {horizon} nights using one ordinary day of experience per nightly update. Each live checkpoint has {reference[2]} fresh paired daylight trials per layout and channel. Build `{reference[0]}`.

The primary comparison uses held-out layouts and compares normal messages with shuffled messages. Within each map and ecology, we subtract the food difference already present before training. We then subtract the uniform-fruit result from the uneven-fruit result on the same surviving maps. A positive estimate means uneven fruit increased this learned food advantage. `paired-ecology-effects.csv` reports that contrast alongside silence, predator catches and exploratory checkpoints. A negative intact-minus-control catch difference means fewer beans were caught with real messages.

`paired-duration-effects.csv` compares the same colony at night 100 and at night 200 or 300. Only colonies alive at both measurements enter the comparison. The night-300 results are exploratory. Changes over time can reflect training, births and selection within a colony. Empty estimates identify comparisons with no surviving pairs. `communication-by-ecology.csv` reports how many maps support every estimate, and `communication-by-map.csv` contains the underlying rates.

`colony-outcomes-by-map.csv` includes all colonies through extinction or the scheduled horizon. It separates predator deaths, starvation and survival to the horizon. `paired-colony-outcomes.csv` compares those outcomes across fruit settings on every planned map. `encounters-by-map.csv` records observed warning and food opportunities, matched alternatives, listener responses and the number of messages that the shuffle actually changed. `archive-storage-by-map.csv` records measured file bytes and captured training decisions.

Intervals are exploratory 95% percentile intervals over 2,000 resamples of map-level observations, with equal weight per independently trained map. They describe endpoint uncertainty conditional on eligibility. One surviving map yields an estimate with an empty interval. Secondary results span several comparisons and have no multiplicity correction.
''')
    print(headline,flush=True)
    print(f'PASS {map_count} paired maps in {out}',flush=True)


def main(argv=None, *, map_check=None, study_check=None, description=__doc__):
    p=argparse.ArgumentParser(description=description)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('map','study'):
        cmd=sub.add_parser(name)
        cmd.add_argument('directory',type=Path)
        cmd.add_argument('--expected-nights',type=int)
        cmd.add_argument('--expected-trials',type=int)
        cmd.add_argument('--expected-revision')
        if name=='map':
            cmd.add_argument('--expected-map',type=int)
        else:
            cmd.add_argument('--first-seed',type=int,required=True)
            cmd.add_argument('--maps',type=int,required=True)
            cmd.add_argument('--out',type=Path,required=True)
    args=p.parse_args(argv)
    try:
        if args.command=='map':
            (map_check or check_map)(args.directory,args.expected_map,args.expected_nights,args.expected_trials,args.expected_revision,full_archive=True)
            print(f'PASS {args.directory}',flush=True)
        else:
            (study_check or summarize)(args.directory,args.first_seed,args.maps,args.expected_nights,args.expected_trials,args.expected_revision,args.out)
    except (ValueError,TypeError,KeyError,IndexError,OSError,EOFError,csv.Error,struct.error) as error:
        print(f'FAIL {args.directory}: {error}',file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    sys.exit(main())
