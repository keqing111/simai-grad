"""Held-out slow leaf-spine layouts and erroneous grouping observations."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
import math
import random
from statistics import fmean

from .hetero import OUT, RUNS, check_steps, evaluate, fabric
from .study import write_csv

SEEDS = tuple(range(187, 195))
SIZE = 4194304
METHODS = ('whole', 'group_whole', 'dense', 'group_dense', 'group_fast')
TRIALS = [(count, rate, method, 0)
          for count,rate in [(4,25), (16,25), (32,25), (32,50)] for method in METHODS]
TRIALS += [(32,25,'group_dense',err) for err in (8,16)]
RAW = OUT / 'hetero_stress.csv'


def cases():
    return [(seed, *settings) for settings in TRIALS for seed in SEEDS]


def make(seed, count, rate, mistakes):
    if not 0 <= mistakes <= count <= 32:
        raise ValueError('invalid number of degraded leaves')
    rng = random.Random(seed)
    leaves = list(range(32))
    rng.shuffle(leaves)
    directions = [rng.randrange(4) for _ in leaves]
    slow = {i: directions[i] for i in leaves[:count]}
    fab = replace(fabric(128, 'clean', seed), reduced=rate, slow_links=tuple(sorted(slow.items())))
    # Independent permutation of affected leaves. Always switch to a different spine.
    affected = leaves[:count]
    rng.shuffle(affected)
    for i in affected[:mistakes]:
        slow[i] = (slow[i] + rng.randrange(1, 4)) % 4
    return fab, replace(fab, slow_links=tuple(sorted(slow.items())))


def signature(fab):
    slow = dict(fab.slow_links)
    return ''.join(str(slow.get(i, '-')) for i in range(fab.leaves))


def stress_steps(steps, rows, slow):
    """Track how many bytes have a low-capacity pair on the same barrier."""
    totals, diff, same = Counter(), Counter(), Counter()
    for row in rows:
        a, b = int(row['src'])//4, int(row['dst'])//4
        if a == b:
            continue
        step, size = int(row['step']), int(row['bytes'])
        totals[step] += size
        if a in slow and b in slow:
            (diff if slow[a] != slow[b] else same)[step] += size
    if any(totals[s['step']] != s['cross_bytes'] for s in steps):
        raise ValueError('cross-leaf accounting mismatch')
    return dict(distinct_bytes=sum(diff.values()), same_slow_bytes=sum(same.values()),
                exposed_bytes=sum(totals[t] for t in diff))


def trial(seed, count, rate, method, errors):
    fab, obs = make(seed, count, rate, errors)
    work = RUNS / 'stress' / f'{seed}-{count}-{rate}-{method}-{errors}'
    record, steps = evaluate(work, fab, SIZE, method, seed, grouping=obs)
    with (work/'flows.csv').open() as f:
        diag = stress_steps(steps, csv.DictReader(f), dict(fab.slow_links))
    keys = dict(seed=seed, slowed=count, rate=rate, method=method, errors=errors)
    record = dict(**keys, actual=signature(fab), grouping=signature(obs), **record, **diag)
    check_row(record)
    return record, [dict(**keys, **s) for s in steps]


def check_row(row):
    seed, count, rate, method, errors = key(row)
    fab, obs = make(seed, count, rate, errors)
    if (row['actual'], row['grouping']) != (signature(fab), signature(obs)):
        raise ValueError('slow layout mismatch')
    if (int(row['bytes']), int(row['cross_bytes']), int(row['rounds'])) != (254*SIZE, 62*SIZE, 14):
        raise ValueError('incorrect AllReduce volume')
    qps = int(row['qps'])
    if ((method.endswith('dense') and qps != 5632) or
            (method.endswith('whole') and qps != 1792) or
            (method.endswith('fast') and not 1792 <= qps <= 2432)):
        raise ValueError('invalid QP count')
    same, diff, exposed = (int(row[k]) for k in ('same_slow_bytes','distinct_bytes','exposed_bytes'))
    if not (0 <= same and 0 <= diff <= exposed <= 62*SIZE and same + diff <= 62*SIZE):
        raise ValueError('invalid link counts')
    if not math.isfinite(float(row['span_us'])) or not 0 < float(row['bound_us']) <= float(row['span_us']):
        raise ValueError('invalid completion time')


def key(r):
    return int(r['seed']), int(r['slowed']), int(r['rate']), r['method'], int(r['errors'])


def validate(rows):
    if [key(r) for r in rows] != cases():
        raise ValueError('missing, duplicate or unordered trials')
    for row in rows:
        check_row(row)


def audit_steps(record, steps):
    """Independently reconstruct the expected barrier exposure from leaf IDs."""
    check_row(record)
    seed, count, rate, method, errors = key(record)
    fab, obs = make(seed, count, rate, errors)
    actual, seen = dict(fab.slow_links), dict(obs.slow_links)
    order = list(range(32))
    if method.startswith('group_'):
        # Equivalent to lexicographic ordering of the four impairment bits,
        # written independently for the one-slow-link-per-leaf experiment.
        order.sort(key=lambda a: -seen.get(a, 4))
    check_steps(record, steps, ranks=128, payload=SIZE)
    expected = Counter()
    for t, step in enumerate(steps):
        level = min(t, 13-t)
        cross = int(step['cross_bytes'])
        if cross:
            diff = 0
            for i, a in enumerate(order):
                b = order[i ^ (1 << (level-2))]
                if a in actual and b in actual:
                    if actual[a] != actual[b]:
                        diff += cross//32
                    else:
                        expected['same_slow_bytes'] += cross//32
            if diff:
                expected['distinct_bytes'] += diff
                expected['exposed_bytes'] += cross
    for name in ('same_slow_bytes','distinct_bytes','exposed_bytes'):
        if expected[name] != int(record[name]):
            raise ValueError(f'inconsistent aggregate {name}')


def compare(records):
    by_case = {key(r): r for r in records}
    if len(by_case) != len(records):
        raise ValueError('duplicate contrast')
    validate(records)
    summary = []
    for count, rate, method, errors in TRIALS:
        def group(name, bad=0):
            return [by_case[s,count,rate,name,bad] for s in SEEDS]
        sample = group(method, errors)
        means = {k:fmean(float(r[k]) for r in sample) for k in
                 ('span_us','cross_us','bound_us','qps','distinct_bytes','same_slow_bytes','exposed_bytes')}
        out = dict(slowed=count, rate=rate, method=method, errors=errors, n=len(sample), **means)
        for reference in ('whole', 'dense', 'group_dense'):
            controls = group(reference)
            gains = [100*(1-float(x['span_us'])/float(y['span_us'])) for x,y in zip(sample,controls)]
            out[reference+'_gain_pct'] = 100*(1-means['span_us']/fmean(float(r['span_us']) for r in controls))
            out[reference+'_min_pct'] = min(gains)
            out[reference+'_max_pct'] = max(gains)
            out[reference+'_wins'] = sum(v > 0 for v in gains)
            out[reference+'_ties'] = sum(v == 0 for v in gains)
            out[reference+'_worst_seed'] = SEEDS[gains.index(min(gains))]
        summary.append(out)
    return summary


def report():
    with RAW.open() as f:
        records = list(csv.DictReader(f))
    with (OUT/'hetero_stress_steps.csv').open() as f:
        steps = list(csv.DictReader(f))
    if len(steps) != 14*len(records):
        raise ValueError('incorrect number of stages')
    for i, record in enumerate(records):
        audit_steps(record, steps[14*i:14*i+14])
    write_csv(OUT/'hetero_stress_summary.csv', compare(records))


def run(workers):
    matrix = cases()
    results = []
    print(len(matrix), 'trials', 254*SIZE*len(matrix), 'bytes', flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for args, result in zip(matrix, pool.map(lambda a: trial(*a), matrix)):
            results.append(result)
            print(len(results), *args, result[0]['span_us'], 'us', flush=True)
    records = [row for row, _ in results]
    validate(records)
    write_csv(RAW, records)
    write_csv(OUT/'hetero_stress_steps.csv', [s for _, steps in results for s in steps])
    report()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, choices=(1, 2), default=2)
    p.add_argument('--report', action='store_true')
    args = p.parse_args()
    if args.report:
        report()
    else:
        run(args.workers)
