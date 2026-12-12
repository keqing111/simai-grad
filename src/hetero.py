"""Equal-byte Rabenseifner schedules with heterogeneous leaf-spine links."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import csv
import json
import math
from pathlib import Path
import random
from statistics import fmean

from .lab import Fabric, ROOT
from .pilots import allreduce
from .study import execute, verify_fct, write_csv

METHODS = ('flat', 'local', 'whole', 'group_whole', 'split', 'group_split',
           'dense', 'group_dense', 'fast', 'group_fast')
OUT = ROOT / 'results/diversity'
RUNS = ROOT / 'runs/hetero'


def fabric(n, pattern, seed):
    leaves = n // 4
    if n < 16 or n & (n-1):
        raise ValueError('expected power-of-two ranks >= 16')
    if pattern == 'mixed':
        slots = [i % 4 for i in range(leaves)]
        random.Random(seed).shuffle(slots)
        links = tuple(enumerate(slots))
    elif pattern == 'aligned':
        links = tuple((i, 0) for i in range(leaves))
    elif pattern == 'single':
        links = ((0, 0),)
    elif pattern == 'clean':
        links = ()
    else:
        raise ValueError(pattern)
    return Fabric(leaves=leaves, per_leaf=4, spines=4, edge=200, trunk=100,
                  slow_links=links, reduced=25)


def layout(fab, affinity):
    """Logical leaf order, preserving every host's local lane."""
    leaves = list(range(fab.leaves))
    if affinity:
        slow = set(fab.slow_links)
        leaves.sort(key=lambda a: tuple((a, k) in slow for k in range(fab.spines)))
    return [a*fab.per_leaf + i for a in leaves for i in range(fab.per_leaf)]


def assignment(lanes, size, rates, policy):
    """Allocate one direction of a leaf pair. Split at FP32 boundaries only."""
    if min(lanes, size, *rates) <= 0 or size % 4:
        raise ValueError('invalid whole/split message')
    paths = range(len(rates))
    if policy == 'whole':
        # Select the first lanes slots among {j/rate[k] | k, j >= 1}.
        counts = [0] * len(rates)
        for _ in range(lanes):
            k = min(paths, key=lambda p: ((counts[p]+1)/rates[p], -rates[p], p))
            counts[k] += 1
        return [[(p, size)] for p in paths for _ in range(counts[p])]
    if policy == 'dense':
        return [assignment(1, size, rates, 'split')[0] for _ in range(lanes)]
    if policy == 'fast':
        rates = tuple(r if r == max(rates) else 0 for r in rates)
    elif policy != 'split':
        raise ValueError(policy)
    # Intersect the concatenated lane intervals with cumulative capacity cuts.
    # Cumulative floor rounding errs by less than one element per path.
    cuts = [4 * ((lanes * size // 4) * sum(rates[:i]) // sum(rates))
            for i in range(len(rates)+1)]
    result = []
    for i in range(lanes):
        pieces = []
        for p in paths:
            overlap = min((i+1)*size, cuts[p+1]) - max(i*size, cuts[p])
            if overlap > 0:
                pieces.append((p, overlap))
        result.append(pieces)
    return result


def build(fab, size, method, *, grouping=None):
    if grouping is not None and (fab.leaves, fab.per_leaf) != (grouping.leaves, grouping.per_leaf):
        raise ValueError('incompatible grouping')
    if method not in METHODS or size <= 0 or size % (4 * fab.hosts):
        raise ValueError('invalid schedule')
    n = fab.hosts
    logical = layout(grouping or fab, method.startswith('group_'))
    if method == 'flat':
        return allreduce(logical, size, 'rab', paths=fab.spines)
    # The shared generator uses partner masks n/2,...,1. Reversing the
    # logical bits makes the physical xor order 1,2,... before the gather.
    bits = n.bit_length()-1
    placement = [logical[int(f'{i:0{bits}b}'[::-1], 2)] for i in range(n)]
    base = allreduce(placement, size, 'rab')
    slow = set(fab.slow_links)
    cache = {}
    flows = []
    for f in sorted(base, key=lambda x: (x.step, x.src)):
        a, lane = divmod(f.src, fab.per_leaf)
        b = f.dst // fab.per_leaf
        if a == b or method == 'local':
            flows.append(replace(f, path=lane % fab.spines))
            continue
        key = (a, b, f.size)
        if key not in cache:
            rates = tuple(fab.reduced if (a,k) in slow or (b,k) in slow else fab.trunk
                          for k in range(fab.spines))
            cache[key] = assignment(fab.per_leaf, f.size, rates, method.split('_')[-1])
        for path, amount in cache[key][lane]:
            flows.append(replace(f, size=amount, path=path))
    return flows


def certify(flows, n, size):
    """Check individual contribution sets and data intervals in the network DAG."""
    levels = n.bit_length()-1
    if n < 2 or n != 1 << levels or size % (4*n) or size <= 0:
        raise ValueError('incompatible vector')
    stages = [[] for _ in range(2 * levels)]
    for f in flows:
        if (f.job != 0 or not 0 <= f.step < len(stages) or f.src == f.dst
                or min(f.src, f.dst) < 0 or max(f.src, f.dst) >= n
                or f.size <= 0 or f.size % 4 or f.start_ns or f.gap_ns):
            raise ValueError('invalid message')
        stages[f.step].append(f)
    # Reconstruct relative hypercube coordinates from the partner graph.
    # A per-pair comparison of physical IDs is inconsistent after permutation.
    # Use the same logical bit for ALL pairs in a halving round.
    coord = {0: 0}
    for t, stage in enumerate(stages[:levels]):
        peers = {f.src: f.dst for f in stage}
        for i, pos in list(coord.items()):
            if i not in peers or peers[i] in coord:
                raise ValueError('missing or repeated logical dimension')
            coord[peers[i]] = pos | (1 << t)
    # At each barrier, every rank owns one contiguous data interval, all
    # elements of which have the same contributor set (encoded as a bitset).
    state = [(0, size, 1 << i) for i in range(n)]
    for t, stage in enumerate(stages):
        peers = {f.src: f.dst for f in stage}
        count = Counter()
        for f in stage:
            if peers[f.src] != f.dst or peers.get(f.dst) != f.src:
                raise ValueError('non-reciprocal exchange')
            mask = 1 << min(t, 2*levels-1-t)
            if coord[f.src] ^ coord[f.dst] != mask:
                raise ValueError('inconsistent logical dimension')
            count[f.src] += f.size
        nxt = []
        for i, (lo, hi, u) in enumerate(state):
            if i not in peers or count[i] != (hi-lo) // (2 if t < levels else 1):
                raise ValueError('missing data or incorrect interval length')
            start, end, v = state[peers[i]]
            if t < levels:
                if u & v or (lo, hi) != (start, end):
                    raise ValueError('overlapping contributions or wrong shard')
                mid = (lo+hi)//2
                left = not (coord[i] & (1 << t))
                nxt.append((lo, mid, u | v) if left else (mid, hi, u | v))
            else:
                if u != v or u != (1 << n)-1 or (hi != start and end != lo):
                    raise ValueError('incomplete reduction or nonadjacent shards')
                nxt.append((min(lo, start), max(hi, end), u))
        state = nxt
    if state != [(0, size, (1 << n)-1)] * n:
        raise ValueError('incorrect allreduce')


def audit_rows(fab, flows, rows, *, service=0):
    """Audit barriers and routes; collect per-round serialization bounds."""
    if len(rows) != len(flows):
        raise ValueError('missing completion')
    stages = defaultdict(list)
    for i, (f, r) in enumerate(zip(flows, sorted(rows, key=lambda row: row['id']))):
        same = f.src // fab.per_leaf == f.dst // fab.per_leaf
        route = -1 if same else f.path
        if (r['id'], r['src'], r['dst'], r['job'], r['step'], r['bytes'], r['path'],
            r['observed']) != (i, f.src, f.dst, f.job, f.step, f.size, route, route):
            raise ValueError('QP mismatch or incorrect route')
        if not same and r['packets'] < math.ceil(f.size / 9000):
            raise ValueError('packet audit failed')
        stages[f.step].append(r)
    output = []
    ready = 0
    slow = set(fab.slow_links)
    for step in range(len(stages)):
        stage = stages[step]
        links = Counter()
        end = max(r['finish_ns'] for r in stage)
        total = cross = degraded = 0
        for j, r in enumerate(stage, 1):
            if not (ready == r['ready_ns'] <= r['launch_ns'] < r['finish_ns']
                    and r['launch_ns'] == ready + j*service):
                raise ValueError('missing barrier or invalid QP times')
            src, dst, size, k = r['src'], r['dst'], r['bytes'], r['path']
            total += size
            for d, host in [('tx', src), ('rx', dst)]:
                rate = fab.reduced if host in fab.slow_hosts else fab.edge
                links[d, host, rate] += size
            if k >= 0:
                cross += size
                a, b = src // fab.per_leaf, dst // fab.per_leaf
                if (a,k) in slow or (b,k) in slow:
                    degraded += size
                for d, leaf in [('up', a), ('down', b)]:
                    rate = fab.reduced if (leaf,k) in slow else fab.trunk
                    links[d, (leaf,k), rate] += size
        bound = max(8*b/rate for (_, _, rate), b in links.items())
        output.append(dict(step=step, start_ns=ready, end_ns=end, span_ns=end-ready,
                           bytes=total, cross_bytes=cross, slow_bytes=degraded,
                           qps=len(stage), bound_ns=bound))
        ready = end
    return output


def evaluate(work, fab, size, method, seed, *, service=0, plan=None, grouping=None):
    """Run one DAG on fab. Optional plan or grouping can model stale link data."""
    work = Path(work)
    plan = plan or fab
    if ((plan.leaves, plan.per_leaf, plan.spines) != (fab.leaves, fab.per_leaf, fab.spines)
            or service < 0):
        raise ValueError('incompatible plan or negative service time')
    n = fab.hosts
    flows = build(plan, size, method, grouping=grouping)
    certify(flows, n, size)
    options = {'extra': [0, 0, service]} if service else {}
    stats = execute(work, fab, flows, 'fixed', seed, audit=True, **options)
    with (work/'flows.csv').open() as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    verify_fct(work, rows)
    steps = audit_rows(fab, flows, rows, service=service)
    if (sum(r['bytes'] for r in steps) != 2*(n-1)*size
            or stats['bytes'] != 2*(n-1)*size or stats['n'] != len(flows)
            or stats['span_us'] != steps[-1]['end_ns']/1000):
        raise ValueError('aggregate mismatch')
    record = dict(rounds=len(steps), qps=len(flows), bytes=stats['bytes'],
                  cross_bytes=sum(s['cross_bytes'] for s in steps),
                  slow_bytes=sum(s['slow_bytes'] for s in steps),
                  bound_us=sum(s['bound_ns'] for s in steps)/1000,
                  cross_us=sum(s['span_ns'] for s in steps if s['cross_bytes'])/1000,
                  span_us=stats['span_us'], pfc=stats['pfc_pause'],
                  input_sha=stats['input_sha'])
    return record, steps


def trial(n, pattern, seed, size, method, service=0):
    keys = dict(ranks=n, pattern=pattern, seed=seed, payload=size, method=method)
    work = RUNS / f'{n}-{pattern}-{seed}-{size}-{method}'
    if service:
        keys['service_ns'] = service
        work = work.with_name(f'{work.name}-cost{service}')
    record, steps = evaluate(work, fabric(n, pattern, seed), size, method, seed, service=service)
    return dict(**keys, **record), [dict(**keys, **s) for s in steps]


def cases(suite):
    if suite == 'pilot':
        return [(32, 'mixed', 180, size, m)
                for size in [65536, 1048576, 4194304] for m in METHODS]
    if suite == 'main':
        return [(128, 'mixed', seed, s, m)
                for s in [1048576, 4194304, 65536] for seed in range(181, 186)
                for m in METHODS]
    if suite == 'control':
        return [(128, pattern, 186, s, m)
                for pattern in ['clean', 'single', 'aligned'] for s in [1048576, 4194304]
                for m in ('local', 'whole', 'dense', 'group_dense', 'group_fast')]
    if suite == 'scale':
        return [(n, 'mixed', seed, s, m)
                for n in [32, 256] for s in [1048576, 4194304] for seed in range(181, 184)
                for m in ('local', 'whole', 'dense', 'group_dense', 'group_fast')]
    if suite == 'cost':
        return [(128, 'mixed', 181, s, m, delay)
                for delay in [5, 20] for s in [1048576, 4194304]
                for m in ('whole', 'dense', 'group_dense', 'group_fast')]
    raise ValueError(suite)


def compare(records):
    """Ratio of means plus explicitly paired gains over the same seeds."""
    groups = defaultdict(lambda: defaultdict(dict))
    for row in records:
        key = (int(row['ranks']), row['pattern'], int(row['payload']), int(row.get('service_ns', 0)))
        samples = groups[key][row['method']]
        seed = int(row['seed'])
        if seed in samples:
            raise ValueError('duplicate trial')
        samples[seed] = row
    results = []
    for (n, pattern, size, delay), methods in groups.items():
        seeds = sorted(methods['whole'])
        if not seeds or 'dense' not in methods or any(sorted(m) != seeds for m in methods.values()):
            raise ValueError('unpaired seeds')
        def times(method):
            return [float(methods[method][s]['span_us']) for s in seeds]
        for method, samples in methods.items():
            current = times(method)
            means = {k: fmean(float(r[k]) for r in samples.values())
                     for k in ('qps', 'bound_us', 'cross_us')}
            result = dict(ranks=n, pattern=pattern, payload=size, service_ns=delay,
                          method=method, n=len(seeds), mean_us=fmean(current),
                          min_us=min(current), max_us=max(current), **means,
                          total_pfc=sum(int(r['pfc']) for r in samples.values()))
            for base in ('whole', 'dense'):
                ref = times(base)
                gains = [100*(1-x/y) for x, y in zip(current, ref)]
                result[base+'_gain_pct'] = 100*(1-fmean(current)/fmean(ref))
                result[base+'_worst_pct'] = min(gains)
                result[base+'_best_pct'] = max(gains)
                result[base+'_wins'] = sum(g > 0 for g in gains)
            results.append(result)
    return results


def check_steps(record, steps, *, ranks=None, payload=None):
    """Validate exported step tables without access to the simulator or run cache."""
    n = ranks or int(record['ranks'])
    size = payload or int(record['payload'])
    levels = n.bit_length()-1
    if len(steps) != 2*levels or int(record['rounds']) != len(steps):
        raise ValueError('incorrect stage count')
    expected = Counter()
    for t, step in enumerate(steps):
        for key in ('method','ranks','pattern','seed','payload','service_ns','slowed','rate','errors'):
            if record.get(key) != step.get(key):
                raise ValueError('misaligned stage')
        level = min(t, 2*levels-1-t)
        volume = n*(size >> (level+1))
        remote = level < levels-2 if record['method'] == 'flat' else level >= 2
        span = int(step['span_ns'])
        cross = volume if remote else 0
        if (int(step['step']) != t or int(step['start_ns']) != expected['span_ns']
                or int(step['end_ns']) != expected['span_ns'] + span
                or int(step['bytes']) != volume or int(step['cross_bytes']) != cross
                or not 0 <= int(step['slow_bytes']) <= cross
                or not 0 < float(step['bound_ns']) <= span):
            raise ValueError('incorrect stage volume, chronology or bound')
        for name in ('bytes', 'cross_bytes', 'slow_bytes', 'qps', 'span_ns'):
            expected[name] += int(step[name])
        expected['bound_ns'] += float(step['bound_ns'])
        if cross:
            expected['cross_ns'] += span
    for name in ('bytes', 'cross_bytes', 'slow_bytes', 'qps'):
        if expected[name] != int(record[name]):
            raise ValueError(f'inconsistent aggregate {name}')
    for kind in ('span', 'cross', 'bound'):
        if not math.isclose(expected[kind+'_ns']/1000, float(record[kind+'_us']), abs_tol=1e-8):
            raise ValueError(f'inconsistent time {kind}')


def report():
    summary = []
    for suite in ('pilot', 'main', 'scale', 'control', 'cost'):
        with (OUT/f'hetero_{suite}.csv').open() as f:
            records = list(csv.DictReader(f))
        expected = [(*args, 0) if len(args) == 5 else args for args in cases(suite)]
        actual = [(int(r['ranks']), r['pattern'], int(r['seed']), int(r['payload']),
                   r['method'], int(r.get('service_ns', 0))) for r in records]
        if expected != actual:
            raise ValueError(f'incomplete suite {suite}')
        with (OUT/f'hetero_{suite}_steps.csv').open() as f:
            step_rows = list(csv.DictReader(f))
        offset = 0
        for row in records:
            end = offset + int(row['rounds'])
            check_steps(row, step_rows[offset:end])
            offset = end
        if offset != len(step_rows):
            raise ValueError(f'excess stages {suite}')
        summary.extend(dict(suite=suite, **row) for row in compare(records))
    write_csv(OUT/'hetero_summary.csv', summary)


def run(suite, workers):
    items = cases(suite)
    print(len(items), 'trials', sum(2*(n-1)*s for n, _, _, s, *_ in items), 'bytes', flush=True)
    with ThreadPoolExecutor(workers) as pool:
        results = []
        for args, result in zip(items, pool.map(lambda params: trial(*params), items)):
            print(*args, result[0]['span_us'], 'us', flush=True)
            results.append(result)
    write_csv(OUT/f'hetero_{suite}.csv', [row for row, _ in results])
    write_csv(OUT/f'hetero_{suite}_steps.csv', [s for _, steps in results for s in steps])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('suite')
    parser.add_argument('--workers', type=int, default=2, choices=(1, 2))
    parser.add_argument('--ranks', type=int, default=128)
    parser.add_argument('--pattern', choices=['mixed', 'clean', 'single', 'aligned'], default='mixed')
    parser.add_argument('--seed', type=int, default=181)
    parser.add_argument('--payload', type=int, default=4194304)
    parser.add_argument('--method', choices=METHODS, default='group_dense')
    parser.add_argument('--service', type=int, default=0)
    args = parser.parse_args()
    if args.suite == 'one':
        row, steps = trial(args.ranks, args.pattern, args.seed, args.payload, args.method, args.service)
        print(json.dumps(dict(result=row, steps=steps), indent=2))
    elif args.suite == 'report':
        report()
    else:
        run(args.suite, args.workers)
