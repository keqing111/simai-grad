"""Synchronous coflows and receiver credit chains on SimAI's packet replay."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .lab import Fabric, Flow, ROOT
from .study import digest, execute, parallel, rng, verify_fct, write_csv

RELEASE = 10000
# name -> endpoint count, simultaneous coflows
CASES = {'smoke': (32, 8), 'skew': (128, 24), 'large': (256, 31), 'flat': (128, 24)}
METHODS = ('open', 'fifo-4', 'sjf-4', 'tcf-4', 'sebf-4', 'bssi-4', 'greedy-4',
           'insert-4', 'bssi-2', 'insert-2', 'bssi-8', 'insert-8')
PACE = ('open', 'sjf-8', 'tcf-8', 'sebf-8', 'bssi-8', 'greedy-8', 'insert-8',
        'pace-sjf-8', 'pace-tcf-8', 'pace-sebf-8', 'pace-bssi-8',
        'pace-greedy-8', 'pace-insert-8')
FREE = tuple(f'pace-{k}-256' for k in ('sjf', 'tcf', 'sebf', 'bssi', 'greedy', 'insert'))
OUT = ROOT/'results/diversity'


@dataclass(frozen=True)
class Demand:
    coflow: int
    src: int
    dst: int
    size: int


def fabric(case):
    return Fabric(leaves=CASES[case][0]//8)


def workload(case, seed):
    """Every sender has exactly one QP to each of four last-rack receivers."""
    n, jobs = CASES[case]
    fan = (n-8)//jobs
    assert fan * jobs == n - 8
    gen = rng(seed, 234)
    sources = np.stack([gen.permutation(n-8) for _ in range(4)]).reshape(4, jobs, fan)
    job_scale = gen.choice([1, 2, 4, 8], jobs)
    receiver_scale = gen.choice([1, 1, 2, 4, 8], (jobs, 4))
    pieces = gen.integers(1, 4, (jobs, 4, fan))
    result = []
    for j, r, i in itertools.product(range(jobs), range(4), range(fan)):
        b = 4096 * job_scale[j] * receiver_scale[j, r] * pieces[j, r, i]
        result.append(Demand(j, int(sources[r, j, i]), n-8+r,
                             98304 if case == 'flat' else int(b)))
    return result


def loads(demand):
    """Aggregate each simultaneous coflow's port bytes, all ports at equal rate."""
    ports = sorted({x.src for x in demand} | {x.dst for x in demand})
    ids = {p: i for i, p in enumerate(ports)}
    if {x.src for x in demand} & {x.dst for x in demand}:
        raise ValueError('the generator requires separate sender and receiver sets')
    data = [[0] * len(ports) for _ in range(max(x.coflow for x in demand)+1)]
    for x in demand:
        data[x.coflow][ids[x.src]] += x.size
        data[x.coflow][ids[x.dst]] += x.size
    return data


def bssi(matrix):
    """Sincronia Alg. 1, simultaneous unit-weight coflows. Exact ratio ties."""
    left = list(range(len(matrix)))
    weights = [Fraction(1)] * len(left)
    remaining = [sum(col) for col in zip(*matrix)]
    reverse = []
    while left:
        port = remaining.index(max(remaining))
        rank, last = min((weights[j]/matrix[j][port], j)
                         for j in left if matrix[j][port])
        left.remove(last)
        reverse.append(last)
        for j in left:
            weights[j] -= rank * matrix[j][port]
        remaining = [x-y for x, y in zip(remaining, matrix[last])]
    return reverse[::-1]


def objective(sequence, matrix):
    """Sum of heaviest port over all prefixes. No measured network state."""
    return int(np.cumsum(np.asarray(matrix)[sequence], axis=0).max(axis=1).sum())


def _greedy(m):
    left = list(range(len(m)))
    seq = []
    used = np.zeros(m.shape[1], dtype=np.int64)
    while left:
        i = int(np.max(used + m[left], axis=1).argmin())
        job = left.pop(i)
        used += m[job]
        seq.append(job)
    return seq


def order(demand, algorithm):
    matrix = loads(demand)
    jobs = list(range(len(matrix)))
    if algorithm == 'bssi':
        return bssi(matrix)
    if algorithm == 'tcf':
        return sorted(jobs, key=lambda j: sum(matrix[j]))
    if algorithm == 'sebf':
        return sorted(jobs, key=lambda j: max(matrix[j]))
    m = np.asarray(matrix)
    if algorithm == 'greedy':
        return _greedy(m)
    if algorithm != 'insert':
        raise ValueError(algorithm)
    # All decisions use the declared batch only. Move each job once to its
    # cheapest insertion point, recomputing prefix costs in parallel by port.
    starts = [bssi(matrix), _greedy(m), sorted(jobs, key=lambda j: max(matrix[j])),
              sorted(jobs, key=lambda j: sum(matrix[j]))]
    seq = min(starts, key=lambda s: objective(s, m)).copy()
    for job in seq.copy():
        old = seq.index(job)
        seq.remove(job)
        prefix = np.vstack((np.zeros(m.shape[1], dtype=np.int64), np.cumsum(m[seq], axis=0)))
        before = np.cumsum(prefix.max(axis=1))
        after = np.cumsum((prefix + m[job]).max(axis=1)[::-1])[::-1]
        cost = before + after
        best = int(cost.argmin())
        seq.insert(best if cost[best] < cost[old] else old, job)
    return seq


def schedule(demand, method):
    """Map a receiver's k independent FIFO credits to k logical replay jobs."""
    if method == 'open':
        return [Flow(RELEASE, x.src, x.dst, x.size) for x in demand]
    paced = method.startswith('pace-')
    algorithm, count = method.removeprefix('pace-').split('-')
    k = int(count)
    if k <= 0:
        raise ValueError('positive credits required')
    by_receiver = defaultdict(list)
    for i, x in enumerate(demand):
        by_receiver[x.dst].append(i)
    if algorithm == 'fifo':
        key = lambda i: i
    elif algorithm == 'sjf':
        key = lambda i: demand[i].size
    else:
        rank = {j: p for p, j in enumerate(order(demand, algorithm))}
        # Longest first within one job to reduce its last chain's straggler.
        key = lambda i: (rank[demand[i].coflow], -demand[i].size)
    flows = [None] * len(demand)
    for r, ids in by_receiver.items():
        pending = [0]*k
        steps = [0]*k
        cumulative = 0
        for i in sorted(ids, key=key):
            lane = pending.index(min(pending))
            x = demand[i]
            earliest = RELEASE + (cumulative*8//100 if paced else 0)
            flows[i] = Flow(earliest, x.src, x.dst, x.size, job=r*k+lane, step=steps[lane])
            cumulative += x.size
            # Service in byte units. Amortize 4 us of propagation over k
            # simultaneous slots sharing a 100 Gbit/s receive port.
            pending[lane] += x.size*k + 50000
            steps[lane] += 1
    return flows


def assess(demand, flows, rows):
    """Common batch release, including waiting for admission. Not ready_ns."""
    if len(rows) != len(flows) or len(rows) != len(demand):
        raise ValueError('missing flow')
    end = {(r['job'], r['step']): r['finish_ns'] for r in rows if r['job'] >= 0}
    jct = defaultdict(int)
    wait, fct, events = [], [], []
    for i, (x, f, r) in enumerate(zip(demand, flows, rows)):
        expected = (i, x.src, x.dst, x.size, f.job, f.step)
        if tuple(r[k] for k in ('id', 'src', 'dst', 'bytes', 'job', 'step')) != expected:
            raise ValueError('inconsistent flow or chain')
        ready = f.start_ns if f.step == 0 else max(f.start_ns, end[(f.job, f.step-1)])
        if r['ready_ns'] != ready or not ready <= r['launch_ns'] < r['finish_ns']:
            raise ValueError('incorrect ACK dependency')
        if not (0 <= r['path'] == r['observed'] < 4 and r['packets'] >= (x.size+8999)//9000):
            raise ValueError('unobserved egress')
        wait.append((r['launch_ns']-RELEASE)/1000)
        fct.append((r['finish_ns']-RELEASE)/1000)
        jct[x.coflow] = max(jct[x.coflow], fct[-1])
        events.extend([(r['launch_ns'], 1, x.dst), (r['finish_ns'], -1, x.dst)])
    peak, active = 0, Counter()
    for _, change, dst in sorted(events):
        active[dst] += change
        peak = max(peak, active[dst])
    jt = list(jct.values())
    matrix = loads(demand)
    slowdown = [t * 12500 / max(matrix[j]) for j, t in jct.items()]
    return dict(mean_us=np.mean(fct), p95_us=np.quantile(fct, .95), p99_us=np.quantile(fct, .99),
                mean_wait_us=np.mean(wait), mean_jct_us=np.mean(jt), p95_jct_us=np.quantile(jt, .95),
                p99_jct_us=np.quantile(jt, .99), max_jct_us=max(jt), peak_rx=peak,
                p95_jct_slowdown=np.quantile(slowdown, .95),
                path_sha=digest(str([(r['id'], r['port'], r['observed']) for r in rows])),
                packets=sum(r['packets'] for r in rows))


def trial(case, seed, method):
    work = ROOT/'runs/incast'/f'{case}-s{seed}-{method}'
    d = workload(case, seed)
    tic = time.perf_counter_ns()
    flows = schedule(d, method)
    plan_us = (time.perf_counter_ns()-tic)/1000
    result = execute(work, fabric(case), flows, 'ecmp', seed, audit=True)
    with (work/'flows.csv').open() as f:
        rows = sorted(({k: int(v) for k, v in r.items()} for r in csv.DictReader(f)),
                      key=lambda r: r['id'])
    verify_fct(work, rows)
    data = assess(d, flows, rows)
    with (work/'pfc.txt').open() as fp:
        pauses = sum(int(line.split()[-1]) == 1 for line in fp)
    if (result['n'], result['bytes'], result['pfc_pause']) != (len(d), sum(x.size for x in d), pauses):
        raise ValueError('manifest totals differ from the workload or pause log')
    limit = int(method.split('-')[-1]) if method != 'open' else len(d)//4
    if data['peak_rx'] > limit or (not method.startswith('pace-') and data['peak_rx'] != limit):
        raise ValueError('wrong credit count')
    return dict(case=case, seed=seed, method=method, hosts=fabric(case).hosts,
                n=len(d), jobs=CASES[case][1], bytes=result['bytes'],
                pairing=digest(str(d)), input_sha=result['input_sha'],
                pfc=result['pfc_pause'], plan_us=plan_us, elapsed_s=result['elapsed_s'], **data)


def paired(baseline, target):
    a, b = np.asarray(baseline), np.asarray(target)
    if (a.ndim != 1 or a.shape != b.shape or not a.size or
            not np.isfinite([a, b]).all() or min(a.min(), b.min()) <= 0):
        raise ValueError('expected paired finite positive durations')
    gains = (1-b/a)*100
    samples = rng(881, 91).choice(gains, (10000, len(gains))).mean(axis=1)
    lo, hi = np.quantile(samples, [.025, .975])
    return dict(wins=int(sum(a > b)), losses=int(sum(a < b)), ties=int(sum(a == b)),
                gain_pct=gains.mean(), lo_pct=lo, hi_pct=hi, worst_pct=gains.min())


def check_pairs(rows, case, seeds, methods):
    expected = sorted(itertools.product([case], seeds, methods))
    actual = sorted((r['case'], int(r['seed']), r['method']) for r in rows)
    if expected != actual:
        raise ValueError('incorrect case, duplicate or missing seed/method')
    for seed in seeds:
        group = [x for x in rows if int(x['seed']) == seed]
        if len({(x['pairing'], x['path_sha'], x['bytes']) for x in group}) != 1:
            raise ValueError('mismatched paired trial')


def suites():
    yield 'smoke', [8800], METHODS, [''], ['insert-4']
    for case in ('skew', 'large'):
        yield case, range(8801, 8813), METHODS, [''], ['insert-4', 'insert-8', 'bssi-8']
        yield (case, range(8813, 8825), PACE+FREE, ['_pace', '_uncapped'],
               ['pace-bssi-8', 'pace-greedy-8', 'pace-insert-8', 'pace-insert-256'])
    yield 'flat', range(8813, 8819), PACE, ['_pace'], ['pace-insert-8', 'pace-bssi-8']


def summarize(verify):
    summary, differences, receipts = [], [], []
    metrics = ('mean_jct_us', 'p95_jct_us', 'p99_jct_us', 'max_jct_us', 'p95_jct_slowdown',
               'mean_us', 'p95_us', 'p99_us')
    for case, seeds, methods, suffixes, targets in suites():
        rows = []
        for suffix in suffixes:
            with (OUT/f'incast_{case}{suffix}.csv').open() as f:
                rows.extend(csv.DictReader(f))
        check_pairs(rows, case, seeds, methods)
        if verify:
            for row in rows:
                seed, method = int(row['seed']), row['method']
                work = ROOT/'runs/incast'/f'{case}-s{seed}-{method}'
                if not (work/'manifest.json').exists():
                    raise ValueError(f'missing cached completion in {work}')
                # execute() checks executable, original traffic, topology,
                # config and raw-log hashes before any cache hit.
                check = trial(case, seed, method)
                if any(str(v) != row[k] for k, v in check.items() if k != 'plan_us'):
                    raise ValueError(f'wrong metrics at {work}')
                m = json.loads((work/'manifest.json').read_text())
                h = m['hashes']
                receipts.append(dict(case=case, seed=seed, method=method,
                                     executable_sha=m['executable_sha'], topo_sha=h['topo.txt'],
                                     config_sha=h['SimAI.conf'], traffic_sha=h['traffic.txt'],
                                     flows_sha=h['flows.csv'], fct_sha=h['fct.txt'], pfc_sha=h['pfc.txt']))
        name = case + suffixes[0]
        data = {}
        for method in methods:
            group = sorted((r for r in rows if r['method'] == method), key=lambda r: int(r['seed']))
            data[method] = {k: [float(r[k]) for r in group]
                            for k in (*metrics, 'mean_wait_us', 'peak_rx')}
            summary.append(dict(suite=name, method=method, seeds=len(group),
                                trials=len(group), flows=sum(int(r['n']) for r in group),
                                packets=sum(int(r['packets']) for r in group),
                                bytes=sum(int(r['bytes']) for r in group),
                                pfc=sum(int(r['pfc']) for r in group),
                                median_plan_us=np.median([float(r['plan_us']) for r in group]),
                                **{k: np.mean(values) for k, values in data[method].items()}))
        if len(seeds) > 1:
            for target, baseline, metric in itertools.product(targets, methods, metrics):
                if target != baseline:
                    differences.append(dict(suite=name, target=target, baseline=baseline,
                                            metric=metric, seeds=len(seeds),
                                            **paired(data[baseline][metric], data[target][metric])))
        print(name, len(rows), 'paired trials', flush=True)
    if verify:
        write_csv(OUT/'incast_receipts.csv', receipts)
    write_csv(OUT/'incast_summary.csv', summary)
    write_csv(OUT/'incast_pairs.csv', differences)
    print({k: sum(r[k] for r in summary) for k in ('trials', 'flows', 'bytes', 'packets', 'pfc')})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('case', choices=CASES, nargs='?')
    p.add_argument('--seeds', nargs='+', type=int)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--pace', action='store_true')
    mode.add_argument('--uncapped', action='store_true')
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--summary', action='store_true')
    p.add_argument('--workers', type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    if args.verify or args.summary:
        return summarize(args.verify)
    if not args.case:
        p.error('select a case, --verify or --summary')
    methods = PACE if args.pace else FREE if args.uncapped else METHODS
    suffix = '_pace' if args.pace else '_uncapped' if args.uncapped else ''
    standard = next((list(seeds) for case, seeds, _, suffixes, _ in suites()
                     if case == args.case and suffix in suffixes), [8800])
    args.seeds = args.seeds or standard
    work = list(itertools.product([args.case], args.seeds, methods))
    if len(set(work)) != len(work):
        raise ValueError('duplicate seed')
    if args.seeds != standard:
        suffix += '_custom_' + digest(str(args.seeds))[:10]
    table = OUT/f'incast_{args.case}{suffix}.csv'
    parallel(work, trial, args.workers, table)
    with table.open() as inp:
        rows = list(csv.DictReader(inp))
    check_pairs(rows, args.case, args.seeds, methods)


if __name__ == '__main__':
    main()
