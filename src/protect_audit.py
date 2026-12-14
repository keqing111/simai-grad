"""Offline verification of the two train/KV studies, optionally from original QP logs."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

from . import protect, protect_ack
from .lab import render
from .study import digest, sha

OUT = protect.OUT
STAGES = {'initial': protect, 'holdout': protect_ack}
PAYLOAD = 'timings.jsonl.gz'
TABLES = ('trials.csv', 'summary.csv', 'effects.csv')
# Enumerate the entire empirical paired bootstrap distribution for six seeds.
BOOT = np.indices((6,) * 6, dtype=np.int8).reshape(6, -1)
PAIRS = {
    'initial': (('fit', 'static'), ('fit', 'shared'), ('fit', 'pin'), ('fit', 'idle'),
                ('fit', 'fit-rack'), ('static', 'pin'), ('pin', 'shared')),
    'holdout': (('both-static', 'base-static'), ('train-static', 'base-static'),
                ('kv-static', 'base-static'), ('both-static', 'train-static'),
                ('prio-static', 'base-static'), ('both-static', 'prio-static'),
                ('both-fit', 'both-static'), ('both-fit', 'both-idle'),
                ('both-fit', 'both-fit-rack'), ('both-fit', 'prio-fit'),
                ('both-fit', 'prio-pin'), ('both-fit', 'prio-static'),
                ('both-fit', 'base-fit'), ('both-fit', 'base-pin'),
                ('both-fit', 'both-pin'), ('prio-fit', 'prio-static')),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def reference(stage, policy):
    if stage == 'initial':
        return 'iso-shared' if policy in ('shared', 'iso-shared') else 'iso-pin'
    ack = policy.split('-')[0]
    family = {'train': 'both', 'kv': 'base'}.get(ack, ack)
    return family + '-iso'


def inspect(stage, key):
    """Check raw QP files and reduce to barrier times, KV timings and counters."""
    from .evaluate import check_run
    jobs, rate, seed, policy = key
    work, m, traffic, binary, mode = STAGES[stage].setup(*key)
    obj = json.loads((work / 'manifest.json').read_text())
    cfg = obj['parameters']
    require(cfg == dict(stream=digest(render(protect.FAB, traffic)),
                        topology=digest(protect.FAB.topology()), policy=mode,
                        seed=seed, options=dict(audit=True, timeout=600)), f'wrong config {work}')
    report = check_run(work, dict(obj['summary'], policy=mode, seed=seed), True)
    require(report['executable'] == sha(binary), f'wrong binary {work}')
    require(report['observed'] == len(traffic), 'missing observed cross-rack path')
    with (work / 'flows.csv').open() as f:
        rows = sorted(({k: int(v) for k, v in r.items()} for r in csv.DictReader(f)),
                      key=lambda r: r['id'])
    kv, bg = rows[:m.n], rows[m.n:]
    require(all(0 <= r['path'] < 4 for r in rows), 'invalid spine')
    if policy not in ('shared', 'iso-shared'):
        require(all(r['path'] == r['job'] for r in bg), 'training data path changed')
    require(sum(r['bytes'] for r in bg) == 14 * m.train_bytes * m.iters * jobs, 'wrong bytes')
    require(len(bg) == 48 * m.iters * jobs, 'wrong training volume')
    timings = []
    for j in range(jobs):
        job = [r for r in bg if r['job'] == j]
        steps = []
        for i in range(0, len(job), 8):
            block = job[i:i+8]
            start = block[0]['ready_ns']
            require(len(block) == 8 and all(r['step'] == i // 8 and r['ready_ns'] == start
                                           for r in block), 'incomplete or unsynchronized step')
            steps.append([start, max(r['finish_ns'] for r in block)])
        timings.append(steps)
    ack = {}
    if stage == 'holdout':
        family = policy.split('-')[0]
        for r in rows:
            require(r['ack_path'] == r['ack_seen'] and 0 <= r['ack_seen'] < 4 and r['acks'] > 0,
                    'unobserved ACK')
            require((r['ack_q'] == 0) == (family == 'prio'), 'incorrect ACK queue')
            require(1 <= r['probes'] <= 64512, 'invalid probe count')
            if family == 'both' or family == ('train' if r['job'] >= 0 else 'kv'):
                require(r['path'] == r['ack_seen'], 'asymmetric route')
        # Only the two 512 KiB D->P rounds per iteration have reverse ACKs
        # traversing both directed trunks used by P->D KV data. Stratify by
        # reverse spine, including gaps with no KV, without reading queue state.
        reverse = [r for r in bg if r['src'] >= 32 and r['dst'] < 32]
        require(len(reverse) == 8 * 28 * jobs and all(r['bytes'] == 524288 for r in reverse),
                'wrong reverse-direction training sample')
        ack = dict(ack_packets=sum(r['acks'] for r in rows), nacks=sum(r['nacks'] for r in rows),
                   train_ack_other=sum(r['path'] != r['ack_seen'] for r in bg),
                   kv_ack_other=sum(r['path'] != r['ack_seen'] for r in kv),
                   mean_probes=np.mean([r['probes'] for r in rows]),
                   max_probes=max(r['probes'] for r in rows))
        for group in ('ordinary', 'reserved'):
            times = [(r['finish_ns'] - r['ready_ns']) / 1000 for r in reverse
                     if (r['ack_seen'] >= jobs) == (group == 'ordinary')]
            ack[group + '_count'] = len(times)
            ack[group + '_us'] = np.mean(times) if times else ''
    return dict(stage=stage, jobs=jobs, rate=rate, seed=seed, policy=policy, mode=mode,
                exe=report['executable'], conf=obj['hashes']['SimAI.conf'], input_sha=cfg['stream'],
                qp_sha=obj['hashes']['fct.txt'], observed=report['observed'],
                flow_sha=obj['hashes']['flows.csv'], pfc=obj['summary']['pfc_pause'],
                train_links=sum(r['up_n'] + r['down_n'] for r in bg),
                train_paths=digest(json.dumps([(r['src'], r['dst'], r['bytes'], r['port'],
                                                r['path'], r.get('ack_seen', -1)) for r in bg])),
                steps=timings, ack=ack,
                kv=[[r[k] for k in ('ready_ns', 'launch_ns', 'finish_ns', 'bytes',
                                     'path', 'estimate_ns')] for r in kv])


def check_barriers(steps, jobs, iters=28, gap=150000):
    require(len(steps) == jobs, 'missing jobs')
    ends, gaps = [], []
    for rounds in steps:
        require(len(rounds) == iters * 6, 'wrong step count')
        prev, intervals = 0, []
        for step, (start, end) in enumerate(rounds):
            compute = gap if step and step % 6 == 0 else 0
            require(start == prev + compute and end > start, 'broken barrier')
            if compute:
                intervals.append((prev, start))
            prev = end
        ends.append(prev)
        gaps.append(intervals)
    return ends, gaps


def borrow_status(rule, chosen, ready, finish, estimate, ends, gaps):
    """Identify borrowing and observed overruns without looking ahead at decision time."""
    require(0 <= chosen < 4, 'bad spine')
    if chosen >= len(ends) or ready >= ends[chosen] or rule not in ('static', 'fit', 'idle'):
        return 0, 0
    require(rule != 'static', 'static partition used while reserved')
    window = [b for a, b in gaps[chosen] if a <= ready < b]
    require(len(window) == 1, 'borrow outside gap')
    if rule == 'fit':
        require(0 < estimate <= window[0] - ready - 5000, 'oversized loan')
    return 1, int(finish > window[0])


def individual(record):
    r = record
    stage, jobs, rate, seed, policy = (r[k] for k in ('stage', 'jobs', 'rate', 'seed', 'policy'))
    ends, gaps = check_barriers(r['steps'], jobs)
    require(len(r['kv']) == 288 and r['observed'] == 288 + jobs * 28 * 48, 'wrong QP count')
    if policy in STAGES[stage].REFS:
        require(max(ends) < min(x[0] for x in r['kv']), 'overlapping control')
    rule = next((g for g in ('static', 'fit', 'idle') if g in policy.split('-')), 'free')
    if rule == 'static':
        require(r['train_links'] == 0, 'training data links busy under static isolation')
    borrows, late = 0, 0
    delays, waits = [], []
    for ready, launch, finish, size, path, estimate in r['kv']:
        require(0 <= ready <= launch < finish and size > 0, 'bad timing')
        used, over = borrow_status(rule, path, ready, finish, estimate, ends, gaps)
        borrows += used
        late += over
        delays.append((finish - ready) / 1000)
        waits.append((launch - ready) / 1000)
    ack = r['ack']
    require(bool(ack) == (stage == 'holdout'), 'inconsistent ACK observation')
    if ack:
        require(ack['ack_packets'] >= r['observed'], 'missing ACKs')
        family = policy.split('-')[0]
        if family in ('train', 'both'):
            require(ack['train_ack_other'] == 0, 'training path mismatch')
        if family in ('kv', 'both'):
            require(ack['kv_ack_other'] == 0, 'KV path mismatch')
    count = sum(x[3] for x in r['kv'])
    offered = count * 8 / (r['kv'][-1][0] - r['kv'][0][0]) / 1600
    return dict(stage=stage, jobs=jobs, rate=rate, seed=seed, policy=policy,
                train_max_us=max(ends)/1000, train_mean_us=np.mean(ends)/1000,
                kv_mean_us=np.mean(delays), kv_p95_us=np.quantile(delays, .95),
                kv_p99_us=np.quantile(delays, .99), kv_wait_max_us=max(waits),
                observed=r['observed'], kv_bytes=count, train_bytes=14*2**20*28*jobs,
                offered=offered, borrows=borrows, overruns=late,
                train_links=r['train_links'], pfc=r['pfc'],
                **{k: ack.get(k, '') for k in ('train_ack_other', 'kv_ack_other', 'ack_packets',
                                              'nacks', 'mean_probes', 'max_probes', 'ordinary_count',
                                              'reserved_count', 'ordinary_us', 'reserved_us')},
                **{k: r[k] for k in ('mode', 'input_sha', 'qp_sha', 'flow_sha', 'train_paths',
                                      'exe', 'conf')})


def delta(x, y):
    x, y = np.array(x, dtype=float), np.array(y, dtype=float)
    require(len(x) == len(y) == 6 and min(y) > 0, 'six positive paired measurements required')
    values = (x[BOOT].sum(axis=0) / y[BOOT].sum(axis=0) - 1) * 100
    lo, hi = np.quantile(values, [.025, .975])
    return (x.sum()/y.sum()-1)*100, lo, hi


def summaries(data):
    bykey = {(r['stage'], r['jobs'], r['rate'], r['seed'], r['policy']): r for r in data}
    design = {(stage, *key) for stage, module in STAGES.items() for key in module.trials()}
    require(len(data) == len(bykey) and set(bykey) == design, 'unpaired or incomplete matrix')
    require(len({r['conf'] for r in data}) == 1, 'network config drift')
    summary, effects = [], []
    measures = ('train_max_us', 'train_mean_us', 'kv_p95_us', 'kv_mean_us', 'kv_p99_us')
    for stage, module in STAGES.items():
        for jobs, rate in module.CASES:
            def rows(p):
                load = 55 if p in module.REFS else rate
                return [bykey[stage, jobs, load, s, p] for s in module.SEEDS]
            for seed in module.SEEDS:
                for policies in (module.REFS, module.POLICIES):
                    group = [bykey[stage, jobs, 55 if p in module.REFS else rate, seed, p]
                             for p in policies]
                    require(len({r['input_sha'] for r in group}) == 1, 'unpaired input')
            for p in module.POLICIES + (module.REFS if rate == 55 else ()):
                r, ref = rows(p), rows(reference(stage, p))
                require(all(a['train_paths'] == b['train_paths'] and a['kv_bytes'] == b['kv_bytes']
                            for a, b in zip(r, ref)), 'unpaired isolation reference')
                stats = dict(stage=stage, jobs=jobs, rate=rate, policy=p, reference=reference(stage, p),
                             pairs=len(r))
                keys = measures + ('offered', 'kv_wait_max_us', 'train_links', 'borrows', 'overruns',
                                   'pfc', 'train_ack_other', 'kv_ack_other', 'mean_probes',
                                   'ordinary_count', 'reserved_count', 'ordinary_us', 'reserved_us')
                for field in keys:
                    stats[field] = np.mean([a[field] for a in r]) if r[0][field] != '' else ''
                shift = delta([a['train_max_us'] for a in r], [a['train_max_us'] for a in ref])
                stats.update(train_over_iso_pct=shift[0], low_pct=shift[1], high_pct=shift[2])
                summary.append(stats)
            for p, q in PAIRS[stage]:
                for field in measures:
                    x, y = ([a[field] for a in rows(k)] for k in (p, q))
                    point, low, high = delta(x, y)
                    effects.append(dict(stage=stage, jobs=jobs, rate=rate, policy=p, versus=q, metric=field,
                                        change_pct=point, low_pct=low, high_pct=high,
                                        wins=sum(a < b for a, b in zip(x, y))))
    return summary, effects


def payload(records):
    """Canonical compact records retain every KV latency and training barrier."""
    raw = b''.join((json.dumps(r, separators=(',', ':'))+'\n').encode() for r in records)
    return gzip.compress(raw, compresslevel=6, mtime=0)


def table_bytes(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader()
    for row in rows:
        w.writerow({k: (f'{v:.9f}' if isinstance(v, (float, np.floating)) else v)
                    for k, v in row.items()})
    return buf.getvalue().encode()


def size_bound(sizes, gap_ns=150000, margin_ns=5000, rate_gbps=100):
    """An empty path at line rate gives an upper bound on eligible whole requests."""
    limit = (gap_ns - margin_ns) * rate_gbps // 8
    sizes = list(sizes)
    require(limit >= 0 and sizes and min(sizes) > 0, 'invalid capacity bound')
    valid = [v for v in sizes if v <= limit]
    return dict(max_bytes=limit, eligible=len(valid), total=len(sizes),
                eligible_bytes=sum(valid), total_bytes=sum(sizes))


def audit(raw=False, publish=False, root=OUT):
    root = Path(root)
    if publish and not raw:
        raise ValueError('publication requires complete original packet logs')
    target = root / PAYLOAD
    if raw:
        records = []
        for stage, module in STAGES.items():
            for i, key in enumerate(module.trials(), start=1):
                records.append(inspect(stage, key))
                if i % 60 == 0:
                    print('verified', stage, i, flush=True)
    if not publish:
        manifest = root / 'SHA256SUMS'
        require(manifest.read_text() == ''.join(f'{sha(root / k)}  {k}\n' for k in (PAYLOAD, *TABLES)),
                'changed compact evidence')
        released = [json.loads(s) for s in gzip.decompress(target.read_bytes()).splitlines()]
        if raw:
            require(released == records, 'raw and released records disagree')
        records = released
    data = [individual(r) for r in records]
    tables = (data, *summaries(data))
    if publish:
        root.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload(records))
    for name, table in zip(TABLES, tables):
        expected = table_bytes(table)
        if publish:
            (root / name).write_bytes(expected)
        require((root / name).read_bytes() == expected, f'summary does not match {name}')
    if publish:
        (root / 'SHA256SUMS').write_text(''.join(f'{sha(root / k)}  {k}\n' for k in (PAYLOAD, *TABLES)))
    sizes = [kv[3] for r in records if r['stage'] == 'holdout' and r['jobs'] == 2 and
             r['rate'] == 55 and r['policy'] == 'both-fit' for kv in r['kv']]
    print('Full-gap upper bound', size_bound(sizes))
    print('Verified', len(data), 'trials and', sum(r['observed'] for r in data),
          'QPs. Holdout ACKs', sum(r['ack_packets'] or 0 for r in data))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', action='store_true', help='Reopen and validate every original packet run')
    parser.add_argument('--publish', action='store_true', help='Write compact records and summaries')
    args = parser.parse_args()
    audit(args.raw, args.publish)
