"""Run the preregistered selective MoE split experiments on SimAIReplay."""
from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from struct import Struct

from .diagnostics import read
from .evaluate import check_run
from .exchange import Scenario, demands, verify_plan
from .lab import ROOT, Fabric, Flow
from .study import digest, execute, parallel, sha

BASE = ROOT / 'studies/moebudget'
CACHE = ROOT / 'runs/moebudget'
SEEDS = tuple(range(8711, 8719))
NEW_SEEDS = tuple(range(8811, 8819))
SCALE_SEEDS = tuple(range(8911, 8919))
SUITES = ('primary', 'paced', 'scale')
PACED = ('count', 'greedy', 'size2', 'size4', 'heat4',
         'greedy-wave', 'size2-wave', 'size4-wave', 'heat4-wave', 'heat4-half')
BUDGET = ('first4', 'size4', 'heat4', 'heat4equal', 'size2')
POLICIES = ('count', 'greedy', *BUDGET, 'ct1', 'ct4', 'full')
# Bytes, actual spine, observed payload packet count, completion (ns), in traffic order.
OBS = Struct('<IBHI')


@dataclass(frozen=True)
class Case:
    hosts: int
    tokens: int
    shape: str
    network: str

    @property
    def policies(self):
        # Identical streams and parameters. Do not run equivalent full and ct4 twice.
        return POLICIES[:-1] if self.network == 'healthy' else POLICIES

    @property
    def scenario(self):
        # This object supplies the message matrix and endpoint validation only.
        return Scenario(self.hosts, self.shape, self.tokens, 100)


CASES = {
    'focus': Case(128, 16, 'hot', 'single'),
    'healthy': Case(128, 16, 'hot', 'healthy'),
    'broad': Case(128, 16, 'hot', 'many'),
    'ordinary': Case(128, 16, 'moe', 'single'),
    'small': Case(64, 16, 'hot', 'single'),
    'volume': Case(64, 32, 'hot', 'single'),
    'large': Case(256, 16, 'hot', 'single'),
}


def grid(suite='primary'):
    if suite not in SUITES:
        raise ValueError('unknown experiment suite')
    if suite == 'scale':
        return [('large', seed, p) for seed in SCALE_SEEDS for p in PACED if p != 'heat4-half']
    return [(label, seed, p) for label, c in CASES.items() if label != 'large'
            for seed in (NEW_SEEDS if suite == 'paced' else SEEDS)
            for p in (PACED if suite == 'paced' else c.policies)]


def archives(suite):
    """Keep each lossless observation archive small enough for repository uploads."""
    groups = defaultdict(list)
    width = 2 if suite == 'scale' else 4
    trials = grid(suite)
    first = trials[0][1]
    for label, seed, policy in trials:
        start = seed - (seed - first) % width
        key = f'{suite}-{label}-{start}-{start + width - 1}.gz'
        groups[key].append((label, seed, policy))
    return groups


@lru_cache(maxsize=48)
def traffic(case, seed):
    matrix = demands(case.scenario, seed)
    incoming = Counter()
    for _, dst, n in matrix:
        incoming[dst // 8] += n
    hot = max(range(case.hosts // 8), key=incoming.__getitem__)
    slow = {'healthy': (), 'many': range(case.hosts // 8), 'single': (hot,)}[case.network]
    fabric = Fabric(case.hosts // 8, slow_links=tuple((i, i % 4) for i in slow), reduced=25)
    return matrix, fabric, incoming, hot


def ct_port(nic, width, index):
    """CTCCL §3.2 Eqs. 1–3. This is the logical port representative, not the ns-3 port."""
    if width not in (1, 2, 4) or nic < 0 or not 0 <= index < width:
        raise ValueError('bad NIC or QP index')
    return 0xC000 + ((nic * width + index) * 4096) % 16384


def four_way(n, slow):
    """One thirteenth for each constrained path, then equal residual shares."""
    free = 4 - len(slow)
    weight = [free if p in slow else 13 - len(slow) for p in range(4)]
    denom = sum(weight)
    parts = [(n * x) // denom for x in weight]
    order = sorted(range(4), key=lambda p: -(n * weight[p] % denom))
    for p in order[:n - sum(parts)]:
        parts[p] += 1
    return parts


def select(matrix, policy, incoming, rates):
    """Per-source competition for three extra QP transmissions, with stable input ties."""
    if policy not in BUDGET:
        return set()
    by_source = defaultdict(list)
    for i, (u, v, n) in enumerate(matrix):
        score = n
        if policy.startswith('heat'):
            # Common multiplier for exact integer comparison across 325 and 400 Gb/s.
            score *= incoming[v // 8] * (5200 // sum(rates[v // 8]))
        elif policy == 'first4':
            score = 0
        by_source[u].append((-score, i))
    count = 3 if policy == 'size2' else 1
    return {i for group in by_source.values() if len(group) >= 3
            for _, i in sorted(group)[:count]}


def route(matrix, fabric, incoming, policy):
    if policy not in POLICIES:
        raise ValueError('unknown policy')
    if policy == 'count':
        return [Flow(0, u, v, n) for u, v, n in matrix]

    slow = set(fabric.slow_links)
    rates = [[25 if (a, p) in slow else 100 for p in range(4)] for a in range(fabric.leaves)]
    selected = select(matrix, policy, incoming, rates)
    up, down = Counter(), Counter()
    plan = defaultdict(list)
    order = sorted(range(len(matrix)), key=lambda i: (i not in selected, -matrix[i][2]))
    for i in order:
        u, v, n = matrix[i]
        a, b = u // 8, v // 8

        def assign(p, amount):
            up[a, p] += amount
            down[b, p] += amount
            plan[i].append(Flow(0, u, v, amount, p))

        if policy in ('ct1', 'ct4'):
            width = int(policy[-1])
            for j in range(width):
                p = (ct_port(u % 8, width, j) - 0xC000) // 4096
                assign(p, n // width)
        elif policy == 'full' or (i in selected and policy != 'size2'):
            limited = {p for p in range(4) if min(rates[a][p], rates[b][p]) < 100}
            for p, amount in enumerate(four_way(n, set() if policy == 'heat4equal' else limited)):
                assign(p, amount)
        else:
            width = 2 if i in selected else 1
            part = n // width

            def key(p):
                x = (up[a, p] + part) * (100 // rates[a][p])
                y = (down[b, p] + part) * (100 // rates[b][p])
                return max(x, y), x + y, (p - u - a - b) % 4

            available = set(range(4))
            for _ in range(width):
                chosen = min(available, key=key)
                assign(chosen, part)
                available.remove(chosen)
    return [f for i in range(len(matrix)) for f in plan[i]]


def stagger(flows, suffix, fabric, incoming, hot):
    if not suffix:
        return flows
    slots = {'wave': 8, 'half': 16}[suffix]
    capacity = 325 if (hot, hot % 4) in fabric.slow_links else 400
    unit_ns = incoming[hot] * 8 / (slots * capacity)
    return [replace(f, start_ns=round(((f.src // 8 + f.src % 8) % 8) * unit_ns))
            if f.dst // 8 == hot else f for f in flows]


def cell(label, seed, policy):
    case = CASES[label]
    matrix, fabric, incoming, hot = traffic(case, seed)
    rule, _, suffix = policy.partition('-')
    proposed = route(matrix, fabric, incoming, rule)
    verify_plan(case.scenario, matrix, proposed, rule)
    flows = stagger(proposed, suffix, fabric, incoming, hot)
    backend = 'count' if policy == 'count' else 'fixed'
    work = CACHE / f'{label}-{seed}-{policy}'
    m = execute(work, fabric, flows, backend, seed, audit=True, buffer_mib=128)
    cfg = (work / 'SimAI.conf').read_text().splitlines()
    if 'BUFFER_SIZE 128' not in cfg:
        raise ValueError('incorrect switch buffer')
    audit = check_run(work, dict(policy=backend, seed=seed, **m), paths=True)
    rows = read(work)
    if len(rows) != audit['observed'] or len(flows) != m['n']:
        raise ValueError('incomplete audit')
    payload = bytearray()
    for f, r in zip(flows, rows, strict=True):
        if (r['ready_ns'] != f.start_ns or r['launch_ns'] != f.start_ns or r['observed'] not in range(4)
                or r['observed'] != r['path'] or f.path not in (-1, r['observed'])):
            raise ValueError('bad path or release')
        payload.extend(OBS.pack(r['bytes'], r['observed'], r['packets'], r['finish_ns']))
    (work / 'observations.bin').write_bytes(payload)
    return dict(case=label, seed=seed, policy=policy, hosts=case.hosts, tokens=case.tokens,
                shape=case.shape, network=case.network, hot_leaf=hot, logical=len(matrix),
                qp_count=m['n'], checked=audit['observed'], bytes=m['bytes'],
                pfc_pause=m['pfc_pause'], drops=(work / 'console.log').read_text().count('Drop: queue:'),
                logical_sha=digest(json.dumps(matrix)), input_sha=m['input_sha'],
                topology_sha=sha(work / 'topo.txt'), fct_sha=sha(work / 'fct.txt'),
                obs_sha=sha(work / 'observations.bin'), config_sha=sha(work / 'SimAI.conf'),
                executable=audit['executable'])


def package(suite):
    directory = BASE / 'observations'
    directory.mkdir(parents=True, exist_ok=True)
    for filename, group in archives(suite).items():
        target = directory / filename
        temp = target.with_suffix('.tmp')
        with temp.open('wb') as out, gzip.GzipFile(filename='', fileobj=out, mode='wb', mtime=0) as gz:
            for label, seed, policy in group:
                gz.write((CACHE / f'{label}-{seed}-{policy}/observations.bin').read_bytes())
        temp.replace(target)


def run(workers=3, suite='primary'):
    if workers not in (1, 2, 3):
        raise ValueError('use 1–3 workers')
    parallel(grid(suite), cell, workers, BASE / f'{suite}-runs.csv')
    package(suite)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--suite', choices=SUITES, default='primary')
    args = parser.parse_args()
    run(args.workers, args.suite)
