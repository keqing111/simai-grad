"""Verify compressed SimAI observations and derive MoE results without running SimAI."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from .lab import Fabric
from .moebudget import BASE, BUDGET, CASES, OBS, SUITES, archives, grid
from .study import digest, sha, write_csv


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@lru_cache(maxsize=96)
def reconstruct(case, seed):
    """Rebuild offered traffic by complete sorting, independently of argpartition."""
    def rng(key):
        return np.random.default_rng(np.random.SeedSequence([seed, key]))

    stream = rng(5301)
    h = case.hosts
    chosen = int(rng(5302).integers(h // 8))
    rows = []
    received, sent, rx, tx = Counter(), Counter(), Counter(), Counter()
    for u in range(h):
        races = stream.exponential(size=(case.tokens, h))
        if case.shape == 'hot':
            races[:, chosen * 8:chosen * 8 + 8] /= 1.6
        targets = np.argsort(races, axis=1)[:, :8] // 8
        for leaf, copies in enumerate(np.bincount(targets.ravel(), minlength=h // 8)):
            if u // 8 == leaf or not copies:
                continue
            v = 8 * leaf + u % 8
            n = int(copies) * 8192
            rows.append((u, v, n))
            received[leaf] += n
            sent[u // 8] += n
            rx[v] += n
            tx[u] += n
    rng(5303).shuffle(rows)
    hot = min(received, key=lambda b: (-received[b], b))
    slow = tuple((a, a % 4) for a in range(h // 8) if case.network == 'many'
                 or (case.network == 'single' and a == hot))
    topo = Fabric(h // 8, slow_links=slow, reduced=25)
    capacity = {a: 400 - 75 * ((a, a % 4) in slow) for a in range(h // 8)}
    access = max(max(rx.values()), max(tx.values())) * .008 / 100
    aggregate = max(n * .008 / capacity[a] for e in (sent, received) for a, n in e.items())
    return (rows, topo, capacity, hot, received, access, max(access, aggregate),
            h * max(rx.values()) / sum(rx.values()))


def verify_mapping(messages, mapping, rule, received, capacity, slow):
    """Check decision priorities and fragment fractions against observed paths."""
    selected = set()
    if rule in BUDGET:
        sources = defaultdict(list)
        for u, v, n in messages:
            sources[u].append((u, v, n))
        for group in sources.values():
            if len(group) < 3:
                continue
            if rule.startswith('heat'):
                group.sort(key=lambda x: -x[2] * received[x[1] // 8] / capacity[x[1] // 8])
            elif rule.startswith('size'):
                group.sort(key=lambda x: -x[2])
            selected.update((u, v) for u, v, _ in group[:3 if rule == 'size2' else 1])
    up, down = Counter(), Counter()
    if rule != 'count':
        messages = sorted(messages, key=lambda m: ((m[0], m[1]) not in selected, -m[2]))
    for u, v, n in messages:
        pieces = mapping[u, v]
        a, b = u // 8, v // 8
        if rule.startswith('ct'):
            width = int(rule[-1])
            expected = {(u * width + j) % 4: n // width for j in range(width)}
            require(pieces == expected, 'CTCCL segment mismatch')
            continue
        if rule == 'full' or ((u, v) in selected and rule != 'size2'):
            low = {p for p in range(4) if (a, p) in slow or (b, p) in slow}
            if rule == 'heat4equal':
                low.clear()
            # Verify integer rounding to within a byte of the exact share.
            require(set(pieces) == set(range(4)), 'four-way coverage')
            for p, q in pieces.items():
                share = 1 / 13 if p in low else (1 - len(low) / 13) / (4 - len(low))
                require(abs(q - n * share) < 1, 'quota violated')
                up[a, p] += q
                down[b, p] += q
            continue
        k = 2 if (u, v) in selected else 1
        require(len(pieces) == k and set(pieces.values()) == {n // k}, 'wrong width')
        available = set(range(4))
        delta = 1 if rule == 'count' else n // k

        def key(p):
            first = (up[a, p] + delta) / (25 if (a, p) in slow else 100)
            last = (down[b, p] + delta) / (25 if (b, p) in slow else 100)
            # Integer rounding excludes float tie noise in opposite load combinations.
            return round(100 * max(first, last)), round(100 * (first + last)), (
                0 if rule == 'count' else (p - u - a - b) % 4)

        for p in pieces:
            require(key(p) == min(map(key, available)), 'wrong path decision')
            available.remove(p)
            up[a, p] += delta
            down[b, p] += delta


def timeline(row, payload):
    case, seed, policy = CASES[row['case']], int(row['seed']), row['policy']
    rule, _, suffix = policy.partition('-')
    messages, topo, capacity, hot, received, access, ideal, skew = reconstruct(case, seed)
    require((int(row['hosts']), int(row['tokens']), row['shape'], row['network']) ==
            (case.hosts, case.tokens, case.shape, case.network), 'case mismatch')
    require(digest(json.dumps(messages)) == row['logical_sha'] and
            int(row['logical']) == len(messages) and int(row['hot_leaf']) == hot, 'matrix mismatch')
    require(digest(topo.topology()) == row['topology_sha'], 'topology mismatch')
    require(hashlib.sha256(payload).hexdigest() == row['obs_sha'] and
            len(payload) == int(row['checked']) * OBS.size == int(row['qp_count']) * OBS.size,
            'observation digest or length mismatch')
    packets = wait = delayed = 0
    source_count, destination_count, up, down = Counter(), Counter(), Counter(), Counter()
    mapping = {}
    stream, ends, kinds = [], [], []
    slow = set(topo.slow_links)
    records = iter(OBS.iter_unpack(payload))
    for u, v, n in messages:
        a, b = u // 8, v // 8
        target = b == hot
        kinds.append('to' if target else 'from' if a == hot else 'other')
        start = 0
        if target and suffix:
            slots = {'half': 16, 'wave': 8}[suffix]
            start = round(((a + u % 8) % 8) * received[hot] * 8 / (slots * capacity[hot]))
        delayed += int(start > 0)
        wait += start
        left, end = n, 0
        mapping[u, v] = pieces = {}
        while left:
            obs = next(records, None)
            require(obs is not None, 'short observation stream')
            q, path, pkts, at = obs
            require(path in range(4) and path not in pieces and 0 < q <= left
                    and pkts >= (q + 8999) // 9000 and at > start, 'invalid transfer')
            left -= q
            pieces[path] = q
            end = max(end, at)
            packets += pkts
            up[a, path] += q
            down[b, path] += q
            source_count[u] += 1
            destination_count[v] += 1
            fixed = -1 if rule == 'count' else path
            stream.append(f'{start} {u} {v} {q} {fixed} -1 0 0\n')
        ends.append(end)
    require(next(records, None) is None and sum(up.values()) == int(row['bytes']), 'extra traffic')
    require(digest(''.join(stream)) == row['input_sha'], 'unmatched ordered input')
    verify_mapping(messages, mapping, rule, received, capacity, slow)
    if rule in BUDGET:
        original = Counter(u for u, _, _ in messages)
        require(all(source_count[u] - count == (3 if count >= 3 else 0)
                    for u, count in original.items()), 'per-source QP budget')
    bound = max(access, max(n * .008 / (25 if e in slow else 100)
                            for c in (up, down) for e, n in c.items()))
    t = np.array(ends, dtype=float) / 1000
    require(t.max() + 1e-8 >= bound >= ideal - 1e-8, 'invalid time bound')
    p95 = float(np.quantile(t, .95))
    kinds = np.array(kinds)
    above = t > p95
    return dict(case=row['case'], seed=seed, policy=policy, logical=len(messages),
                hot_share_pct=float(100 * (kinds != "other").mean()),
                bytes=sum(up.values()), qp_count=len(stream), packets=packets,
                max_tx_qp=max(source_count.values()), max_rx_qp=max(destination_count.values()),
                hot_qp=sum(destination_count[v] for v in destination_count if v // 8 == hot),
                delayed=delayed, mean_wait_us=wait / (1000 * len(messages)), rx_skew=skew,
                ideal_us=ideal, bound_us=bound, cct_us=float(t.max()),
                mean_us=float(t.mean()), p95_message_us=p95, p99_message_us=float(np.quantile(t, .99)),
                to_hot_us=float(t[kinds == 'to'].mean()), from_hot_us=float(t[kinds == 'from'].mean()),
                tail_to=int(sum(above & (kinds == 'to'))), tail_from=int(sum(above & (kinds == 'from'))),
                tail_other=int(sum(above & (kinds == 'other'))))


def inspect(base, suite):
    with (base / f'{suite}-runs.csv').open() as fp:
        rows = list(csv.DictReader(fp))
    check = [(r['case'], int(r['seed']), r['policy']) for r in rows]
    require(check == grid(suite), 'missing, repeated, or reordered trial')
    require(len({r['config_sha'] for r in rows}) == len({r['executable'] for r in rows}) == 1,
            'mixed config or binary')
    for row in rows:
        for field in ('config_sha', 'executable', 'fct_sha'):
            require(len(row[field]) == 64 and set(row[field]) <= set('0123456789abcdef'),
                    'invalid digest')
    pairs = {}
    result = []
    for filename, group in archives(suite).items():
        with gzip.open(base / 'observations' / filename, 'rb') as stream:
            for key in group:
                row = rows[len(result)]
                require(check[len(result)] == key, 'archive order')
                signature = (row['seed'], row['input_sha'], row['topology_sha'])
                outcome = (row['fct_sha'], row['obs_sha'])
                require(pairs.setdefault(signature, outcome) == outcome, 'nonrepeatable identical input')
                require(not int(row['drops']) and not int(row['pfc_pause']), 'review drops or pauses')
                block = stream.read(OBS.size * int(row['qp_count']))
                result.append(dict(suite=suite, **timeline(row, block)))
            require(stream.read(1) == b'', 'extra observations in archive')
    print(suite, len(result), 'cells,', len(pairs), 'unique signatures,',
          sum(x['qp_count'] for x in result), 'QP transfers,', sum(x['packets'] for x in result),
          'observed packets', flush=True)
    return result


@lru_cache(maxsize=4)
def bootstrap(n):
    return np.random.default_rng(67500 + n).integers(0, n, (20000, n))


def contrast(group, reference, candidate, metric):
    a, b = group[reference], group[candidate]
    require(len(a) == len(b) == 8 and [x['seed'] for x in a] == [y['seed'] for y in b],
            'expected eight paired rounds')
    x = np.array([r[metric] for r in a])
    y = np.array([r[metric] for r in b])
    ids = bootstrap(len(x))
    rates = 100 * (1 - y[ids].sum(axis=1) / x[ids].sum(axis=1))
    low, high = np.quantile(rates, [.025, .975])
    return dict(reference=reference, candidate=candidate, metric=metric,
                pairs=len(a), reference_mean=float(x.mean()), candidate_mean=float(y.mean()),
                gain_pct=float(100 * (1 - y.sum() / x.sum())), wins=int((y < x).sum()),
                ties=int((x == y).sum()), ci95_low=float(low), ci95_high=float(high))


def summarize(metrics):
    groups = defaultdict(lambda: defaultdict(list))
    for row in metrics:
        groups[row['suite'], row['case']][row['policy']].append(row)
    summary, effects, verdicts = [], [], []
    for (suite, label), policies in groups.items():
        item = dict(suite=suite, case=label)
        for policy, rows in policies.items():
            means = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]
                     if key not in ('suite', 'case', 'seed', 'policy')}
            summary.append(dict(**item, policy=policy, rounds=len(rows), **means))

        pairs = [(p, 'heat4') for p in policies if p != 'heat4' and '-' not in p]
        if 'ct1' in policies:
            pairs.append(('ct1', 'ct4'))
        if 'heat4-wave' in policies:
            pairs += [(p, 'heat4-wave') for p in policies if p != 'heat4-wave']
            pairs += [(p, p + '-wave') for p in ('greedy', 'size2', 'size4')]
            if 'heat4-half' in policies:
                pairs.append(('heat4', 'heat4-half'))
        lookup = {}
        for a, b in pairs:
            for metric in ('cct_us', 'p95_message_us', 'p99_message_us', 'mean_us', 'qp_count'):
                effect = contrast(policies, a, b, metric)
                effects.append(dict(**item, **effect))
                lookup[a, b, metric] = effect

        def passes(a, b, field, gain, wins=0):
            test = lookup[a, b, field]
            return test['gain_pct'] >= gain and test['wins'] >= wins

        if suite in ('primary', 'scale'):
            strong = all(passes(a, 'heat4', 'cct_us', 3, 6)
                         and passes(a, 'heat4', 'p95_message_us', -2) for a in ('size2', 'size4'))
            single = all(passes(a, 'heat4', m, -2) for a in ('greedy', 'count')
                         for m in ('cct_us', 'p95_message_us'))
            verdicts.append(dict(**item, question='splitting', primary_ok=strong,
                                 controls_ok=single, passed=strong and single))
        if suite in ('paced', 'scale'):
            b = 'heat4-wave'
            paced = passes('heat4', b, 'p95_message_us', 5, 6) and passes('heat4', b, 'cct_us', -2)
            additional = all(passes(a + '-wave', b, 'p95_message_us', 3)
                             and passes(a + '-wave', b, 'cct_us', -2)
                             for a in ('greedy', 'size2', 'size4'))
            verdicts.append(dict(**item, question='pacing', primary_ok=paced,
                                 controls_ok=additional, passed=paced and additional))
    return {'metrics.csv': metrics, 'summary.csv': summary, 'effects.csv': effects,
            'verdicts.csv': verdicts}


def compare_table(path, derived):
    with path.open() as fp:
        rows = list(csv.DictReader(fp))
    require(len(derived) == len(rows), 'table length: ' + path.name)
    for a, b in zip(derived, rows, strict=True):
        require(a.keys() == b.keys(), 'column set: ' + path.name)
        for k, v in a.items():
            ok = (math.isclose(v, float(b[k]), rel_tol=1e-11, abs_tol=1e-10)
                  if isinstance(v, float) else str(v) == b[k])
            require(ok, f'table mismatch {path.name} {k}')


def audit(base=BASE, write=False):
    metrics = []
    builds = set()
    for suite in SUITES:
        metrics.extend(inspect(base, suite))
        with (base / f'{suite}-runs.csv').open() as fp:
            builds.update((r['executable'], r['config_sha']) for r in csv.DictReader(fp))
    require(len(builds) == 1, 'configuration changed across suites')
    products = summarize(metrics)
    for name, records in products.items():
        if write:
            write_csv(base / name, records)
        compare_table(base / name, records)
    paths = [base / (s + '-runs.csv') for s in SUITES]
    paths.extend(base / 'observations' / filename for s in SUITES for filename in archives(s))
    paths.extend(base / name for name in products)
    checksums = ''.join(f'{sha(p)}  {p.relative_to(base)}\n' for p in paths)
    if write:
        (base / 'SHA256SUMS').write_text(checksums)
    require((base / 'SHA256SUMS').read_text() == checksums, 'checksum mismatch')
    print('checked', len(metrics), 'trials and', len(paths), 'files')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='derive tables and SHA256SUMS')
    audit(write=parser.parse_args().write)
