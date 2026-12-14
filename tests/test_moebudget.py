"""Small offline checks for resource accounting, mechanism reproduction and timestamps."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib

import pytest

from src.exchange import verify_plan
from src.moebudget import (BASE, BUDGET, CASES, OBS, POLICIES, SUITES, archives,
                           ct_port, four_way, grid, route, select, stagger, traffic)
from src.moebudget_audit import contrast, reconstruct, timeline, verify_mapping


def test_port_segments_and_two_sided_quota():
    assert [ct_port(1, 1, 0), ct_port(7, 1, 0)] == [0xD000, 0xF000]
    assert [ct_port(3, 4, j) for j in range(4)] == [0xC000, 0xD000, 0xE000, 0xF000]
    with pytest.raises(ValueError):
        ct_port(0, 1, 1)
    assert four_way(260, set()) == [65] * 4
    assert four_way(260, {2}) == [80, 80, 20, 80]
    assert four_way(260, {0, 2}) == [20, 110, 20, 110]
    for n in (8192, 16384, 97427):
        assert sum(four_way(n, {0, 2})) == n


@pytest.mark.parametrize('label', ['focus', 'healthy', 'broad', 'small', 'ordinary'])
def test_budget_order_actual_paths_and_no_changed_demands(label):
    case = CASES[label]
    messages, fabric, incoming, hot = traffic(case, 8712)
    ref, net, capacities, busiest, received, *_ = reconstruct(case, 8712)
    assert list(messages) == ref and net == fabric and received == incoming and hot == busiest
    for policy in POLICIES:
        flows = route(messages, fabric, incoming, policy)
        verify_plan(case.scenario, messages, flows, policy)
        if policy == 'count':
            continue
        mapping = defaultdict(dict)
        for f in flows:
            mapping[f.src, f.dst][f.path] = f.size
        assert list(mapping) == [(u, v) for u, v, _ in messages]
        verify_mapping(messages, mapping, policy, incoming, capacities, set(fabric.slow_links))
        if policy in BUDGET:
            tx = Counter(f.src for f in flows)
            expected = Counter(u for u, _, _ in messages)
            assert all(tx[s] == expected[s] + 3 for s in expected)
    if label == 'healthy':
        for a, b in [('ct4', 'full'), ('heat4equal', 'heat4')]:
            assert route(messages, fabric, incoming, a) == route(messages, fabric, incoming, b)


def test_sparse_source_and_heat_ordering():
    m = [(0, 8, 9), (0, 16, 8), (0, 24, 2), (1, 9, 2), (1, 25, 7)]
    incoming = {1: 11, 2: 108, 3: 9}
    rates = [[100] * 4 for _ in range(4)]
    assert select(m, 'size4', incoming, rates) == {0}
    assert select(m, 'size2', incoming, rates) == {0, 1, 2}
    assert select(m, 'heat4', incoming, rates) == {1}
    assert all(not {3, 4} & select(m, p, incoming, rates) for p in BUDGET)


def test_stagger_changes_only_release_times_and_keeps_siblings_together():
    messages, fabric, incoming, hot = traffic(CASES['focus'], 8811)
    flows = route(messages, fabric, incoming, 'heat4')
    waves = stagger(flows, 'wave', fabric, incoming, hot)
    grouped = defaultdict(set)
    for f, g in zip(flows, waves, strict=True):
        assert (f.size, f.src, f.dst, f.path) == (g.size, g.src, g.dst, g.path)
        if f.dst // 8 != hot:
            assert g.start_ns == 0
        else:
            grouped[f.src].add(g.start_ns)
    assert all(len(t) == 1 for t in grouped.values())
    assert len(set.union(*grouped.values())) == 8
    assert max(g.start_ns for g in waves) == round(7 * incoming[hot] / 325)


def test_archive_coverage_and_no_reused_seeds_between_suites():
    seeds = set()
    for suite, n in zip(SUITES, [472, 480, 72], strict=True):
        items = grid(suite)
        assert [r for g in archives(suite).values() for r in g] == items
        assert len(set(items)) == n
        current = {s for _, s, _ in items}
        assert len(current) == 8 and not (current & seeds)
        seeds.update(current)


def test_archived_transfer_cannot_disappear_or_gain_time():
    with (BASE / 'primary-runs.csv').open() as fp:
        row = next(csv.DictReader(fp))
    path = BASE / 'observations' / next(iter(archives('primary')))
    with gzip.open(path, 'rb') as stream:
        data = stream.read(int(row['qp_count']) * OBS.size)
    m = timeline(row, data)
    assert m['cct_us'] >= m['p95_message_us'] > 0
    assert m['logical'] == m['qp_count'] and m['mean_wait_us'] == 0
    with pytest.raises(ValueError, match='digest'):
        timeline(row, data[:-OBS.size])
    q, p, pkts, _ = OBS.unpack_from(data)
    forged = OBS.pack(q, p, pkts, 0) + data[OBS.size:]
    with pytest.raises(ValueError, match='invalid transfer'):
        timeline(dict(row, obs_sha=hashlib.sha256(forged).hexdigest()), forged)


def test_gain_is_ratio_of_means_with_fixed_paired_seeds():
    group = {label: [dict(seed=j, cct_us=(j + 1) * v) for j in range(8)]
             for label, v in [('base', 10), ('new', 9)]}
    effect = contrast(group, 'base', 'new', 'cct_us')
    assert effect['wins'] == 8
    assert effect['gain_pct'] == pytest.approx(10)
    assert effect['ci95_low'] == pytest.approx(effect['ci95_high'])
    group['new'][0]['seed'] = 77
    with pytest.raises(ValueError, match='paired'):
        contrast(group, 'base', 'new', 'cct_us')


def test_archive_reduces_siblings_before_p95_and_includes_wait_in_cct():
    import numpy as np

    with (BASE / 'paced-runs.csv').open() as fp:
        rows = list(csv.DictReader(fp))
    path = BASE / 'observations' / next(iter(archives('paced')))
    with gzip.open(path, 'rb') as stream:
        for row in rows:
            data = stream.read(int(row['qp_count']) * OBS.size)
            if row['policy'] == 'heat4-wave':
                break
    metrics = timeline(row, data)
    inputs = traffic(CASES[row['case']], int(row['seed']))
    f = stagger(route(*inputs[:3], 'heat4'), 'wave', inputs[1], inputs[2], inputs[3])
    logical, durations = Counter(), Counter()
    for flow, (q, p, _, finish) in zip(f, OBS.iter_unpack(data), strict=True):
        assert (q, p) == (flow.size, flow.path)
        key = flow.src, flow.dst
        logical[key] = max(logical[key], finish)
        durations[key] = max(durations[key], finish - flow.start_ns)
    times_us = np.array(list(logical.values())) / 1000
    assert metrics['p95_message_us'] == pytest.approx(np.quantile(times_us, .95))
    assert metrics['mean_us'] > np.mean(list(durations.values())) / 1000
    assert metrics['cct_us'] == times_us.max()
    assert metrics['delayed'] == 105 and metrics['mean_wait_us'] > 0
