"""Sanity checks for the incast workload, ordering, ACK chains and metrics."""
from collections import Counter
from itertools import groupby
import numpy as np
import pytest

from src.incast import (Demand, workload, schedule, order, assess, bssi,
                        objective, loads, fabric, METHODS, RELEASE)


def test_dense_cross_rack_incast_ids_and_capacity():
    for case in ('smoke', 'skew', 'large', 'flat'):
        fab = fabric(case)
        demand = workload(case, 77)
        assert demand == workload(case, 77)
        assert demand != workload(case, 78)
        assert len({(x.src, x.dst) for x in demand}) == len(demand)
        assert all(x.src // 8 != x.dst // 8 for x in demand)
        assert sorted(Counter(x.dst for x in demand).values()) == [fab.hosts - 8] * 4
        assert len(set(x.src for x in demand)) == fab.hosts - 8
        if case == 'flat':
            assert len({x.size for x in demand}) == 1


def test_prefix_objective_and_sincronia_nonsymmetric():
    matrix = [[1, 6], [7, 2], [4, 3]]
    # Sum [12,11]. Backwards choose job 1 on port 0.
    # Next jobs 0 and 2 weigh 6/7 and 3/7 on port 1 with loads 6 and 3.
    # Ratio tie breaks by smaller job id.
    assert bssi(matrix) == [2, 0, 1]
    assert objective([0, 1, 2], matrix) == 6 + 8 + 12
    assert objective([2, 0, 1], matrix) == 4 + 9 + 12
    for seed in (23, 41):
        d = workload('smoke', seed)
        m = loads(d)
        coflows = sorted(set(x.coflow for x in d))
        solution = order(d, 'insert')
        assert sorted(solution) == coflows
        for base in ('sebf', 'tcf', 'bssi', 'greedy'):
            assert objective(solution, m) <= objective(order(d, base), m)


def test_port_loads_include_shared_sender_and_receiver():
    d = [Demand(0, 1, 8, 11), Demand(0, 1, 9, 12), Demand(0, 2, 9, 13)]
    assert loads(d) == [[23, 13, 11, 25]]


def test_credit_chains_distinct_from_scientific_jobs():
    d = workload('smoke', 11)
    for method in METHODS:
        flows = schedule(d, method)
        assert [(f.src, f.dst, f.size) for f in flows] == [(x.src, x.dst, x.size) for x in d]
        assert all(f.start_ns == RELEASE and f.path == -1 for f in flows)
        if method == 'open':
            assert all(f.job == -1 and f.step == 0 for f in flows)
            continue
        k = int(method.split('-')[-1])
        assert Counter(f.dst for f in flows if not f.step) == {d.dst: k for d in flows}
        for _, queue in groupby(sorted(flows, key=lambda f: (f.job, f.step)), lambda f: f.job):
            queue = list(queue)
            assert len({f.dst for f in queue}) == 1
            assert [f.step for f in queue] == list(range(len(queue)))


def test_jct_includes_scheduled_wait_and_uses_last_qp_across_receivers():
    d = [Demand(0, 1, 8, 10), Demand(1, 2, 8, 20), Demand(0, 3, 9, 30)]
    flows = schedule(d, 'fifo-1')
    rows = []
    for i, (f, start, end) in enumerate(zip(flows, [0, 10000, 0], [10000, 18000, 14000])):
        rows.append(dict(id=i, src=f.src, dst=f.dst, bytes=f.size, job=f.job, step=f.step,
                         ready_ns=RELEASE+start, launch_ns=RELEASE+start,
                         finish_ns=RELEASE+end, port=1300+i, path=2, observed=2, packets=1))
    data = assess(d, flows, rows)
    assert data['mean_us'] == 14
    assert data['mean_jct_us'] == 16
    assert data['mean_wait_us'] == pytest.approx(10/3)
    assert data['max_jct_us'] == 18
    assert data['peak_rx'] == 1
    for key, value in [('ready_ns', RELEASE+1), ('observed', 3), ('packets', 0), ('job', -1)]:
        bad = [dict(r) for r in rows]
        bad[1][key] = value
        with pytest.raises(ValueError):
            assess(d, flows, bad)


def test_pace_earliest_send_applies_per_receiver_and_still_counts_pre_admission():
    d = [Demand(0, 1, 8, 12500), Demand(1, 2, 8, 25000), Demand(0, 3, 9, 3000),
         Demand(1, 4, 8, 50000)]
    flows = schedule(d, 'pace-fifo-2')
    assert [x.start_ns-RELEASE for x in flows] == [0, 1000, 0, 3000]
    rows = []
    for i, (f, start, end) in enumerate(zip(flows, [0, 1000, 0, 5000],
                                            [5000, 7000, 3000, 11000])):
        rows.append(dict(id=i, src=f.src, dst=f.dst, bytes=f.size, job=f.job, step=f.step,
                         ready_ns=RELEASE+start, launch_ns=RELEASE+start,
                         finish_ns=RELEASE+end, port=1300+i, path=2, observed=2, packets=6))
    stats = assess(d, flows, rows)
    assert stats['mean_us'] == 6.5
    assert stats['mean_wait_us'] == 1.5
    assert stats['mean_jct_us'] == 8


def test_summary_seed_pairing_retains_regression_and_ties():
    from src.incast import paired
    baseline = np.array([1.0, 5.0, 20.0])
    target = np.array([2.0, 5.0, 10.0])
    stats = paired(baseline, target)
    assert (stats['wins'], stats['losses'], stats['ties']) == (1, 1, 1)
    assert stats['gain_pct'] == pytest.approx(-50/3)
    assert stats['worst_pct'] == -100
    assert stats['lo_pct'] < 0 < stats['hi_pct']
    with pytest.raises(ValueError):
        paired(baseline, target[:-1])
    with pytest.raises(ValueError):
        paired(baseline, [1, 0, 3])


def test_pure_pacing_has_no_ack_chains_or_dropped_receivers():
    from src.incast import FREE
    d = workload('large', 90)
    for rule in FREE:
        flows = schedule(d, rule)
        assert all(f.step == 0 for f in flows)
        for r in {x.dst for x in d}:
            cumulative = 0
            for f in sorted((f for f in flows if f.dst == r), key=lambda f: f.start_ns):
                assert f.start_ns == RELEASE + 8*cumulative//100
                cumulative += f.size


def test_pairing_rejects_missing_or_mismatched_decisions():
    from src.incast import check_pairs
    obs = [dict(seed='1', case='skew', method=name, bytes='500', pairing='a', path_sha='b')
           for name in ['open', 'fifo-4']]
    check_pairs(obs, 'skew', [1], ['open', 'fifo-4'])
    for change in (dict(path_sha='z'), dict(pairing='z'), dict(bytes='100'), dict(case='flat')):
        with pytest.raises(ValueError):
            check_pairs([obs[0], dict(obs[1], **change)], 'skew', [1], ['open', 'fifo-4'])
    for malformed in (obs[:1], [*obs, obs[0]]):
        with pytest.raises(ValueError):
            check_pairs(malformed, 'skew', [1], ['open', 'fifo-4'])
