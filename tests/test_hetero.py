"""AllReduce correctness and route allocation checks for the heterogeneous trials."""
from dataclasses import replace
from itertools import product
from collections import Counter

import pytest

from src.hetero import (METHODS, assignment, build, certify, fabric,
                        audit_rows, layout)
from src.pilots import allreduce


def test_whole_qp_minimax():
    for rates in product([25, 50, 100], repeat=3):
        for lanes in [4, 8]:
            a = assignment(lanes, 1024, rates, 'whole')
            assert all(len(x) == 1 and x[0][1] == 1024 for x in a)
            counts = Counter(x[0][0] for x in a)
            achieved = max(counts[p] / r for p, r in enumerate(rates))
            lower = min(max(i / rates[0], j / rates[1], (lanes-i-j) / rates[2])
                        for i in range(lanes+1) for j in range(lanes-i+1))
            assert achieved == lower


@pytest.mark.parametrize('size', [4, 128, 1024, 131072])
def test_sparse_split_conserves_per_message_and_path_bytes(size):
    rates = (100, 25, 25, 100)
    a = assignment(4, size, rates, 'split')
    totals = Counter()
    assert sum(map(len, a)) <= 7
    for row in a:
        assert sum(n for _, n in row) == size
        for p, n in row:
            assert n > 0 and n % 4 == 0
            totals[p] += n
    for i, r in enumerate(rates):
        assert abs(totals[i] - 4 * size * r / sum(rates)) <= 4


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('count,seed', [(32,178), (128,181)])
def test_complete_allreduce(method, count, seed):
    fab = fabric(count, 'mixed', seed)
    size, n = 8192, fab.hosts
    flows = build(fab, size, method)
    assert sum(f.size for f in flows) == 2*(n-1)*size
    levels = n.bit_length()-1
    assert len({f.step for f in flows}) == 2*levels
    if method == 'flat':
        assert flows == allreduce(list(range(n)), size, 'rab', paths=4)
    else:
        assert sum(f.size for f in flows if f.src//4 != f.dst//4) == 2*(fab.leaves-1)*size
    certify(flows, n, size)
    # Independent small numeric simulation from the pairs in the generated DAG.
    # Layout coordinate determines which half a rank keeps in each step.
    order = layout(fab, method.startswith('group_'))
    rank = {host:i for i, host in enumerate(order)}
    values = {i: [(j, (i+1)*(j+1)) for j in range(n)] for i in range(n)}
    for step in range(2*levels):
        pairs = {f.src: f.dst for f in flows if f.step == step}
        out = {}
        for i, j in pairs.items():
            u, v = values[i], values[j]
            if step < levels:
                half = len(u)//2
                combined = [(k, x+y) for (k, x), (_, y) in zip(u, v)]
                out[i] = combined[:half] if rank[i] < rank[j] else combined[half:]
            else:
                out[i] = sorted(u+v)
        values = out
    assert all(x == [(k, (k+1)*n*(n+1)//2) for k in range(n)] for x in values.values())


def test_certification_rejects_wrong_dag():
    fab = fabric(32, 'mixed', 170)
    fs = build(fab, 4096, 'whole')
    with pytest.raises(ValueError):
        certify(fs[:-1], 32, 4096)
    bad = [replace(f, size=f.size+4) if f.src == 0 and f.step == 0 else f for f in fs]
    with pytest.raises(ValueError):
        certify(bad, 32, 4096)
    # Identical byte totals but one repeated dimension; contributions overlap.
    bad = [replace(f, dst=f.src^1) if f.step == 1 else f for f in fs]
    with pytest.raises(ValueError):
        certify(bad, 32, 4096)
    with pytest.raises(ValueError):
        build(fab, 159, 'whole')


def test_affinity_keeps_local_lanes_and_delays_cross_type_pairing():
    fab = fabric(128, 'mixed', 172)
    hosts = layout(fab, True)
    slow = dict(fab.slow_links)
    assert set(hosts) == set(range(128))
    assert all(i % 4 == host % 4 for i, host in enumerate(hosts))
    for i, src in enumerate(hosts):
        for mask in [4, 8, 16]:
            assert slow[src//4] == slow[hosts[i^mask]//4]


def test_row_audit_rejects_wrong_spine_and_late_barrier():
    fab = fabric(16, 'clean', 100)
    fs = build(fab, 8192, 'whole')
    rows = [dict(id=i, src=f.src, dst=f.dst, bytes=f.size, job=0, step=f.step,
                 ready_ns=10000*f.step, launch_ns=10000*f.step, finish_ns=10000*(f.step+1),
                 path=f.path if f.src//4 != f.dst//4 else -1,
                 observed=f.path if f.src//4 != f.dst//4 else -1, packets=1)
            for i, f in enumerate(fs)]
    assert len(audit_rows(fab, fs, rows)) == 8
    for index, attr in [(32, 'observed'), (16, 'ready_ns'), (15, 'bytes')]:
        bad = rows.copy()
        bad[index] = dict(rows[index], **{attr: rows[index][attr]+1})
        with pytest.raises(ValueError):
            audit_rows(fab, fs, bad)


def test_dense_and_healthy_only_controls():
    rates = (100, 25, 100, 25)
    dense = assignment(4, 256, rates, 'dense')
    assert all(len(a) == 4 and sum(n for _, n in a) == 256 for a in dense)
    assert all(abs(total - 256*rates[k] / sum(rates)) <= 4
               for lane in dense for k, total in lane)
    fast = assignment(4, 256, rates, 'fast')
    assert fast == [[(0, 256)], [(0, 256)], [(2, 256)], [(2, 256)]]


def test_matrix_separates_pilot_and_blocks():
    from src.hetero import cases
    groups = [cases(s) for s in ('pilot', 'main', 'control', 'scale')]
    sets = [set(g) for g in groups]
    assert all(len(s) == len(g) for s, g in zip(sets, groups))
    assert len(set.union(*sets)) == sum(map(len, sets))
    assert not {x[2] for x in groups[0]} & {x[2] for x in groups[1]}
    assert {x[0] for x in groups[3]} == {32, 256}
    assert 100e9 < sum(2*(n-1)*s for n, _, _, s, _ in set.union(*sets)) < 205e9


def test_cost_is_paired_with_zero_delay_main():
    from src.hetero import cases
    baseline = set(cases('main'))
    costs = cases('cost')
    assert {c[-1] for c in costs} == {5, 20}
    assert all(tuple(c[:-1]) in baseline for c in costs)


def test_summary_uses_paired_topologies():
    from src.hetero import compare
    cases = [dict(ranks=128, pattern='mixed', method=m, seed=seed, payload=1048576,
                  span_us=x, qps=100, bound_us=1, cross_us=1, pfc=0)
             for m, seed, x in [('whole', 181, 20), ('whole', 182, 10),
                                ('dense', 181, 16), ('dense', 182, 12)]]
    rows = compare(cases)
    dense = next(r for r in rows if r['method']=='dense')
    assert dense['n'] == 2 and dense['mean_us'] == 14
    assert dense['whole_gain_pct'] == pytest.approx(100/15)
    assert dense['whole_wins'] == 1
    with pytest.raises(ValueError):
        compare(cases[1:])
    with pytest.raises(ValueError):
        compare(cases + [cases[-1]])


def test_outdated_grouping_only_changes_logical_order():
    fab = fabric(128, 'mixed', 181)
    stale = fabric(128, 'mixed', 182)
    fresh = build(fab, 1048576, 'group_dense')
    wrong = build(fab, 1048576, 'group_dense', grouping=stale)
    assert fresh != wrong
    certify(wrong, 128, 1048576)
    assert build(fab, 1048576, 'dense', grouping=stale) == build(fab, 1048576, 'dense')
    assert [(f.src,f.dst) for f in wrong] == [
        (f.src,f.dst) for f in build(stale, 1048576, 'group_dense')]
    assert [f.size for f in wrong] != [f.size for f in build(stale, 1048576, 'group_dense')]


def test_replay_rejects_incompatible_plan(tmp_path):
    from src.hetero import evaluate
    with pytest.raises(ValueError):
        evaluate(tmp_path, fabric(128, 'mixed', 181), 1048576, 'group_dense', 181,
                 plan=fabric(32, 'clean', 181))


def test_public_table_rejects_modified_steps():
    from src.hetero import check_steps
    fab = fabric(16, 'clean', 188)
    keys = dict(method='whole', ranks=16, seed=188, pattern='clean', payload=4096)
    fs = build(fab, 4096, 'whole')
    rows = [dict(id=i, src=f.src, dst=f.dst, bytes=f.size, job=0, step=f.step,
                 ready_ns=10000*f.step, launch_ns=10000*f.step, finish_ns=10000*(f.step+1),
                 path=f.path if f.src//4 != f.dst//4 else -1,
                 observed=f.path if f.src//4 != f.dst//4 else -1, packets=1)
            for i, f in enumerate(fs)]
    steps = [dict(**keys, **step) for step in audit_rows(fab, fs, rows)]
    record = dict(**keys, bytes=30*4096, cross_bytes=6*4096, slow_bytes=0, qps=128,
                  rounds=8, span_us=80, cross_us=40,
                  bound_us=sum(s['bound_ns'] for s in steps)/1000)
    check_steps(record, steps)
    for field in ['start_ns','end_ns','qps','bytes','cross_bytes','slow_bytes','seed']:
        altered = [dict(steps[0], **{field:steps[0][field]+1})] + steps[1:]
        with pytest.raises(ValueError):
            check_steps(record, altered)
