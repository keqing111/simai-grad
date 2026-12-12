"""Independent checks for the fixed four-lane assignment oracle."""
from collections import Counter, defaultdict
import csv
from dataclasses import replace
from itertools import permutations, product
import json
from types import SimpleNamespace

import pytest

from src import layout_oracle as oracle
from src.portfolios import lanes, topology, wire_cost


def _loads(orders, slow, bit):
    """Count actual eligible ports per message, without using the MILP profiles."""
    load = Counter()
    for perm in orders:
        for i, rack in enumerate(perm):
            peer = perm[i ^ (1 << bit)]
            healthy = set(range(4)) - {slow[rack], slow[peer]}
            for p in healthy:
                load[rack, p] += 6 // len(healthy)
    return load


def _mean_bound(base, slow, bit):
    # In each class the sum at each port is invariant. A peak cannot fall
    # below its rounded-up average because all loads are integer sixths.
    load = _loads([base] * 4, slow, bit)
    groups = defaultdict(list)
    for rack in base:
        groups[slow[rack]].append(rack)
    return max((sum(load[x, p] for x in g) + len(g) - 1) // len(g)
               for g in groups.values() for p in range(4))


def test_all_recorded_orders_attain_the_per_round_integer_lower_bound():
    misses = []
    with oracle.TABLE.open(newline='') as source:
        rows = list(csv.DictReader(source))
    for seed, row in zip(oracle.SEEDS, rows, strict=True):
        fab = topology(128, 32, 25, seed)
        orders = oracle.load_orders(fab, seed)
        auto = lanes(fab, seed, 'auto', 'fast_dense')
        assert orders[0] == auto[0] and orders != auto
        slow = dict(fab.slow_links)
        score = 0
        for bit in range(5):
            bound = _mean_bound(orders[0], slow, bit)
            assert max(_loads(orders, slow, bit).values()) == bound
            peak = max(_loads(auto, slow, bit).values())
            if peak != bound:
                misses.append((seed, bit, peak, bound))
            score += (16 >> bit) * bound
        assert row['proved'] == '1'
        assert score == int(row['upper_units']) == int(row['lower_units'])
    assert misses == [(8613, 2, 12, 11)]


def test_solver_matches_small_exhaustive_search():
    pytest.importorskip('scipy', minversion='1.9')
    fab = replace(topology(16, 4, 25, 42), slow_links=((0, 0), (1, 0), (2, 0), (3, 1)))
    base = lanes(fab, 42, 'best', 'fast_dense')[0]
    slow = dict(fab.slow_links)
    allowed = [list(perm) for perm in permutations(base)
               if all(slow[u] == slow[v] for u, v in zip(perm, base))]
    target = min(wire_cost(fab, [base, *rest], 'fast_dense')
                 for rest in product(allowed, repeat=3))
    result = oracle.solve(fab, 42)
    assert result['proved'] == 1
    assert result['oracle_cost'] == target
    assert wire_cost(fab, json.loads(result['orders']), 'fast_dense') == target


def test_no_solver_incumbent_keeps_a_feasible_interval(monkeypatch):
    pytest.importorskip('scipy', minversion='1.9')
    from scipy import optimize as opt

    def stop(*args, **kwargs):
        assert kwargs['options']['threads'] == 1
        assert 0 < kwargs['options']['time_limit'] <= 20
        return SimpleNamespace(status=1, x=None, mip_dual_bound=None, mip_node_count=None)

    monkeypatch.setattr(opt, 'milp', stop)
    fab = topology(128, 32, 25, 8613)
    result = oracle.solve(fab, 8613)
    assert result['proved'] == 0 and result['status'] == 'limit'
    assert result['lower_units'] < result['upper_units'] == result['auto_units']
    assert json.loads(result['orders']) == lanes(fab, 8613, 'auto', 'fast_dense')


def test_table_rejects_other_inputs():
    fab = topology(128, 32, 25, 8601)
    for other, seed in [(fab, 8301), (fab, 8602), (fab, 8601.0),
                        (replace(fab, per_leaf=8), 8601), (replace(fab, reduced=50), 8601)]:
        with pytest.raises(ValueError):
            oracle.load_orders(other, seed)


@pytest.mark.parametrize('fault', ['count', 'extra', 'digest', 'score', 'proof',
                                   'class', 'repeated', 'bool', 'base'])
def test_reject_invalid_orders_and_corrupt_table(monkeypatch, tmp_path, fault):
    with oracle.TABLE.open(newline='') as source:
        rows = list(csv.DictReader(source))
    fab = topology(128, 32, 25, 8601)
    first = rows[0]
    if fault == 'count':
        rows.pop()
    elif fault == 'extra':
        rows.append(first)
    elif fault == 'digest':
        first['row_sha'] = '0' * 64
    elif fault == 'score':
        first['oracle_cost'] = 'nan'
    elif fault == 'proof':
        first['lower_units'] = str(int(first['upper_units']) - 1)
    else:
        orders = json.loads(first['orders'])
        lane = orders[1]
        if fault == 'class':
            slow = dict(fab.slow_links)
            j = next(j for j, x in enumerate(lane) if slow[x] != slow[lane[0]])
            lane[0], lane[j] = lane[j], lane[0]
        elif fault == 'repeated':
            lane[1] = lane[0]
        elif fault == 'bool':
            lane[lane.index(0)] = False
        elif fault == 'base':
            orders[0], orders[1] = lane, orders[0]
        first['orders'] = json.dumps(orders)
    if fault != 'digest':
        first['row_sha'] = oracle._checksum(first)
    target = tmp_path / 'altered.csv'
    with target.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=oracle.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(oracle, 'TABLE', target)
    with pytest.raises(ValueError):
        oracle.load_orders(fab, 8601)
