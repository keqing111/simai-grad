"""Checks for the exploratory alternatives. Tests do not launch SimAI."""
from collections import Counter
from dataclasses import replace
from itertools import combinations
import json

import numpy as np
import pytest

from src import layout_swap as swap
from src.portfolios import wire_cost
from src.shards import choose


def test_plan_coverage_orientation_and_fallback():
    plans = swap.read_csv(swap.PLAN)
    assert [(int(p['seed']), p['mapping']) for p in plans] == list(swap.DESIGN)
    assert len(plans) == 64 and len({(p['seed'], p['input_sha']) for p in plans}) == 43
    assert Counter(p['mapping'] for p in plans if int(p['accepted'])) == {'unit': 15, 'bits': 12}
    for p in plans:
        seed = int(p['seed'])
        net = swap._net(seed)
        best = choose(net, seed, 'best')[0]
        orders = json.loads(p['orders'])
        assert orders[0] == best[0]
        assert all(sorted(order) == list(range(32)) for order in orders)
        score = wire_cost(net, orders, swap.RULE)
        assert score == float(p['cost'])
        assert round(score * 9600) == int(p['selected_units'])
        assert (orders == best) == (int(p['accepted']) == 0)
        assert (int(p['selected_units']) < int(p['base_units'])) == (orders != best)
        if p['mapping'].startswith('swap'):
            assert int(p['candidates']) == 1489
            log = json.loads(p['trace'])
            assert len(log) == 1 and log[0]['improving'] == log[0]['improving_cross'] == 0
    with pytest.raises(ValueError):
        swap.validate_plan(plans[:-1])
    with pytest.raises(ValueError):
        swap.validate_plan(plans[:-1] + [plans[0]])


def test_structure_of_unfiltered_candidates():
    net = swap._net(8602)
    shared = choose(net, 8602, 'best')[0]
    base = shared[0]
    inv = {v:i for i,v in enumerate(base)}
    slow = dict(net.slow_links)
    unit = swap.unit_stride(net, base)
    bits = swap.bit_rotation(base)
    for j in range(4):
        assert sorted(unit[j]) == sorted(bits[j]) == sorted(base)
        for i, node in enumerate(base):
            group = [v for v in base if slow[v] == slow[node]]
            assert unit[j][i] == group[(group.index(node)+j) % len(group)]
            for b in range(5):
                assert inv[bits[j][i]] ^ inv[bits[j][i ^ (1 << b)]] == 1 << ((b+j) % 5)
    compiled = [swap._compile(net, plan) for plan in (shared, bits, unit)]
    assert len(set(map(len, compiled))) == 1
    assert Counter(f.step for f in compiled[0]) == Counter(f.step for f in compiled[2])
    assert Counter(f.step for f in compiled[0]) != Counter(f.step for f in compiled[1])


def test_batched_cost_agrees_with_scalar_on_asymmetric_and_random_plans():
    net = swap._net(8613)
    shared = choose(net, 8613, 'best')[0]
    rng = np.random.default_rng(8870)
    orders = [shared, swap.bit_rotation(shared[0]), swap.unit_stride(net, shared[0])]
    orders.extend([[rng.permutation(32).tolist() for _ in range(4)] for _ in range(16)])
    got = swap.batch_units(net, orders)
    expected = [round(wire_cost(net, o, swap.RULE)*9600) for o in orders]
    assert got.tolist() == expected
    with pytest.raises(ValueError):
        swap.batch_units(replace(net, slow_links=net.slow_links[:-1]), orders)
    with pytest.raises(ValueError):
        swap.batch_units(net, [[[0]*32]*4])
    with pytest.raises(ValueError):
        swap.batch_units(net, np.array(orders, dtype=float))


def test_neighbors_cover_every_pair_once_and_never_touch_first_lane():
    fab = swap._net(8614)
    start = choose(fab, 8614, 'auto')[0]
    swaps, costs, cross = swap.neighbors(fab, start)
    assert len(swaps) == len(set(swap.MOVES)) == 1488
    assert set(swap.MOVES) == {(j, a, b) for j in range(1, 4) for a,b in combinations(range(32), 2)}
    slow = dict(fab.slow_links)
    for ix, (j, a, b) in enumerate(swap.MOVES):
        assert (swaps[ix] != start).nonzero()[0].tolist() == [j,j]
        assert int(swaps[ix,j,a]) == start[j][b] and int(swaps[ix,j,b]) == start[j][a]
        assert cross[ix] == (slow[start[j][a]] != slow[start[j][b]])
        if ix % 47 == 0:
            assert costs[ix] == round(wire_cost(fab, swaps[ix].tolist(), swap.RULE)*9600)


def test_only_three_rounds_can_remove_all_mixed_pairs_in_one_swap():
    # Independent obstruction argument. One swap can repair at most two mixed
    # pairs, and those pairs must involve exactly the same two endpoint classes.
    possible = []
    for seed in swap.SEEDS:
        net = swap._net(seed)
        base = choose(net, seed, 'best')[0][0]
        classes = [dict(net.slow_links)[x] for x in base]
        for b in range(5):
            mixed = [tuple(sorted((x, classes[i ^ (1 << b)]))) for i, x in enumerate(classes)
                     if not i & (1 << b) and x != classes[i ^ (1 << b)]]
            if len(mixed) == 2 and mixed[0] == mixed[1]:
                possible.append((seed,b))
                assert all(classes[i] == classes[i^1] for i in range(32))
    assert possible == [(8607,1), (8614,1), (8614,2)]


def test_search_accepts_improving_moves_and_breaks_ties_in_order():
    # The fixed study starts at best and never accepts a single swap. On this
    # synthetic orientation, swapping the class outliers really does help.
    slow = [0]*16 + [1]*16
    slow[0], slow[16] = slow[16], slow[0]
    fab = replace(swap._net(8601), slow_links=tuple(enumerate(slow)))
    start = [list(range(32)) for _ in range(4)]
    _, scores, _ = swap.neighbors(fab, start)
    assert np.count_nonzero(scores == scores.min()) > 1
    single, first = swap.search(fab, start, 1)
    final, steps = swap.search(fab, start, 8)
    assert first[0]['move'] == swap.MOVES[int(scores.argmin())] == (1, 0, 16)
    assert [s['move'] for s in steps[:3]] == [(j, 0, 16) for j in (1, 2, 3)]
    assert [s['accepted'] for s in steps] == [1, 1, 1, 0]
    assert [s['score'] for s in steps] == [342, 312, 282, 282]
    assert swap._units(fab, final) < swap._units(fab, single) < swap._units(fab, start)
    swap._compile(fab, final)


def test_all_shared_start_neighbors_by_port_intersection():
    # All three movable lanes initially have identical mappings. A sender
    # exposed before and after a swap must keep a saturated common port.
    def mixed(row, bit):
        return {node for i, node in enumerate(row)
                if labels[node] != labels[row[i ^ (1 << bit)]]}

    for seed in swap.SEEDS:
        net = swap._net(seed)
        labels = dict(net.slow_links)
        initial = choose(net, seed, 'best')[0]
        placed = initial[0]
        _, scores, _ = swap.neighbors(net, initial)
        old = [mixed(placed, b) for b in range(5)]
        independent = []
        for i, j in combinations(range(32), 2):
            row = placed.copy()
            row[i], row[j] = row[j], row[i]
            total = 0
            for b, exposed in enumerate(old):
                after = mixed(row, b)
                if exposed:
                    peak = 12 if exposed & after else 11
                else:
                    peak = 9 if after else 8
                total += (16 >> b) * peak
            independent.append(total)
        assert scores.tolist() == independent * 3
        assert min(independent) == round(swap.SCALE * wire_cost(net, initial, swap.RULE))


def test_pairing_detects_changed_duplicates_and_missing_rows():
    # Exercise comparison bookkeeping on copied baseline records only.
    baseline = {(int(r['seed']), r['mapping']):r for r in swap.read_csv(swap.CONTROL)
                if r['mapping'] in ('best', 'auto')}
    sample = []
    for seed, method in swap.DESIGN:
        row = dict(baseline[seed, 'best'], seed=seed, mapping=method, accepted=0)
        row['cost'] = float(row['cost'])
        row['qps'] = int(row['qps'])
        row['span_us'] = float(row['span_us'])
        sample.append(row)
    pairs, effects, unique = swap.compare(sample, baseline)
    assert len(pairs) == 128 and len(effects) == 8 and unique == 32
    assert all(e['ties'] == 16 and e['gain'] == 0 for e in effects if e['base'] == 'best')
    with pytest.raises(ValueError):
        swap.compare(sample[:-1], baseline)
    with pytest.raises(ValueError):
        swap.compare([dict(sample[0], fct_sha='0'*64), *sample[1:]], baseline)
