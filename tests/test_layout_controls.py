"""Offline diagnostics. These tests never call the packet simulator."""
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from src import layout_controls as controls
from src.portfolios import topology


def test_conflict_priority_is_early_to_late():
    net = replace(topology(128, 0, 25, 4), slow_links=((0, 1), (1, 3)))
    order = list(range(32))
    assert controls.score(net, order) == (16, 16)
    order[1], order[16] = order[16], order[1]
    assert controls.score(net, order) == (1, 1)
    order[3], order[16] = order[16], order[3]
    assert controls.score(net, order) == (0, 0)


def test_flat_random_objective_takes_first_draw():
    for m in ('sample', 'random'):
        net = topology(128, 0, 25, 8301)
        assert controls.random_diagnostic(net, 8301, m) == {
            m+'_distinct': 1, m+'_minima': 8, m+'_pick': 0}
    with pytest.raises(ValueError):
        controls.random_diagnostic(net, 8301, 'auto')


def test_kitor_retries_include_the_original_and_hold_topology_fixed():
    net = topology(128, 32, 25, 8302)
    r = controls.kitor_diagnostic(net, 8302)
    assert r['kitor32_rounds'] == r['kitor_rounds'] == r['best_rounds'] == 31
    assert r['kitor32_pairs'] < r['best_pairs'] <= r['kitor_pairs']
    assert 1 <= r['kitor32_pick'] < 32


def test_paired_effect_directions_and_policy_gate():
    def row(t):
        return SimpleNamespace(span_us=t, input_sha=str(t), qps=4)
    stats = controls.arm_effects(dict(plain=row(120), best=row(90),
                                      lane_only=row(108), auto=row(90)))
    assert stats['lane_only_changed'] == 1 and stats['auto_changed'] == 0
    assert stats['plain_to_best_pct'] == pytest.approx(25)
    assert stats['best_to_auto_pct'] == 0 and stats['interaction_us'] == -12


def test_controls_reject_incomplete_input_and_wrong_mapping_hash():
    data = pd.read_csv(controls.SOURCE)
    with pytest.raises(ValueError, match='missing'):
        controls.diagnose(data.iloc[:-1])
    query = (data.rule == controls.RULE) & (data.mapping == 'sample')
    row = next(data[query].itertuples(index=False))
    net = topology(128, row.count, 25, row.seed)
    assert sum(controls.check_plan(net, row).values()) == row.qps
    with pytest.raises(ValueError, match='input hash'):
        controls.check_plan(net, row._replace(input_sha='0'*64))
    with pytest.raises(ValueError, match='changed qps'):
        controls.check_plan(net, row._replace(qps=row.qps-1))
