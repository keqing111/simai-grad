from collections import Counter
from dataclasses import replace

import pytest

from src.hetero import build, certify
from src.hetero_stress import (SEEDS, make, cases, compare, stress_steps,
                               validate, TRIALS)


def test_new_seeds_nested_link_sets_and_exact_errors():
    assert len(SEEDS) == len(set(SEEDS)) == 8 and min(SEEDS) > 186
    for seed in SEEDS:
        sparse, medium, full = [make(seed, count, 25, 0)[0] for count in (4, 16, 32)]
        assert len(dict(sparse.slow_links)) == 4
        assert len(dict(medium.slow_links)) == 16
        assert len(dict(full.slow_links)) == 32
        assert set(sparse.slow_links) < set(medium.slow_links) < set(full.slow_links)
        assert all(0 <= p < 4 for _, p in full.slow_links)
        assert make(seed, 32, 50, 0)[0] == replace(full, reduced=50)
        changed = []
        for mistakes in (8, 16):
            true, obs = make(seed, 32, 25, mistakes)
            assert true == full
            changed.append(set(obs.slow_links) - set(true.slow_links))
            assert len(changed[-1]) == mistakes
        assert changed[0] < changed[1]
    assert any(len(set(Counter(dict(make(seed,32,25,0)[0].slow_links).values()).values())) > 1
               for seed in SEEDS)


def test_stress_matrix_and_unbalanced_allreduce():
    assert len(set(cases())) == len(cases()) == len(TRIALS)*len(SEEDS) == 176
    for count, rate, method, errors in TRIALS:
        fab, obs = make(SEEDS[0], count, rate, errors)
        fs = build(fab, 4194304, method, grouping=obs)
        certify(fs, 128, 4194304)
        if method.endswith('dense'):
            assert len(fs) == 5632


def test_round_diagnostics_count_only_two_distinct_degraded_links():
    rows = [dict(src=0, dst=4, step=2, bytes=64), dict(src=1, dst=4, step=2, bytes=96),
            dict(src=8, dst=12, step=2, bytes=96), dict(src=0, dst=3, step=0, bytes=64),
            dict(src=16, dst=20, step=2, bytes=64)]
    steps = [dict(step=0, cross_bytes=0), dict(step=2, cross_bytes=320)]
    stats = stress_steps(steps, rows, {0:0, 1:1, 2:2, 3:2})
    assert stats == dict(distinct_bytes=160, same_slow_bytes=96, exposed_bytes=320)
    with pytest.raises(ValueError):
        stress_steps(steps, rows[:-1], {0:0, 1:1, 2:2, 3:2})


def test_reject_missing_and_duplicate_results():
    with pytest.raises(ValueError):
        validate([])
    with pytest.raises(ValueError):
        compare([dict(seed=187, slowed=4, rate=25, method='whole', errors=0, span_us=100)]*2)


def test_stress_aggregate_crosscheck_is_independent_of_measured_pair_log():
    from src.hetero_stress import audit_steps, signature
    fab, obs = make(189, 4, 25, 0)
    keys = dict(seed=189, slowed=4, rate=25, method='group_dense', errors=0)
    steps = []
    for t in range(14):
        size = 128 * (4194304 >> (1 + min(t,13-t)))
        cross = 2 <= t <= 11
        steps.append(dict(**keys, step=t, start_ns=t*100000, end_ns=(t+1)*100000,
                          span_ns=100000, bytes=size, cross_bytes=size if cross else 0,
                          slow_bytes=0, qps=(512 if cross else 128), bound_ns=1000))
    record = dict(**keys, actual=signature(fab), grouping=signature(obs),
                  rounds=14, bytes=1065353216, cross_bytes=260046848, slow_bytes=0, qps=5632,
                  span_us=1400, cross_us=1000, bound_us=14,
                  distinct_bytes=24*1024**2, same_slow_bytes=0, exposed_bytes=192*1024**2)
    audit_steps(record, steps)
    for bad in [dict(record, exposed_bytes=0), dict(record, method='dense'),
                dict(record, qps=1792), dict(record, cross_us=2)]:
        with pytest.raises(ValueError):
            audit_steps(bad, steps)
