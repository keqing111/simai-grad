"""Pure checks. No compiler, packet simulator or retained runs are required."""
from dataclasses import replace

import numpy as np
import pytest

from src import protect, protect_ack
from src.lab import ROOT
from src.protect_audit import (borrow_status, check_barriers, delta, individual,
                               reference, summaries)


def test_registered_matrix_and_holdout_separation():
    assert len(set(protect.trials())) == len(protect.trials()) == 240
    assert len(set(protect_ack.trials())) == len(protect_ack.trials()) == 348
    assert not set(protect.SEEDS).intersection(protect_ack.SEEDS)
    assert reference('holdout', 'train-static') == 'both-iso'
    assert reference('holdout', 'kv-static') == 'base-iso'
    assert reference('holdout', 'prio-fit') == 'prio-iso'
    assert reference('initial', 'shared') == 'iso-shared'
    with pytest.raises(ValueError, match='incomplete'):
        summaries([])


def test_paired_workloads_and_separate_training_controls():
    for module in (protect, protect_ack):
        seed = module.SEEDS[0]
        _, m, t, _, _ = module.setup(2, 55, seed, module.POLICIES[0])
        assert len(t) == 288 + 2 * 28 * 48
        assert all(len(f.offers) == 4 and f.src % 8 < 6 for f in t[:m.n])
        assert all(f.src % 8 in (6, 7) for f in t[m.n:])
        assert module.setup(2, 55, seed, module.POLICIES[-1])[2] == t
        shifted = module.setup(2, 55, seed, module.REFS[0])[2]
        assert shifted[m.n:] == t[m.n:]
        assert shifted[:m.n] == [replace(f, start_ns=f.start_ns + 2_000_000_000)
                                 for f in t[:m.n]]
        assert module.setup(2, 75, seed, module.POLICIES[0])[2][m.n:] == t[m.n:]
        with pytest.raises(ValueError):
            module.setup(2, 75, seed, module.REFS[0])


def test_hooks_preserve_original_hash_and_observe_reverse_queue():
    r, h = (ROOT / 'src/routing.h').read_text(), (ROOT / 'src/replay.h').read_text()
    routing, replay = protect_ack.with_ack(r, h)
    assert 'AckHighPrio' in replay
    assert 'HostEcmpHash' in replay and 'ack.sport==100' in replay
    assert 'pair && rev!=path' in replay and 'f.ack_seen=spine' in replay
    assert replay.count('QbbDequeue') == h.count('QbbDequeue') == 1
    with pytest.raises(ValueError):
        protect_ack.with_ack(r.replace('    pick_port(f,choose(f));', ''), h)


def test_computation_gap_bounds_and_late_completion():
    steps = [[[i * 10000, (i + 1) * 10000] for i in range(6)] +
             [[i * 10000 + 150000, (i + 1) * 10000 + 150000] for i in range(6, 12)]]
    ends, gaps = check_barriers(steps, 1, 2)
    assert ends == [270000] and gaps == [[(60000, 210000)]]
    assert borrow_status('fit', 0, 60000, 210001, 145000, ends, gaps) == (1, 1)
    assert borrow_status('idle', 0, 60000, 210000, 146000, ends, gaps) == (1, 0)
    assert borrow_status('static', 0, 270000, 290000, 15000, ends, gaps) == (0, 0)
    for rule, now in [('static', 60000), ('fit', 60000), ('idle', 210000)]:
        with pytest.raises(ValueError):
            borrow_status(rule, 0, now, 220000, 145001, ends, gaps)
    steps[0][6][0] += 1
    with pytest.raises(ValueError, match='barrier'):
        check_barriers(steps, 1, 2)


def test_kv_wait_is_included_and_unmatched_ack_rejected():
    block, prev = [], 0
    for i in range(168):
        start = prev + (150000 if i and i % 6 == 0 else 0)
        prev = start + 10000
        block.append([start, prev])
    record = dict(stage='initial', jobs=1, rate=55, seed=16401, policy='pin', steps=[block],
                  observed=1632, train_links=1, pfc=0, ack={},
                  kv=[[i, i+2000, i+7000, 100, 1, 4000] for i in range(288)])
    record.update(dict.fromkeys(('mode', 'input_sha', 'qp_sha', 'flow_sha',
                                 'train_paths', 'exe', 'conf'), 'test'))
    metrics = individual(record)
    assert metrics['kv_p95_us'] == 7 and metrics['kv_wait_max_us'] == 2
    record.update(stage='holdout', policy='both-static', train_links=0,
                  ack=dict(ack_packets=1632, train_ack_other=1))
    with pytest.raises(ValueError, match='path mismatch'):
        individual(record)


def test_exact_paired_bootstrap_keeps_pairing():
    x = np.arange(1, 7, dtype=float)
    np.testing.assert_allclose(delta(2*x, x), [100, 100, 100])
    np.testing.assert_allclose(delta(x, 2*x), [-50, -50, -50])
    with pytest.raises(ValueError):
        delta(x[:5], x[:5])


def test_plot_requires_all_held_out_policies():
    from xml.etree import ElementTree
    from src.protect_plot import render
    rows = [dict(policy=p, stage='holdout', jobs=2, rate=55, train_over_iso_pct=1.5,
                 low_pct=-1.2, high_pct=6.5, kv_p95_us=1800) for p in protect_ack.POLICIES]
    graph = ElementTree.fromstring(render(rows))
    labels = set(graph.itertext())
    assert set(protect_ack.POLICIES).issubset(labels)
    with pytest.raises(KeyError):
        render(rows[:-1])


def test_whole_request_upper_bound_counts_bytes_and_equality():
    from src.protect_audit import size_bound
    values = [10, 1812500, 1812501]
    assert size_bound(values) == dict(max_bytes=1812500, eligible=2, total=3,
                                      eligible_bytes=1812510, total_bytes=sum(values))
    with pytest.raises(ValueError):
        size_bound(values, gap_ns=4000)
