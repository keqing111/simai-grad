"""Holdout parity, rejection and timing reconstruction for the C++ admission kernel."""
import csv

import pytest

from src.place_fast import (METHODS, OUTPUT, SEEDS, batch, check_plan, compile_kernel,
                            fixed_routes, invoke, pack, recover, summarize)


@pytest.fixture(scope='module')
def native(tmp_path_factory):
    return compile_kernel(tmp_path_factory.mktemp('placement'))


@pytest.mark.parametrize('seed', SEEDS)
def test_exact_old_assignment(native, seed):
    spec = batch('holdout', seed)
    pins = fixed_routes(spec)
    packed = pack(spec, pins)
    for method in METHODS:
        decisions, elapsed = invoke(native, packed, method, 4)
        assert elapsed > 0
        check_plan(spec, method, pins, decisions)
        assert len(set(rack for _, a, b, _, _ in decisions for rack in (a, b))) == 24


def test_invalid_shape_pins_and_decision_rejected(native):
    spec = batch('holdout', 8311)
    pins = fixed_routes(spec)
    packed = pack(spec, pins)
    plan, _ = invoke(native, packed, 'fit_guard')
    plan[1] = (plan[1][0], *plan[0][1:])
    with pytest.raises(ValueError, match='reuse'):
        recover(spec, pins, plan)
    packed[4:8] = packed[:4]
    with pytest.raises(ValueError, match='rejected'):
        invoke(native, packed, 'fit_guard')
    other = batch('tight', 7311)
    with pytest.raises(ValueError, match='layout'):
        pack(other, fixed_routes(other))


def test_archive_reduces_timing_blocks_by_seed_and_rejects_gaps():
    with (OUTPUT / 'timings.csv').open() as fp:
        rows = list(csv.DictReader(fp))
    with (OUTPUT / 'summary.csv').open() as fp:
        summary = list(csv.DictReader(fp))
    assert summary == [{k: str(v) for k, v in r.items()} for r in summarize(rows)]
    with pytest.raises(ValueError, match='timing'):
        summarize(rows[1:])
