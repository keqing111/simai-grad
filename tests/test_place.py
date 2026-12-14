"""Placement invariants, boundary controls and paired comparisons."""
from collections import Counter
from dataclasses import replace

import pytest

from src.place import (BOUNDARY_CASES, CASES, EXTRA_CASES, ITEMS, EXTRA_ITEMS,
                       BOUNDARY_ITEMS, HOLDOUT_ITEMS, SEEDS, assign, batch, coloring, guarded, locality,
                       matching, ring_edges, traffic)
from src.place_audit import contrasts, layout_check


def test_locality_recurses_on_largest_then_smallest_fitting():
    free = {0: (0, 1, 2), 1: (8, 9), 2: (16, 17, 18, 19, 20, 21)}
    assert locality(free, 8) == (16, 17, 18, 19, 20, 21, 8, 9)
    assert free == {0: (0, 1, 2)}
    assert locality(free, 2) == (0, 1)
    assert free == {0: (2,)}


def test_matching_can_augment_and_reject_infeasible_input():
    assert matching([[0, 1], [0]]) == [1, 0]
    with pytest.raises(ValueError, match="no perfect matching"):
        matching([[0], [0]])


def test_coloring_multigraph_and_collapse():
    edges = [(0, 0, 2), (1, 0, 2), (2, 0, 1), (3, 1, 2), (4, 2, 0)]
    full = coloring(edges, 4, 3)
    assert set(full) == set(edges)
    assert len({(a, k) for (j, a, b), k in full.items()}) == len(edges)
    assert len({(b, k) for (j, a, b), k in full.items()}) == len(edges)
    assert coloring(edges, 4, 2) == {e: k % 2 for e, k in full.items()}


def test_both_directed_legs_matter_to_guard():
    # Route 0 occupies a's uplink, route 1 occupies b's downlink.
    route = guarded({(0, 0, 2): 0, (1, 3, 1): 1}, [100, 20, 40], 2)
    assert route(2, 0, 1) == (20, 20, 1)
    assert route(2, 0, 3) == (0, 0, 1)
    assert route(2, 2, 1) == (0, 0, 0)


def test_allocation_coverage_and_disjoint_gpu_groups():
    total = ITEMS + EXTRA_ITEMS + BOUNDARY_ITEMS + HOLDOUT_ITEMS
    assert len(set(total)) == len(total) == 432 + 336 + 352 + 128
    for case, seed, method in total:
        spec = batch(case, seed)
        layout_check(spec, method)


@pytest.mark.parametrize("case", (*CASES, *EXTRA_CASES, *BOUNDARY_CASES))
def test_methods_keep_old_routes_and_same_traffic(case):
    spec = batch(case, 8111)
    base, _ = assign(spec, "compact_guard")
    residents = ring_edges(spec.residents)
    sample = None
    for method in ("degree_guard", "size_guard", "fit_guard", "compact_guard"):
        groups, paths = assign(spec, method)
        assert groups[:len(spec.residents)] == base[:len(spec.residents)]
        old = {k: paths[k] for k in residents}
        assert len({(a, k) for (j, a, b), k in old.items()}) == len(old)
        assert len({(b, k) for (j, a, b), k in old.items()}) == len(old)
        flows = traffic(spec, method)
        signature = (old, [(f.job, f.step, f.start_ns, f.size) for f in flows],
                     sum(f.size for f in flows if f.src//8 != f.dst//8))
        if sample is None:
            sample = signature
        assert sample == signature
    if case == "jitter":
        assert len(set(spec.starts)) > 1
        # Guard placement cannot peek at the release schedule.
        assert assign(spec, "fit_guard") == assign(replace(spec, starts=(0,)*14), "fit_guard")


def test_fragmentation_lower_bound_and_redundant_search_in_tight_case():
    for seed in SEEDS:
        spec = batch("tight", seed)
        assert all(len(free) == 4 for free in spec.idle)
        assert sorted(Counter(a for _, a, b in ring_edges(spec.residents)).values()) == [1]*8+[2]*8
        degree = layout_check(spec, "fit_guard")
        assert sum(v > 2 for v in degree.values()) == 4
        assert assign(spec, "size_guard") == assign(spec, "fit_guard")


def test_mixed_has_no_resident_pairs_to_mirror():
    spec = batch("mixed", 8211)
    assert all(len({v//8 for v in hosts}) == 3 for hosts in spec.residents)
    assert assign(spec, "mirror_guard") == assign(spec, "size_guard")


def test_paired_improvement_uses_seed_denominators_and_counts_harmed_jobs():
    data = {}
    for seed, base, candidate in [(7311, 100, 80), (7312, 200, 230)]:
        for name, ns in (("base", base), ("new", candidate)):
            data["tight", seed, name] = dict(avg_us=ns, new_us=ns, old_us=ns, worst_us=ns,
                                             finish_ns=" ".join([str(ns)]*14))
    rec = contrasts("tight", (7311, 7312), data, "base", "new")
    assert rec["avg_gain_pct"] == 2.5
    assert (rec["wins"], rec["ties"], rec["losses"]) == (1, 0, 1)
    assert rec["hurt10"] == 14
    assert rec["hurt10_old"] == 8
    assert rec["hurt10_new_short"] == 3

def test_holdout_separates_placement_from_path_scoring():
    for seed in range(8311, 8327):
        spec = batch("holdout", seed)
        assert spec.fabric.hosts == 256
        assert len(spec.residents) == 16
        assert Counter(spec.sizes[16:]) == {2**18: 2, 2**20: 10}
        assert assign(spec, "binary_guard")[0] == assign(spec, "countplace_guard")[0]
        assert assign(spec, "fit_guard")[0] == assign(spec, "fit_count")[0]
        old = ring_edges(spec.residents)
        pins = [assign(spec, m)[1] for m in ("binary_guard", "countplace_guard", "fit_guard", "fit_count")]
        assert all(len({p[e] for p in pins}) == 1 for e in old)
