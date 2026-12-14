"""Tests of the new placement inputs, bounds, ACK instrumentation and paired metrics."""
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from src.placement_next import (EXTRA, ITEMS, METHODS, PROFILES, UNEVEN, batch, decision,
                                exposure, make, ring_edges, verify_trace)
from src.placement_next_audit import compare, layout
from src.placement_next_build import priority


def test_grid():
    assert len(set(ITEMS))==len(ITEMS)==432
    assert len(set(EXTRA))==len(EXTRA)==360
    assert {s for _,s,_ in EXTRA}.isdisjoint(s for _,s,_ in ITEMS)


@pytest.mark.parametrize("case",list(PROFILES)+list(UNEVEN))
def test_disjoint_slots_and_registered_footprint(case):
    seed = 17351 if case in UNEVEN else 17301
    spec = batch(case,seed)
    old = len(spec.residents)
    assert Counter(map(len,spec.idle))==(Counter({2:8,6:8}) if case in UNEVEN
                                        else Counter({4:spec.fabric.leaves}))
    assert len(set(i for g in (*spec.residents,*spec.idle) for i in g))==spec.fabric.hosts
    assert len(spec.sizes)==old+3*spec.fabric.leaves//8
    metrics = [layout(spec,m)[0] for m in METHODS]
    for key in ("cross_bytes","bytes","n","cross","topo_sha"):
        assert len(set(r[key] for r in metrics))==1
    if case in UNEVEN:
        expected = {"slack":0,"partial":2,"packed":6}[case.removeprefix('fast_')]
        assert all(r["overloaded"]>=expected for r in metrics)
        assert metrics[0]["overloaded"]==expected
        assert replace(spec)==batch(case.removeprefix('fast_'),seed)
    if case in ("ordinary","scale","easy","slack"):
        assert metrics[0]['shared_ports_step0']==0


def test_late_and_dense_do_not_use_release_times():
    late,dense = batch("late",17301),batch("dense",17301)
    assert replace(late,starts=dense.starts)==dense and late.starts!=dense.starts
    assert all(decision(late,m)==decision(dense,m) for m in METHODS)


def test_static_cap_on_every_incumbent_port():
    changes = 0
    violations_without_cap = 0
    for seed in range(17301,17313):
        spec = batch('dense',seed)
        old = ring_edges(spec.residents)
        _,ref = decision(spec,'size_guard')
        budget = exposure(spec,ref)
        _,safe = decision(spec,'safe')
        _,loose = decision(spec,'loose')
        assert all(safe[e]==ref[e] for e in old)
        now = exposure(spec,safe)
        assert all(v<=budget.get(p,0) for p,v in now.items())
        changes += sum(now.values())<sum(budget.values())
        violations_without_cap += sum(v>budget.get(p,0) for p,v in exposure(spec,loose).items())
    assert changes>0 and violations_without_cap>0


def test_equivalence_without_possible_conflict():
    spec = batch("easy",17307)
    assert decision(spec,'size_guard')==decision(spec,'safe')==decision(spec,'loose')


def test_ack_instrumentation_leaves_data_plane_decisions_intact():
    path = Path(__file__).resolve().parents[1]/"src"
    r,h = (path/"routing.h").read_text(),(path/"replay.h").read_text()
    routing,replay = priority(r,h)
    assert routing==r
    assert replay.count('AckHighPrio')==1 and 'check(q==0' in replay


def test_paired_estimand_and_strict_harm_cutoff():
    def record(ns):
        return dict(avg_us=sum(ns)/2,old_us=ns[0],new_us=ns[-1],p95_us=max(ns),
                    worst_us=max(ns),old=1,ns=ns)
    pairs=[(record((100,100)),record((110,90))),(record((1000,1000)),record((1110,1290)))]
    d = compare(pairs,"a","b","c")
    assert d["hurt10"]==2 and d["hurt10_old"]==1 and d["avg_gain"]==-10
    assert d["ties"]==1 and d["losses"]==1 and d["worst_loss_pct"]==29


def test_reject_inconsistent_path_and_readiness():
    spec = batch("ordinary",17301)
    flows = make(spec,"safe")[2]
    f = flows[0]
    row = dict(job=f.job,step=f.step,src=f.src,dst=f.dst,bytes=f.size,
               path=f.path,observed=99,ready_ns=f.start_ns+1)
    with pytest.raises(ValueError,match="spine"):
        verify_trace(spec,[f],[row])
    with pytest.raises(ValueError,match="barrier"):
        verify_trace(spec,[f],[dict(row,observed=f.path)])
