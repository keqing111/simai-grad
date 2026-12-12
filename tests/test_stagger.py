"""Scheduling invariants independent of the real SimAI packet measurements."""
from collections import Counter
from dataclasses import replace
import pytest
from src.stagger import (Case, Shape, Slot, routes, schedule, workload,
                         inspect_rows, compatibility)


@pytest.mark.parametrize('leaves,degree', [(4, 3), (8, 4), (12, 5)])
def test_no_endpoint_sharing_and_given_matching_is_legal(leaves, degree):
    case = Case(leaves=leaves, degree=degree)
    fab, jobs = routes(case, 416)
    assert fab.hosts == leaves * degree * 4
    assert sorted(h for j in jobs for h in j.hosts) == list(range(fab.hosts))
    assert all(tuple(dict.fromkeys(h//fab.per_leaf for h in j.hosts)) == j.leaves for j in jobs)
    for color in range(degree):
        assert sorted(l for j in jobs if j.color == color for l in j.leaves) == list(range(leaves))


def test_cassini_score_reduces_to_table_one_for_equal_demand():
    assert compatibility([[1,1,1,0,0,0,0,0],[1,1,1,0,0,0,0,0]]) == 5/8
    assert compatibility([[1,1,1,0,0,0,0,0],[0,0,0,1,1,1,0,0]]) == 1
    assert compatibility([[.75,.75],[.75,.75]]) == .5


def test_circular_shift_on_two_jobs_earliest_gap_fixed_order():
    case = Case(leaves=2, degree=2, iters=2, gap_us=2)
    _, jobs = routes(case, 51)
    plan = schedule(case, jobs, Shape(2000, 2000), 'circle')
    assert sorted(p[0].launch for p in plan) == [0,2000]
    assert all(p[1] == Slot() for p in plan)


def test_identical_rd_messages_under_every_order_and_plan():
    case = Case(iters=3, mixed=True)
    fab, jobs = routes(case, 51)
    first = None
    for method in ('sync','even','colored','rotate','hand','circle','reserve','flex'):
        plan = schedule(case, jobs, Shape(24000, 30000), method)
        fs = workload(case, jobs, plan, 51)
        assert len(fs) == 3*case.iters*fab.hosts
        msgs = Counter((f.job, f.src, f.dst, f.size, f.path, f.step//3) for f in fs)
        first = first or msgs
        assert first == msgs
        assert all(f.path == f.src % 4 for f in fs)
        assert all(f.gap_ns == (jobs[f.job].gap if f.step and not f.step%3 else 0) for f in fs)
        for s in range(case.iters*3):
            assert sorted(f.dst for f in fs if f.step == s) == list(range(fab.hosts))


def test_local_first_rab_volume_and_steps():
    case = Case(algorithm='rab', iters=1)
    fab, jobs = routes(case, 51)
    for method, ratio in [('far', 1), ('sync', .25)]:
        plan = schedule(case, jobs, Shape(12000, 14000), method)
        fs = workload(case, jobs, plan, 51)
        from0 = sorted((f for f in fs if f.src == 0),key=lambda f:f.step)
        assert sum(f.size for f in from0) == case.size*1.75
        assert sum(f.size for f in from0 if f.dst >= fab.per_leaf) == case.size*ratio
        assert [f.size for f in from0] == [case.size//k for k in (2,4,8,8,4,2)]
        assert [f.dst for f in from0] == [f.dst for f in reversed(from0)]


def test_calendar_blocks_both_racks_and_can_hide_wait():
    case = Case(leaves=4, degree=4, iters=3)
    _, jobs = routes(case, 42)
    shape = Shape(24000, 32000)
    for method in ('reserve','flex'):
        plan = schedule(case, jobs, shape, method)
        for leaf in range(case.leaves):
            starts = sorted(s.gate for j, p in zip(jobs, plan) if leaf in j.leaves for s in p)
            assert min(y-x for x,y in zip(starts, starts[1:])) >= shape.remote
        if method == 'flex':
            assert {p[0].dim for p in plan} == {0,1,2}


def test_wait_is_in_jct_and_bad_barrier_or_port_is_rejected():
    case = Case(leaves=2,degree=1,iters=1)
    fab, jobs = routes(case, 42)
    fs = workload(case,jobs,[[Slot(dim=0, launch=3000)]],42)
    rows = [dict(id=i, src=f.src, dst=f.dst, bytes=f.size, job=f.job, step=f.step,
                 ready_ns=3000+1000*f.step,launch_ns=3000+1000*f.step,
                 finish_ns=4000+1000*f.step,port=4000+i,path=f.path if f.step==0 else -1,
                 observed=f.path if f.step==0 else -1, packets=100 if f.step==0 else 0)
            for i,f in enumerate(fs)]
    m = inspect_rows(case, fab, fs, rows)
    assert m['jct_us'] == 6 and m['wait_us'] == 3 and m['network_us'] == 3
    for i,corrupt in [(8,{'ready_ns':3999}), (0,{'observed':9}), (7,{'port':0})]:
        bad = rows.copy()
        bad[i] = {**bad[i],**corrupt}
        with pytest.raises(ValueError):
            inspect_rows(case,fab,fs,bad)


def test_jitter_is_paired_and_is_not_visible_to_calendar():
    a = Case(iters=8)
    b = replace(a,jitter_us=20)
    _, jobs = routes(a, 4628)
    _, jobs2 = routes(b, 4628)
    assert jobs == jobs2
    gaps = []
    for method in ('reserve','flex'):
        p = schedule(a,jobs,Shape(5000,9000),method)
        assert p == schedule(b,jobs,Shape(5000,9000),method)
        gaps.append([f.gap_ns for f in workload(b,jobs,p,4628)])
    assert gaps[0] == gaps[1] and len(set(gaps[0]))>3


def test_shorter_holds_cover_local_profile_and_packed_hand_schedule():
    case = Case(iters=4, mixed=True)
    shape = Shape(24000,32000)
    _,jobs = routes(case,490)
    for method in ('short','compact'):
        plans = schedule(case,jobs,shape,method)
        for leaf in range(case.leaves):
            starts = sorted(s.gate for j,p in zip(jobs,plans) if leaf in j.leaves for s in p)
            assert min(y-x for x,y in zip(starts,starts[1:])) == shape.local
        assert any(p[0].dim for p in plans) == (method == 'compact')
    plans = schedule(case,jobs,shape,'packed')
    assert all(p[0].launch + p[0].dim*shape.local == j.color*shape.local for j,p in zip(jobs,plans))
    with pytest.raises(ValueError):
        schedule(replace(case,algorithm='rab'),jobs,shape,'compact')


def test_exact_manual_shift_and_anchored_fixed_order():
    case = Case(mixed=True)
    _,jobs = routes(case,490)
    shape = Shape(24000,32000)
    manual = schedule(case,jobs,shape,'tight')
    fixed = schedule(case,jobs,shape,'anchored')
    for j,mp,fp in zip(jobs,manual,fixed):
        assert mp[0].launch + mp[0].dim*shape.local == j.color*shape.remote
        assert all(s.dim == min(j.color,2) for s in fp)
        assert mp[1:] == [Slot(dim=mp[0].dim)]*(case.iters-1)
        assert all(s.gate >= s.dim*shape.local for s in fp)
    for leaf in range(case.leaves):
        starts = sorted(s.gate for j,p in zip(jobs,fixed) if leaf in j.leaves for s in p)
        assert min(y-x for x,y in zip(starts,starts[1:])) >= shape.local


def test_step_reordering_preserves_all_eight_contributors():
    # Check per-rank input rank sets under the abstract commutative reduction.
    case = Case(iters=1)
    _,jobs = routes(case,490)
    for dim in (0,1,2):
        fs = workload(case,jobs,[[Slot(dim=dim)] for j in jobs],490)
        known = {h:{h} for j in jobs for h in j.hosts}
        for s in range(3):
            step = [f for f in fs if f.step==s]
            assert all(known[f.src].isdisjoint(known[f.dst]) for f in step)
            known = {f.dst:known[f.src] | known[f.dst] for f in step}
        assert all(known[h] == set(j.hosts) for j in jobs for h in j.hosts)


def test_paired_manual_comparison_preserves_losing_cases_and_rejects_unfairness():
    from src.stagger import summarize
    data = []
    for method,values in [('hand',[20,20]),('tight',[21,16]),('compact',[19,17])]:
        for seed,v in enumerate(values):
            data.append(dict(case='equal',seed=seed,method=method,jct_us=v,
                             max_jct_us=v+1,wait_us=1,network_us=v-6,
                             bytes=432,cross_bytes=144,overlap=.1))
    rows = summarize('main',data)
    compact, = [r for r in rows if r['method']=='compact']
    assert compact['manual'] == 'tight' and compact['wins'] == 1
    assert compact['gain_pct'] == pytest.approx(100*(1-36/37))
    assert compact['oracle_gain_pct'] == 0
    with pytest.raises(ValueError):
        summarize('main',data[:-1])
    with pytest.raises(ValueError):
        summarize('main',data[:-1]+[{**data[-1], 'network_us':200}])


def test_rab_exact_spacing_keeps_local_first_and_pays_delay_once():
    case = Case(algorithm='rab')
    _,jobs = routes(case,5411)
    shape = Shape(22000,18000)
    plans = schedule(case,jobs,shape,'spacing')
    for j,p in zip(jobs,plans):
        assert p == [Slot(2,j.color*shape.remote)] + [Slot(2)]*(case.iters-1)
