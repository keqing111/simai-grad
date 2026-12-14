from dataclasses import replace
from itertools import combinations, product
import pandas as pd
import pytest

from src import live,pressure,prefix,recheck
from src.lab import Flow,Offer


def test_two_affected_probability_by_enumeration():
    cases = [(a^b).bit_count()==1 and i!=j for a,b in combinations(range(32),2)
             for i,j in product(range(4),repeat=2)]
    assert sum(cases)/len(cases)==pytest.approx(recheck.sparse_probability(32))
    assert recheck.sparse_probability(128)==pytest.approx(0.04133858)
    with pytest.raises(ValueError):
        recheck.sparse_probability(23)


def test_symmetric_background_no_link_slowdown_or_nic_overlap():
    full,bg = pressure.workload('full',12001)
    stale,bg2 = pressure.workload('stale',12001)
    assert not pressure.NET.slow_links and pressure.NET.trunk==100
    assert bg==bg2 and len(bg)==32 and len(set(f.src for f in bg))==32
    assert sum(x!=y for x,y in zip(full.slow_links,stale.slow_links))==16
    assert all(f.src%8==f.dst%8==4 and replace(f,src=f.dst,dst=f.src) in bg for f in bg)
    assert {pressure.endpoint(i) for i in range(128)}.isdisjoint(f.src for f in bg)


def test_inactive_shift_and_coverage():
    a = pressure.plan('half',12001,'order')
    b = pressure.plan('half',12001,'shift')
    assert a==b and b[-1]['conflicts']==0
    assert len({x.src for x in a[2]})==128
    ar = [dict(job=0,src=0,dst=1,step=i,bytes=(241 if i==0 else 1),
               ready_ns=50000+i,launch_ns=50000+i,finish_ns=50001+i) for i in range(14)]
    bg = dict(job=-1,ready_ns=0,finish_ns=50015)
    assert pressure.timeline([bg]+ar,1,1)['span_us']==.014
    with pytest.raises(ValueError,match='background ended'):
        pressure.timeline([dict(bg,finish_ns=50014)]+ar,1,1)
    with pytest.raises(ValueError,match='barrier'):
        pressure.timeline([bg]+ar[:-1]+[dict(ar[-1],ready_ns=50012)],1,1)


def test_dual_budget_and_order():
    u = prefix.BLOCK
    for size,eligible in ((10*u,[32,33,35]),(10*u-1,[33,35]),(100*u,[32,33,35])):
        f = Flow(0,0,32,size+u,offers=tuple(Offer(32+j,size+n*u) for j,n in enumerate([1,0,2,0])))
        selected = prefix.capped(f)
        assert [x.dst for x in selected.offers]==eligible and selected.dst==eligible[0]


def test_only_finished_cache_reusable_and_last_block_sent():
    b = prefix.BLOCK
    parent = [Flow(t,0,32,2*b,offers=(Offer(32,2*b),Offer(33,2*b))) for t in (0,10,11)]
    ended = [dict(id=i,src=0,dst=32,ready_ns=f.start_ns,bytes=b if i==2 else 2*b,finish_ns=t)
             for i,(f,t) in enumerate(zip(parent,(10,20,21)))]
    replay,stats = live.reconstruct(2,'tied',parent,[],[[1,2]]*3,ended)
    assert list(map(lambda f:len(f.offers),replay))==[2,2,1]
    assert stats['changed']==1 and stats['min_bytes']==5*b and replay[-1].size==b
    with pytest.raises(ValueError,match='invalid live decision'):
        live.reconstruct(2,'tied',parent,[],[[1,2]]*3,[ended[0],dict(ended[1],bytes=b),ended[2]])
    with pytest.raises(ValueError,match='reordered'):
        live.reconstruct(2,'tied',parent,[],[[1,2]]*3,ended[::-1])


def test_lru_eviction_and_noncontiguous_block():
    b = prefix.BLOCK
    f = Flow(0,0,32,3*b,offers=(Offer(32,3*b),Offer(33,3*b)))
    end = dict(id=0,src=0,dst=32,ready_ns=0,bytes=3*b,finish_ns=10)
    replay,stats = live.reconstruct(2,'free',[f],[32],[[1,2,3],[1,2,3]],[end])
    assert replay[0].size==3*b and stats['tied']==1


def test_paired_means_and_unmatched_inputs():
    c = recheck.compare([1,1,1,5],[1,1,1,1],'a','b','c','x')
    assert (c['reduction'],c['avg_pair_pct'],c['wins'],c['ties'])==(50,20,1,3)
    f = pd.DataFrame([dict(method='a',seed=1,z=0),dict(method='b',seed=1,z=1)])
    with pytest.raises(ValueError,match='unpaired'):
        list(recheck.effects(f,'test',[('a','b')],['z'],['z']))
