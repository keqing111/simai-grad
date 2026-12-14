from itertools import product
from fractions import Fraction
import pytest
from src.lab import Flow,Offer,Fabric
from src.ready_kv import (reconstruct,SEEDS,N,ITEMS,EXTRA_ITEMS,ALL,BLOCK,CONFIG,SHAPES,SERVICE)
from src.ready_kv_build import controller
from src.ready_kv_audit import launch_times,timing,veto_count,verify_scores


def request(start):
    options = tuple(Offer(dst,BLOCK+1024) for dst in [128,129,130,131])
    return Flow(start,0,128,BLOCK+1024,offers=options)


def end(i,ready,finish,size=BLOCK+1024,launch=None):
    return dict(src=0,dst=128,id=i,ready_ns=ready,finish_ns=finish,
                bytes=size,launch_ns=launch if launch is not None else ready)


def test_domains():
    assert len(set(ITEMS+EXTRA_ITEMS))==216
    assert len(SEEDS)==6
    assert CONFIG['lag'][1]==200000
    assert SERVICE=={'s4':4000,'s3':3000,'s5':5000}
    for shape,s in product(SHAPES,SEEDS):
        assert {(c,m) for c,a,b,m in EXTRA_ITEMS if a==shape and b==s}=={
            ('s4','split'),('s4','own'),('s4','free'),('s3','split'),('s5','free')}


def test_same_timestamp_cache_read_precedes_completion():
    events = [end(0,0,10),end(1,10,15),end(2,11,18,1024)]
    parents = [request(t) for t in (0,10,11)]
    flows,out = reconstruct(32,'free',parents,[],[[1],[1],[1]],events)
    assert [f.offers[0].size for f in flows]==[BLOCK+1024,BLOCK+1024,1024]
    assert out['changed']==1


def test_cache_updates_during_queue_wait():
    events = [end(0,0,10,launch=5),end(1,9,17,1024,launch=14)]
    flows,_ = reconstruct(32,'tied',[request(0),request(9)],[],[[7],[7]],events)
    assert flows[1].offers==(Offer(128,1024),)
    with pytest.raises(ValueError,match='ambiguous'):
        reconstruct(32,'tied',[request(0),request(9)],[],[[7],[7]],
                    [events[0],end(1,9,17,1024,launch=10)])


def test_lru_and_budget():
    flows,_ = reconstruct(1,'tied',[request(0)],[128,128],[[1],[2],[1]],[end(0,0,10)])
    assert len(flows[0].offers)==4
    with pytest.raises(ValueError,match='invalid offer'):
        reconstruct(1,'tied',[request(0)],[128],[[1],[1]],[end(0,0,10)])


def test_fifo():
    assert list(launch_times([0,0,12,12],4))==[4,8,16,20]
    assert list(launch_times([0,0,12,12],0))==[0,0,12,12]


def test_corrupt_published_timing_rejected():
    line = lambda x:' '.join([str(x)]*N)
    r = dict(ready_ns=' '.join(map(str,range(N))),launch_ns=line(0),finish_ns=line(N),payload=line(256))
    with pytest.raises(ValueError,match='service queue'):
        timing(r,dict(bytes=N*256,scene='s4'))
    with pytest.raises(ValueError,match='dimensions'):
        timing(dict(r,launch_ns='0'),dict(bytes=N*256,scene='base'))


def test_lower_bound_keeps_ties_and_rejects_inconsistent_cost():
    estimates = {a:0 for a in [1,2,3]}
    assert veto_count(estimates,{1:4,2:4,3:5},{1:[4,5],2:[5,6],3:[7,8]})==1
    with pytest.raises(ValueError,match='lower bound'):
        veto_count(estimates,{1:4,2:4,3:5},{1:[4,5],2:[5,6],3:[3,8]})


def test_delay_counters_use_release_instead_of_completion():
    topo = Fabric(32,8,4,edge=100,trunk=100)
    x = dict(id=0,src=0,dst=128,launch_ns=0,finish_ns=10,path=0,bytes=100,
             tx_n=0,up_n=0,down_n=0,rx_n=0,estimate_ns=8,external_ns=0)
    y = dict(x,id=1,launch_ns=12,finish_ns=25,path=1,tx_n=1,rx_n=1)
    lines = ['0 0 128 100 -1 -1 0 0 128 100 0']*2
    verify_scores(topo,10,'joint+count',[x,dict(y,estimate_ns=16)],lines)
    with pytest.raises(ValueError,match='active state'):
        verify_scores(topo,0,'joint+count',[x,y],lines)


def shares(sizes):
    t,served = Fraction(0),0
    result = {}
    for value in sorted(set(sizes)):
        sharing = sum(v>served for v in sizes)
        t += (value-served)*sharing
        served = value
        for i,s in enumerate(sizes):
            if value==s:
                result[i]=t
    return result


def test_single_link_sharing_identity_exhaustive():
    # Unit speed, equal sharing, all jobs present at zero, no future arrivals.
    for b,*r in product(range(1,5),repeat=5):
        base=shares(r)
        joined=shares(r+[b])
        assert joined[len(r)]==b+sum(min(b,v) for v in r)
        assert all(joined[i]-base[i]==min(b,n) for i,n in enumerate(r))
        assert sum(joined.values())-sum(base.values())==b+2*sum(min(b,v) for v in r)


def test_variant_changes_block_unit():
    routing='pick_port(f,choose(f));'
    replay='    #include "routing.h"\n        snapshot_routes();\nf.finish=now();'
    r,p=controller(routing,replay)
    assert '512ULL * 256' in p and 'refresh(f);' in r and 'install(f.dst,keys.at(id))' in p


def test_same_timestamp_probe_and_reordered_fail():
    from src.ready_kv import check_order
    ends = [end(0,0,10,launch=5),end(1,9,17,1024,launch=10)]
    check_order(ends,[1,2,-1,-2])
    with pytest.raises(ValueError,match='other same-time'):
        check_order(ends,[1,-1,2,-2])
    with pytest.raises(ValueError,match='unexpected'):
        check_order(ends,[1,-1,-2])


def test_plot_axes_include_zero():
    from src.ready_kv_plot import ticks
    for vals in ([.71,1.44],[-3.4,8.8],[-75.04,-41.11]):
        axis=ticks(vals)
        assert 0 in axis and axis[0]<=min(vals) and axis[-1]>=max(vals)
