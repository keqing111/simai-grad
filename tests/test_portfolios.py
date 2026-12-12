from collections import Counter
from dataclasses import replace
import pytest
from src.hetero import fabric,certify


def test_padding_skips_early_cross_class_collisions():
    from src.portfolios import layout_candidates,conflicts
    fab=replace(fabric(128,'clean',7),slow_links=((3,0),(5,1),(9,2),(15,3)))
    order=layout_candidates(fab)
    assert all(sorted(v)==list(range(32)) for v in order.values())
    assert conflicts(fab,order['group'])[0]>0
    assert conflicts(fab,order['pad'])[:3]==[0,0,0]
    for kind in ('clean','aligned','mixed'):
        g=fabric(128,kind,7)
        assert conflicts(g,layout_candidates(g)['pad'])[:3]==[0,0,0]


def test_preserves_lane_and_path_byte_totals():
    from src.portfolios import allocation
    for rates in [(100,100,100,100),(25,100,100,100),(100,25,100,25),(100,50,100,100)]:
        for size in [1024,65536,1048576]:
            for method in ['spoke','wheel']:
                table=allocation(size,rates,method)
                assert len(table)==4 and all(sum(t for p,t in l)==size for l in table)
                assert all(len(l)==len({p for p,t in l}) for l in table)
                loads=Counter()
                for lane in table:
                    for p,t in lane:
                        assert t>0 and t%4==0
                        loads[p]+=t
                assert max(abs(loads[i]-4*size*r/sum(rates)) for i,r in enumerate(rates))<=12


def test_calibration_and_critical_path():
    from src.portfolios import choose
    p={0:{'whole':(70.,4),'dense':(60.,16)},1:{'whole':(90.,4),'dense':(80.,16)}}
    assert choose(p,[0,1],'min')=={0:'dense',1:'dense'}
    assert choose(p,[0,1],'budget')=={0:'whole',1:'dense'}
    assert choose(p,[0],'budget')=={0:'dense'}


def test_mapped_schedule_is_valid_and_no_slower_estimate():
    from src.portfolios import schedule
    from src.hetero import build
    fab=fabric(32,'mixed',12)
    flows,meta=schedule(fab,1048576,'plain','dense',{})
    assert flows==build(fab,1048576,'dense')
    flows,meta=schedule(fab,1048576,'pad','spoke',{})
    certify(flows,32,1048576)
    assert meta['conflicts']>=0


def test_simai_probe_and_full(tmp_path):
    from src.portfolios import profile,evaluate
    result=profile(tmp_path/'pair',65536,25,'opposite','wheel')
    assert result['size']==65536 and result['qps']==16
    fab=fabric(32,'mixed',21)
    r=evaluate(tmp_path/'full',fab,1048576,21,'pad','spoke',{})
    assert r['span_us']>=r['bound_us']
    assert r['bytes']==62*1048576 and r['checked']>0

def test_parity_and_nearest_neighbor_are_permutations():
    from src.portfolios import layouts,conflicts,topology
    for n in (32,64,128,256,512):
        for c in [n//16,n//8,n//4]:
            fab=topology(n,c,25,189)
            d=layouts(fab,189)
            assert d['kitor'][0]==0
            assert all(sorted(v)==list(range(n//4)) for v in d.values())
            if c<=n//8:
                assert not any(conflicts(fab,d['parity']))
                assert not any(conflicts(fab,d['best']))


def test_rotating_profiles_keeps_local_lanes_and_exposes_no_more_conflicts():
    from src.portfolios import lanes,topology,schedule
    from src.hetero import build
    fab=topology(128,32,25,187)
    a=lanes(fab,187,'best')
    b=lanes(fab,187,'rotate')
    slow=dict(fab.slow_links)
    for x,y in zip(a,b):
        assert [slow[i] for i in x]==[slow[i] for i in y]
    assert len({tuple(r) for r in b})==4
    flows,stats=schedule(fab,4194304,'rotate','dense',{},seed=187)
    assert any(f.src//4!=f.dst//4 for f in flows)
    assert all(f.src//4==f.dst//4 or f.src%4==f.dst%4 for f in flows)
    assert sum(f.size for f in flows)==2*127*4194304
    assert stats['peak_mixed']<4

def test_prior_pruning_and_static_choice():
    from src.portfolios import choose,allocation
    rates=(100,25,100,25)
    assert allocation(1024,rates,'fast_dense')==[[(0,512),(2,512)]]*4
    assert allocation(1024,rates,'equal')==[[(i,256) for i in range(4)]]*4
    costs={1:{'fast':(17,4),'dense':(19,16)},2:{'fast':(26,4),'dense':(18,16)}}
    assert choose(costs,[1,2],'global')=={1:'dense',2:'dense'}

def test_auto_selects_by_physical_uplinks_only():
    from src.portfolios import topology,lanes,wire_cost
    for c in (0,4,16,24,32):
        fab=topology(128,c,25,190)
        for m in ('dense','fast_dense'):
            opts=[lanes(fab,190,k,m) for k in ('best','rotate')]
            chosen=lanes(fab,190,'auto',m)
            assert chosen==min(opts,key=lambda x:wire_cost(fab,x,m))
            if c<=16:assert chosen==opts[0]
            for what in ('sample','random','lane_only'):
                assert len(lanes(fab,190,what,m))==4
