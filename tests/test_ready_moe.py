"""Independent constraints for compressed MoE routing."""
from dataclasses import replace
from collections import Counter
import numpy as np
import pytest
from src import ready_moe as m
from src.ready_moe_control import control,check_control


@pytest.mark.parametrize('n,case',[(128,'mixed'),(128,'shift'),(128,'partial'),
                                   (256,'transition'),(256,'uniform')])
def test_server_can_reconstruct_routes_and_bound(n,case):
    d = m.demand(n,case,20301)
    pairs = m.place(d.history,'hot',3*n//32)
    base = m.quotas(d.current,pairs,'cpu')
    base_tasks = m.assign(d,pairs,base).sum(axis=0)
    bounds = []
    for index in (7,9,16):
        message = m.pack(d,pairs,index)
        assert len(message)==index*n*n//16
        decoded = m.unpack(d.history,pairs,index,message)
        assert len(decoded.columns)=={7:3*n//16,9:5*n//16,16:n}[index]
        assert m.allocate(decoded,pairs,False)[1]==base
        bound,q = m.allocate(decoded,pairs,True)
        bounds.append(bound)
        assert all(base_tasks[i]<=bound for p in pairs for i in p)
        physical = m.assign(d,pairs,q)
        assert physical.sum(axis=0).max()<=base_tasks.max()
        target = np.stack([physical[:,j:j+8].sum(axis=1) for j in range(0,n,8)],axis=1)
        target[np.arange(n),np.arange(n)//8]=0
        assert np.array_equal(m.remote(decoded,pairs,q,d.sources),target)
        if bound==base_tasks.max():
            assert q==m.quotas(d.current,pairs,'net')
    assert bounds==sorted(bounds)
    assert bounds[-1]==base_tasks.max()


def test_unobserved_transfer_within_rack_does_not_leak():
    d = m.demand(128,'mixed',20302)
    pairs = m.place(d.history,'hot',12)
    hidden = set(range(128))-set(m.columns(d.history,pairs,9))
    x = d.current.copy()
    a,b = next((a,b) for a in hidden for b in hidden if a//8==b//8 and a!=b and x[0,a])
    x[0,a] -= 1
    x[0,b] += 1
    alt = replace(d,current=x)
    assert m.pack(d,pairs,9)==m.pack(alt,pairs,9)
    assert m.pack(d,pairs,16)!=m.pack(alt,pairs,16)


def test_lost_counter_and_overflow():
    d = m.demand(128,'uniform',20305)
    pairs = m.place(d.history,'hot',12)
    with pytest.raises(ValueError):
        m.unpack(d.history,pairs,7,m.pack(d,pairs,7)[:-1])
    x = d.current.copy()
    x[0,0] = 256
    with pytest.raises(ValueError):
        m.pack(replace(d,current=x),pairs,9)


def test_probe_allocation_can_be_tighter():
    opts = m.policies(128,'mixed',20301)
    assert opts['thin'][1]['witness']<opts['probe'][1]['witness']==opts['cpu'][1]['peak']
    assert opts['probe'][1]['quota_sha']==opts['full'][1]['quota_sha']


def test_integer_threshold_does_not_read_completion_times():
    assert m.activate(np.array([[100,90]]),np.array([[98,92]]))
    assert not m.activate(np.array([[100,90]]),np.array([[99,91]]))
    assert not m.activate(np.array([[100,90]]),np.array([[98,94]]))


def test_relay_inverse_and_barrier():
    x = m.policies(128,'mixed',20304)['probe'][2]
    flows = m.schedule(128,20304,x)
    fwd,ret = flows[:len(flows)//2],flows[len(flows)//2:]
    assert all(f.job==0 and f.step==0 and f.src%8==f.dst%8 for f in fwd)
    assert all(f.job==0 and f.step==1 for f in ret)
    assert Counter((f.src,f.dst,f.size) for f in fwd)==Counter((f.dst,f.src,f.size) for f in ret)


def test_control_complete_and_balanced():
    flows = control(128,20301,9)
    check_control(128,9,flows)
    assert all(f.size==72 for f in flows)
    with pytest.raises(ValueError):
        check_control(128,9,flows[:-1])
    with pytest.raises(ValueError):
        check_control(128,9,flows+[flows[0]])


@pytest.mark.parametrize('n,case',[(128,'mixed'),(256,'uniform')])
def test_peak_certificate_is_tight(n,case):
    from src.ready_moe_limits import extremal
    d = m.demand(n,case,20302)
    pairs = m.place(d.history,'hot',3*n//32)
    for idx in (7,9,16):
        raw = m.pack(d,pairs,idx)
        info = m.unpack(d.history,pairs,idx,raw)
        alt = replace(d,current=extremal(info))
        assert m.pack(alt,pairs,idx)==raw
        cap,q = m.allocate(info,pairs,False)
        assert m.assign(alt,pairs,q).sum(axis=0).max()==cap
