from dataclasses import replace
from collections import Counter
import pytest
from src import collective_next as ar,collective_next_holdout as ho


def test_time_direction_and_nonclairvoyance():
    saw = False
    for seed in ar.SEEDS:
        past,recent,bg = ar.snapshots('steady',seed)
        assert past==recent and all(x.path==p for x,(_,p) in zip(bg,recent))
        old,r,real = ar.snapshots('volatile',seed)
        surprise,s,actual = ar.snapshots('surprise',seed)
        assert r==s==surprise and real==actual==bg
        assert ar.choose('guard',surprise,s)=='order50'
        assert ar.choose('guard',old,r)==('equal' if old!=r else 'order50')
        saw |= old!=surprise
    assert saw


def test_planned_references_before_measurement():
    rows,runs = ar.matrix()
    assert (len(rows),len(runs))==(384,206)
    keys = {'-'.join(map(str,t)) for t in runs}
    for r in rows:
        assert r['reference'] in keys
        assert r['reference'].endswith('-'+r['action'])
    for action in ('guard','route_guard'):
        assert all(r['action']=='equal' for r in rows if r['method']==action and r['previous_changes'])


def test_pressure_plan_only_uses_observed_labels():
    _,train,_ = ar.plan('surprise',18701,'order50')
    _,same,_ = ar.plan('volatile',18701,'order50')
    _,alt,_ = ar.plan('steady',18701,'order50')
    assert same==train and train!=alt
    assert len(train)==5632 and sum(f.size for f in train)==2*ar.SIZE*127


@pytest.mark.parametrize('count',[1,2,4])
def test_fixed_background_volume(count):
    _,flows = ho.inputs(count,18801)
    assert len(set(f.src for f in flows))==16*count
    assert all((f.src%8>=4 and f.dst%8>=4) and replace(f,src=f.dst,dst=f.src) in flows
               for f in flows)
    assert list(Counter(f.src//8 for f in flows).values())==[count]*16
    assert sum(f.size for f in flows)==16*16*1024*1024
    assert [len(d) for d in ho.grid()]==[120,104]


def test_mixed_nested_errors_and_rates():
    from src import collective_mixed as m
    for seed in m.SEEDS:
        obs,bg = m.inputs(seed,0)
        assert len(bg)==38 and len(obs)==16
        assert sorted(Counter(f.src//8 for f in bg).values())==sorted(m.COUNTS*2)
        previous = set()
        for e in m.ERRORS:
            changed,actual = m.inputs(seed,e)
            mismatches = {u for u in obs if obs[u]!=changed[u]}
            assert bg==actual and previous<=mismatches and len(mismatches)==2*e
            assert all(changed[u][1]==obs[u][1] for u in obs)
            previous = mismatches
    assert m.rates(0,1,{0:(2,1),1:(2,4)})==(100,100,50,100)
    assert m.rates(0,1,{0:(0,2),1:(1,1)})==(67,80,100,100)
    assert len(m.grid())==104


def test_uniform_weights_equivalent_to_local():
    from src import collective_mixed as m
    obs,_ = m.inputs(18901,0)
    two = {r:(p,2) for r,(p,n) in obs.items()}
    assert m.controller(18901,two,'joint')==m.controller(18901,two,'order67')


def test_scales_and_identical_actions():
    from src import collective_scale as s
    events,jobs = s.grid()
    assert (len(events),len(jobs))==(72,60)
    for seed in s.SEEDS:
        real = s.inputs(seed,48)[1]
        for n in s.BUSY:
            assert s.inputs(seed,n)[1]==real[:2*n]
    for row in events:
        assert (row['seed'],row['scene'],row['action']) in jobs
    for n in s.BUSY:
        bg,ar,meta = s.plan(s.SEEDS[0],n,'best')
        assert len(bg)==2*n and len(ar)==13312 and sum(f.size for f in ar)==2*255*s.SIZE
        assert max(x.step for x in ar)==15
        if n<=32:
            assert meta['conflicts']==0
    assert s.plan(s.SEEDS[0],32,'parity')==s.plan(s.SEEDS[0],32,'best')
