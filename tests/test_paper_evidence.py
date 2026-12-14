from fractions import Fraction
from itertools import combinations,product
import numpy as np
import pytest

from src import rack_risk as risk, interference as kv, expert_trace as trace


@pytest.mark.parametrize('n,k',[(4,1),(4,2),(4,3),(4,4),(8,2),(8,4),(8,6)])
def test_exact_per_dimension_probability(n,k):
    hits = trials = 0
    for subset in combinations(range(n),k):
        for colors in product(range(2),repeat=k):
            s = dict(zip(subset,colors))
            hits += int(any(i in s and i+1 in s and s[i]!=s[i+1] for i in range(0,n,2)))
            trials += 1
    assert risk.risk(n,k,Fraction(1,2))==Fraction(hits,trials)
    assert risk.risk(n,k,1)==0


def test_path_overlap_and_counterfactual():
    assert len(kv.ITEMS)==111
    for key in kv.ITEMS[3:]:
        old,new = kv.plan(*key)
        shared = (old.src==new.src)+(old.dst==new.dst)+2*(old.path==new.path)
        assert shared==dict(disjoint=0,tx=1,rx=1,pair=2,triple=3,all=4)[key[-1]]
        assert old==kv.plan(key[0],0,0,'solo')[0]
        assert old.size>new.start_ns*12.5


def test_trace_task_preservation():
    d = trace.tables()
    assert d['history'].shape==(6,128)
    assert (d['sizes']>=8192).all()
    assert (d['history'].sum(1)==194446*8).all()
    assert (d['current'].sum(-1)==512).all()
    assert d['current'].max()<=64
    for name,l,s in trace.ITEMS:
        demand = trace.demand(name,l,s)
        assert demand.hosts==128 and demand.tokens==64
        assert np.array_equal(np.sort(demand.current,axis=1),
                              np.sort(d['current'][trace.SEEDS.index(s),trace.LAYERS.index(l)],axis=1))


def test_trace_policy_information():
    options = trace.choices('identity',0,20301)
    for m,(_,x,meta) in options.items():
        assert meta['peak']<=meta['cap'] and meta['arrival']>=meta['optimum']
        assert meta['bytes_total']==x.sum()*2*4096
        assert meta['index']==trace.INDEX[m]
        if m not in ('cpu','always') and not meta['active']:
            assert np.array_equal(x,options['cpu'][1])
