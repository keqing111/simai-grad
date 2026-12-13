import pytest
import pandas as pd
from src.shards import choose, net_for, wire_cost, RULE
from src.shards_holdout import design, contrasts, PAIRS
from src.layout_swap import unit_stride


@pytest.mark.parametrize('width', [4, 8])
def test_unit_matches_explicit_rotation_and_fallback(width):
    for leaves, seed in [(8, 215), (32, 8601), (32, 8611)]:
        fab = net_for(leaves, width, leaves, seed)
        shared = choose(fab, seed, 'best')[0]
        base = shared[0]
        slow = dict(fab.slow_links)
        bins = {key:[x for x in base if slow[x]==key] for key in set(slow.values())}
        def rotated(x, j):
            values = bins[slow[x]]
            return values[(values.index(x)+j)%len(values)]
        candidate = [[rotated(x, j) for x in base] for j in range(width)]
        if width==4:
            assert candidate==unit_stride(fab, base)
        orders, scores = choose(fab, seed, 'unit')
        assert scores==[wire_cost(fab, o, RULE) for o in [shared, candidate]]
        assert orders==(candidate if scores[1]<scores[0] else shared)


def test_pairs_are_independent_and_matched():
    tasks = design()
    assert len(tasks)==len(set(tasks))==84
    assert {t[3] for t in tasks}==set(range(9101,9113))
    d = pd.DataFrame([dict(count=k, seed=s, mapping=m, topology_sha=str((k,s)),
                           rule=RULE, bytes=100, input_sha=m, qps=10,
                           span_us=90. if m=='auto' else 100., bound_us=20.)
                      for _,_,k,s,m in tasks])
    fx = contrasts(d)
    assert list(zip(fx['count'],fx.base,fx.target))==list(PAIRS)
    assert (fx.n==12).all() and (fx[fx.target=='auto'].wins==12).all()
    with pytest.raises(ValueError, match='unpaired'):
        contrasts(d.iloc[1:])


def test_pressure_counts_directions_and_shares_a_sixth_exactly():
    from dataclasses import replace
    from src.shards_rounds import peaks
    f=replace(net_for(4,4,4,123),slow_links=((0,0),(1,0),(2,1),(3,1)))
    assert list(peaks(f,[list(range(4))]*4))==[(0,0,8),(16,4,12)]
    with pytest.raises(ValueError):
        list(peaks(net_for(4,4,2,123),[list(range(4))]*4))


def test_round_accounting_rejects_traffic_and_clock_changes():
    from src.shards_rounds import geometry, verify, SIZE
    from src.shards import RULE
    f=net_for(128,8,128,9101)
    cost=min(choose(f,9101,'auto')[1])
    d=pd.DataFrame([dict(mapping='auto', seed=9101, span_us=100., qps=50000, cost=cost, rule=RULE)])
    _,_,pressure=geometry(next(d.itertuples()))
    rows=pd.DataFrame([dict(seed=9101,mapping='auto',step=i,qps=5000,
                 bytes_per_sender=SIZE>>(i+1), mixed=m, max_mixed=n, peak_sixths=p,
                 reduce_ns=4000, gather_ns=6000) for i,(m,n,p) in enumerate(pressure)])
    verify(d,rows)
    for field in ['gather_ns','qps','max_mixed','peak_sixths']:
        with pytest.raises(ValueError):
            verify(d,rows.assign(**{field:rows[field]+1}))
    with pytest.raises(ValueError):
        verify(d,rows.iloc[:-1])
