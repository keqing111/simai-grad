from src.shards import net_for, choose, compile_orders, SIZE
from src.lab import render
from src.study import digest
import pytest
import pandas as pd


def example():
    data=[]
    for mode in ('best','auto','one','eight'):
        fabric=net_for(32,4,32,911)
        orders,s=choose(fabric,911,mode)
        f=compile_orders(fabric,SIZE,orders)
        d=digest(render(fabric,f))
        data.append(dict(leaves=32,width=4,count=32,seed=911,mapping=mode,ranks=128,rule='fast_dense',
                         payload=SIZE,topology_sha=digest(fabric.topology()),input_sha=d,
                         fct_sha='f'*64,candidates=len(s),distinct=len(set(s)),
                         switched=int(min(s)<s[0]),cost=min(s),base_cost=s[0],qps=len(f),
                         checked=len(f)-512,bytes=2*127*SIZE,binary='b'*64,bound_us=490.,span_us=646.,pfc=0))
    return pd.DataFrame(data)


def test_identical_category_traffic_and_scores():
    from src.shards_audit import review
    data=example()
    tasks=[(32,4,32,911,m) for m in data.mapping]
    review(data,tasks)
    for k in ('qps','cost','switched','checked','distinct','span_us','count'):
        bad=data.copy()
        bad.loc[0,k]=-1
        with pytest.raises(ValueError):review(bad,tasks)
    with pytest.raises(ValueError):review(data.iloc[1:],tasks)
    with pytest.raises(ValueError):review(data.iloc[[0,0,2,3]],tasks)
