import pandas as pd
import pytest
from src.portfolios import topology
from src.study import digest


def example():
    rows=[]
    for seed in [1,2,3]:
        for policy,span in [('plain',600.),('best',540.),('auto',528.)]:
            topo=topology(128,16,25,seed)
            params=dict(ranks=128,payload=4194304,count=16,rate=25,seed=seed,mapping=policy,
                        rule='fast_dense',service_ns=0,topology_sha=digest(topo.topology()),
                        conflicts=0,bad_stages=0,peak_mixed=0,exposed_bytes=0,
                        n_whole=0,n_split=0,n_dense=0,n_fast=0,n_spoke=0,n_wheel=0,
                        n_equal=0,n_fast_dense=1280,qps=4352,checked=3840,bytes=1065353216,
                        cross_bytes=260046848,bound_us=468.,span_us=span,pfc=0,
                        input_sha=digest(policy),fct_sha=digest(str(span)),binary=digest('binary'))
            rows.append(params)
    return pd.DataFrame(rows)


def test_detect_missing_permutations_and_wrong_accounting():
    from src.layout_audit import verify,keys
    d=example()
    tasks=list(d[keys].itertuples(index=False,name=None))
    verify(d,tasks)
    for field in ('seed','topology_sha','qps','checked','bytes','cross_bytes','span_us','n_fast_dense','binary'):
        corrupt=d.copy()
        corrupt.loc[0,field]='f'*64 if d[field].dtype=='object' else 4
        with pytest.raises(ValueError):verify(corrupt,tasks)
    with pytest.raises(ValueError):verify(d.iloc[:-1],tasks)
    with pytest.raises(ValueError):verify(pd.concat([d,d.iloc[:1]]),tasks)


def test_paired_drops_vs_unchanged():
    from src.layout_audit import contrast
    d=example()
    r=contrast(d,'plain','best','fast_dense','fast_dense')
    assert r['n']==r['wins']==3
    assert r['gain']==pytest.approx(10.) and r['hi']==r['lo']
    r=contrast(d,'auto','best','fast_dense','fast_dense')
    assert r['gain']<0 and r['wins']==0
    d.loc[d.mapping=='auto','span_us']=540.
    r=contrast(d,'auto','best','fast_dense','fast_dense')
    assert r['ties']==3 and r['gain']==0
    with pytest.raises(ValueError):contrast(d.iloc[1:],'plain','best','fast_dense','fast_dense')
