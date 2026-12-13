import pandas as pd
import pytest
from dataclasses import asdict,replace
from src.cache_ties import restrict,check_subset,paired,T,CELLS,FIRST,FREE,TIED,trial_id
from src.lab import Flow,Offer,render


def test_keep_all_minima_in_order_without_touching_time():
    topo=T.specs[0].fabric()
    f=Flow(10,0,33,1500,offers=(Offer(33,1500),Offer(36,1250),Offer(35,1250),Offer(34,1500)))
    r=restrict(f)
    assert r==replace(f,dst=36,size=1250,offers=f.offers[1:3])
    before=render(topo,[f]).splitlines()
    after=render(topo,[r]).splitlines()
    assert check_subset(before,after)==1
    for bad in (f,replace(r,offers=r.offers[:1]),replace(r,start_ns=20),
                replace(r,dst=35,offers=r.offers[::-1])):
        with pytest.raises(ValueError):
            check_subset(before,render(topo,[bad]).splitlines())
    with pytest.raises(ValueError):
        restrict(replace(f,offers=(Offer(33,1500,1),)))


def test_pair_on_underlying_offers_and_require_same_minimum():
    old=[]
    more=[]
    for i,s in CELLS:
        row=dict(case=i,seed=s,**asdict(T.specs[i]),min_bytes=15000,
                 uncached_bytes=18000,differing=400,bytes=15000,input_sha='a'*64)
        old.extend(dict(row,policy=p) for p in (FIRST,FREE))
        more.append(dict(row,policy=FREE,trial=trial_id(i,s),input_sha='b'*64,
                         parent_sha='a'*64,run_sha='c'*64,qp_sha='d'*64,pfc_sha='e'*64,
                         min_tied=1900,moved=21))
    a,b=pd.DataFrame(old),pd.DataFrame(more)
    result=paired(a,b)
    assert set(result.policy)=={FIRST,TIED,FREE} and set(result.input_sha)=={'a'*64}
    assert set(b.input_sha)=={'b'*64}
    for bad in (b.iloc[1:],b.assign(parent_sha='f'*64),b.assign(bytes=15001),b.assign(min_tied=10)):
        with pytest.raises(ValueError):
            paired(a,bad)
    with pytest.raises(ValueError):
        paired(a.assign(bytes=16000),b)
