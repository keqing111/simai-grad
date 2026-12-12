import pytest
import pandas as pd


def test_first_strict_difference_in_second_half_of_each_quarter():
    from src.step import select
    # Travel order is known and scores are measured at the decision, no FCT inputs.
    examples=[(k,10000,7000 if k in (0,2,3,7,9,10) else 10000) for k in range(16)]
    a=select(examples)
    assert [x['id'] for x in a]==[2,7,10,15]
    assert [x['strict'] for x in a]==[1,1,1,0]
    assert [x['window'] for x in a]==list(range(4))
    changed=list(examples)
    changed[3]=(3,10000,0)
    assert select(changed)[0]==a[0]
    with pytest.raises(ValueError):select(examples[-11:])


def test_joint_prediction_allows_own_fct_regression():
    from src.step import measure
    prior=dict(id=0,dst=7,path=0,ready_ns=0,finish_ns=8000)
    old=dict(id=1,dst=8,path=1,ready_ns=0,finish_ns=11000)
    last=dict(id=2,dst=9,path=0,ready_ns=10000,finish_ns=12000)
    x=measure([prior,old,last])
    assert x['old_us']==1. and x['own_us']==2. and x['total_us']==3.
    assert x['alive']==1 and x['destination']==9
    y=measure([prior,{**old,'finish_ns':10500},{**last,'finish_ns':12100}])
    assert y['own_us']>x['own_us'] and y['total_us']<x['total_us']


def test_empirical_pair_check_preserves_causes_and_allows_later_finish():
    from src.step import compare
    def row(i,done):
        return dict(id=i,src=i,dst=8+i,bytes=8192,path=0,port=400+i,ready_ns=i*1000,
                    launch_ns=i*1000,finish_ns=done,up_n=0,down_n=0,tx_n=0,rx_n=0)
    a=[row(0,750),row(1,2700),row(2,3200)]
    b=[row(0,750),row(1,3100),{**row(2,2700),'port':345,'path':1}]
    compare(a,b)
    bad=[{**r} for r in b]
    bad[1]['path']=1
    with pytest.raises(ValueError):compare(a,bad)
    bad=[{**r} for r in b]
    bad[0]['finish_ns']=700
    with pytest.raises(ValueError):compare(a,bad)


def test_effects_sign_and_pairing():
    from src.step import deltas
    a=dict(case=0,seed=42,input_sha='X',n=25,history='count',window=2,strict=1,alive=2,
           policy='base-count',own_us=500.,old_us=1200.,total_us=1700.,forecast_us=200.,
           destination=1,route=2)
    b={**a,'policy':'step-count','own_us':450.,'old_us':1260.,'total_us':1710.,'forecast_us':175.,'route':1}
    d,=deltas(pd.DataFrame([a,b]))
    assert d['own_saved_us']==50 and d['old_saved_us']==-60 and d['total_saved_us']==-10
    assert d['forecast_saved_us']==25 and d['receiver_changed']==0 and d['route_changed']==1
    for bad in [[a],[a,{**b,'input_sha':'Y'}],[a,a]]:
        with pytest.raises(ValueError):deltas(pd.DataFrame(bad))
