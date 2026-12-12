from dataclasses import replace
import numpy as np
import pytest


def test_unmodified_paper_rate_with_extended_candidates():
    from src.fabric import Spec, demands
    from src.study import ark_traffic
    s=Spec(hosts=16,n=1000,scale=1,choices=4,qps=25)
    actual=demands(s,17)
    old=ark_traffic(17,25)
    assert all(replace(x,offers=())==y for x,y in zip(actual,old))
    assert all(len(x.offers)==4 and len({a.dst for a in x.offers})==4 and
               all(8<=a.dst<16 and a.size==x.size for a in x.offers) for x in actual)


def test_nominal_load_and_first_candidate_stay_constant():
    from src.fabric import Spec, demands, offered
    s=Spec(hosts=128,n=15000,scale=256,load=.6,choices=1)
    d=demands(s,21)
    assert .56 < offered(s,d) <.64
    more=demands(replace(s,choices=4),21)
    assert all(x==replace(y,offers=y.offers[:1]) for x,y in zip(d,more))
    assert all(0<=x.src<64<=x.dst<128 for x in d)
    assert len(set(x.src for x in d))==64
    assert len(set(x.dst for x in d))==64
    assert sum(x.size for x in d)==sum(x.size for x in more)


def test_hotspot_and_synchronous_shapes():
    from src.fabric import Spec, demands
    s=Spec(hosts=64,n=2000,scale=256,load=.5,choices=2,shape='hot')
    d=demands(s,36)
    assert .56<np.mean([x.dst<40 for x in d])<.68
    assert .56<np.mean([x.offers[1].dst<40 for x in d])<.68
    b=demands(replace(s,shape='burst',burst=16),36)
    assert len({x.start_ns for x in b})==125
    assert len({x.start_ns for x in b[:16]})==1
    assert all(x.size==y.size for x,y in zip(d,b))


def test_preserve_and_dequantize_trace_input():
    from src.fabric import Spec, demands
    s=Spec(hosts=64,n=5,scale=1,shape='conversation',load=0)
    obs=[(0,128),(0,513),(3000,500),(3000,415),(6000,2222)]
    a=demands(s,33,trace=obs)
    assert [x.start_ns for x in a]==[0,0,3000000000,3000000000,6000000000]
    assert [x.size for x in a]==[y*131072 for _,y in obs]
    b=demands(replace(s,jitter=True),33,trace=obs)
    assert [x.size for x in a]==[x.size for x in b]
    assert len({x.start_ns for x in b})==5
    assert all(0<=y.start_ns-x.start_ns<3e9 for x,y in zip(a,b))


def test_scenario_reports_no_hidden_bytes_or_cross_trial_reuse(tmp_path):
    from src.fabric import Spec, run_one
    s=Spec(hosts=32,n=33,scale=256,load=.5,choices=2)
    a=run_one(tmp_path/'x',s,11,'count',audit=True)
    b=run_one(tmp_path/'y',s,11,'joint+count',audit=True)
    assert a['input_sha']==b['input_sha'] and a['bytes']==b['bytes']
    assert a['moved']==0 and a['mean_us']>0
    assert 0<=b['moved']<=33 and 0<=a['collision']<=1
    assert a['mean_total_us']==a['mean_us']
    assert a['schedule_p95_ns']>0
    with pytest.raises(ValueError):run_one(tmp_path/'x',s,12,'count',audit=True)
