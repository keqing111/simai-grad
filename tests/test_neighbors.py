"""Additional paper controls are retrospective and kept separate."""
import pytest
from itertools import product
import pandas as pd


def test_protocol_reuses_primary_without_changing_the_base_plan():
    from src.design import plan,neighbors
    assert 'neighbors' not in plan
    assert neighbors.specs==plan['primary'].specs
    assert neighbors.seeds==plan['primary'].seeds
    assert set(plan['primary'].policies)&set(neighbors.policies)=={'rescap','joint+social'}
    assert len(neighbors.policies)==12
    assert {'bwrh','bwrhf','bwrh_ack','joint+bwrhf','joint+bwrh_ack','rescap_ack','joint+social_ack'}<=set(neighbors.policies)


def test_retrospective_control_effects_include_privileged_and_equal_information():
    from src.design import neighbors
    from src.evaluate import effect_table
    data=pd.DataFrame([dict(case=0,seed=i,input_sha=str(i),bytes=150,n=10,policy=p,
                            mean_us=7,p95_us=9,p99_us=10)
                       for i,p in product([7,8],neighbors.policies)])
    rows=effect_table(data)
    got={(x['baseline'],x['new']) for x in rows}
    for pref,target in [('', 'rescap'),('joint+', 'joint+social')]:
        for name in ('bwrh','bwrhf'):
            for kind in ('','_ack'):
                assert (pref+name+kind,target) in got
        assert (target+'_ack',target) in got


def test_paper_example_and_workload_rescaling():
    from src.neighbors import weight
    y=[(8,{0:10**10}),(16,{0:10**10,1:5*10**9}),(4,{1:5*10**9})]
    assert weight(8*10**9,y)=={'bwrh':36e9,'bwrhf':55.5e9}
    assert weight(100,[(100,{1:50}),(50,{1:50})])=={'bwrh':24,'bwrhf':36}
    for bad in [[],[(0,{})],[(100,{1:-5})],[(100,{1:1}),(100,{1:2})]]:
        with pytest.raises(ValueError):weight(8,bad)
