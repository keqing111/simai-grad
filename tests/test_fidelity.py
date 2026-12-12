from dataclasses import replace
import numpy as np
import pandas as pd
import pytest


def test_compressed_controls_change_only_time_and_bytes():
    from src.design import plan
    from src.fidelity import equal_streams
    from src.fabric import demands
    for large,small in [('unscaled16','match16'),('unscaled64','match64'),('largefull','match1024')]:
        a,b=plan[large],plan[small]
        assert replace(a,specs=(replace(a.specs[0],scale=128),))==b
        left,right=[demands(z.specs[0],a.seeds[0]) for z in (a,b)]
        assert equal_streams(left,right)==1000
        right[1]=replace(right[1],start_ns=right[1].start_ns+2)
        with pytest.raises(ValueError):equal_streams(left,right)


def test_matched_difference_of_gains_uses_identical_resamples():
    from src.fidelity import gap
    ref=pd.DataFrame([dict(case=0,n=100,seed=i,policy=k,mean_us=q,bytes=i*128,input_sha=str(i))
            for i in range(1,5) for k,q in [('old',100*i),('new',70*i)]])
    alt=ref.copy()
    alt['mean_us']/=128.
    alt['bytes']//=128
    alt.loc[alt.policy=='new','mean_us']*=8/7
    r=gap(ref,alt,('old','new'))
    assert np.allclose([r[k] for k in ['full','compressed','change','ci95_low','ci95_high']],[30,20,-10,-10,-10])
    assert r['sign_flips']==0
    one=gap(ref.iloc[:2],alt.iloc[:2],('old','new'))
    assert one['pairs']==1 and np.isnan(one['ci95_low']) and np.isnan(one['ci95_high'])
    alt.loc[alt.seed==4,'seed']=5
    with pytest.raises(ValueError):gap(ref,alt,('old','new'))
    alt.loc[alt.seed==5,'seed']=4
    alt['bytes']+=1
    with pytest.raises(ValueError):gap(ref,alt,('old','new'))
