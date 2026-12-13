import pandas as pd
import pytest


def paired():
    return pd.DataFrame([dict(n=100,input_sha=str(s),seed=s,case=0,bytes=b,
            mean_us=x,p95_us=x*2,p99_us=x*3,mean_total_us=total,p95_total_us=total*2,
            policy=k,link_load=.4,differing=8)
         for s in (2,4,6) for k,b,x,total in [('netkv+social',100,70,100),
            ('joint+social',120,60,130),('netkv+ark',110,80,130),('rack+social',130,90,140),
            ('rescap',120,70,150),('count',120,65,131),('ark_rand',120,100,200)]])


def test_effective_bytes_change_sign_of_the_proxy():
    from src.tracebook import cache_effect
    d=paired()
    line=cache_effect(d)
    assert line['network']==pytest.approx(100/7)
    assert line['proxy']==pytest.approx(-30.)
    assert line['bytes']==pytest.approx(-20.)
    assert line['different']==8.
    d.loc[1,'input_sha']='corrupt'
    with pytest.raises(ValueError):cache_effect(d)


def test_natural_trace_label_preserves_time_and_load():
    from src.tracebook import trace_line
    d=paired()
    d=d[d.policy.isin(['rescap','ark_rand','rack+social','joint+social','count'])].copy()
    d['shape']='conversation'
    d['jitter']=True
    with pytest.raises(ValueError):trace_line(d)
    d['bytes']=120
    a=trace_line(d)
    assert '对话' in a[0] and '打散' in a[0]
    assert '0.400' in a and '30.0%' in a and '−7.7%' in a


def test_trace_occupancy_uses_per_request_counts_not_mean_of_window_ratios():
    from src.tracebook import occupied
    df=pd.DataFrame(dict(policy=['rack+social','rack+social','joint+social','joint+social'],
                         n=[5,10,5,10],collision=[.2,.4,.4,.1]))
    assert occupied(df)=='5 / 3'
    with pytest.raises(ValueError):occupied(df.iloc[:-1])
    df.loc[0,'collision']=.05
    with pytest.raises(ValueError):occupied(df)
