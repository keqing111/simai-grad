import numpy as np
import pandas as pd
import pytest


def demo():
    return pd.DataFrame([dict(seed=i,policy=p,case=0,n=100,input_sha=str(i),bytes=2048,
                              mean_us=m,p95_us=1.2*m)
                         for i,(a,b) in enumerate([(100,90),(100,80),(800,400)])
                         for p,m in [('a',a),('b',b)]])


def test_pairing_ratio_of_means_and_reproducibility():
    from src.evaluate import contrast
    x=demo()
    a=contrast(x,'a','b')
    assert a['gain_pct']==pytest.approx(43.)
    assert a['baseline_value']==pytest.approx(1000/3)
    assert a['new_value']==190
    assert a['pairs']==3 and a['wins']==3
    assert a['ci95_low']>=9.999 and a['ci95_high']<=50.001
    assert a['ci975_low']<=a['ci95_low']<=a['gain_pct']<=a['ci95_high']<=a['ci975_high']
    assert contrast(x.sample(frac=1,random_state=17),'a','b')==a


def test_bootstrap_resamples_whole_seed_pairs():
    from src.evaluate import contrast
    x=demo()
    x.loc[x.policy=='b','mean_us']=np.array([50,50,400])
    a=contrast(x,'a','b')
    assert a['gain_pct']==a['ci95_low']==a['ci95_high']==50
    y=x.query('seed==0')
    assert np.isnan(contrast(y,'a','b')['ci95_low'])
    b=contrast(x,'b','a')
    assert b['gain_pct']==pytest.approx(-100.) and b['wins']==0


def test_no_quietly_missing_or_mismatched_input(tmp_path):
    from src.evaluate import contrast, validate
    from src.design import group, Spec
    x=demo()
    for bad in [x.iloc[:-1],pd.concat([x,x.iloc[:1]])]:
        with pytest.raises(ValueError):contrast(bad,'a','b')
    y=x.copy()
    y.loc[1,'input_sha']='bad'
    with pytest.raises(ValueError):contrast(y,'a','b')
    y=x.copy()
    y.loc[1,'bytes']=300
    with pytest.raises(ValueError):contrast(y,'a','b')
    assert contrast(y,'a','b',allow_heterogeneous=True)['gain_pct']==pytest.approx(43.)
    g=group([Spec(n=100)],range(3),'a b')
    with pytest.raises(ValueError):validate(x,g)


def test_seed_dependency_and_load_alignment():
    from src.evaluate import contrast
    x=demo()
    x.loc[1,'case']=1
    with pytest.raises(ValueError):contrast(x,'a','b')


def test_flow_level_audit_and_tampering(tmp_path):
    from src.evaluate import check_run
    from src.fabric import Spec,run_one
    spec=Spec(n=24,scale=256,choices=4)
    a=run_one(tmp_path,spec,71,'joint+social')
    n=check_run(tmp_path,a,paths=True)
    assert n['requests']==24 and n['network_bytes']==a['bytes']
    for key in ('link_load','moved','collision','active_sources','active_decoders','mean_control_ns',
                'mean_total_us','p95_total_us','schedule_p50_ns','schedule_p95_ns','schedule_mean_ns'):
        with pytest.raises(ValueError,match=key):
            check_run(tmp_path,{**a,key:a[key]+1},paths=True)
    timer=tmp_path/'schedule_ns.txt'
    original=timer.read_bytes()
    timer.write_bytes(original+b'1\n')
    with pytest.raises(ValueError,match='schedule_ns.txt'):check_run(tmp_path,a,paths=True)
    timer.write_bytes(original)
    p=tmp_path/'pfc.txt'
    with p.open('a') as f:f.write('1 2 3 4\n')
    with pytest.raises(ValueError):check_run(tmp_path,a,paths=True)


def test_different_prefix_availability_compares_time_and_bytes():
    from src.evaluate import effect_table
    df=demo().replace({'a':'netkv+social','b':'joint+social'})
    df['mean_total_us']=df['mean_us']+1
    df['p95_total_us']=df['p95_us']+2
    df['p99_us']=df['p95_us']*1.2
    df.loc[df.policy=='joint+social','bytes']=1024
    m=effect_table(df,allow_heterogeneous=True)
    assert {'mean_us','p95_us','p99_us','mean_total_us','p95_total_us','bytes'}=={v['metric'] for v in m}
    assert next(v for v in m if v['metric']=='bytes')['gain_pct']==50


def test_control_launch_times_rebuild_serial_service_before_issue(tmp_path):
    from src.evaluate import check_run,check_launches
    from src.fabric import Spec,run_one
    spec=Spec(n=24,scale=256,choices=4,shape='burst',burst=8,
              control_ns=5300,lag_ns=7000,service_ns=9000)
    r=run_one(tmp_path,spec,71,'joint+social')
    assert r['mean_control_ns']>=5300+9000*4.5
    assert check_run(tmp_path,r,paths=True)['requests']==24
    for key in ['control_ns','lag_ns','service_ns']:
        with pytest.raises(ValueError,match='control parameters'):
            check_run(tmp_path,{**r,key:r[key]+1},paths=True)
    records=[dict(ready_ns=t,launch_ns=s) for t,s in ((10,16),(10,20),(13,24),(40,46))]
    check_launches(records,2,4)
    records[2]['launch_ns']=23
    with pytest.raises(ValueError,match='launch time'):check_launches(records,2,4)


def test_disjoint_trace_windows_when_input_present():
    from src.real import traces,window,natural_seeds,trace_data
    from src.fabric import ROOT
    if not (ROOT/'runs/traces/conversation.jsonl').is_file():pytest.skip()
    for s in traces['natural'].specs:
        t=trace_data(s.shape)
        k=[window(s,m) for m in natural_seeds]
        assert all(t[i][0]!=t[i-1][0] for i in k)
        assert all(i+s.n<=j for i,j in zip(k,k[1:])) and k[-1]+s.n<=len(t)
