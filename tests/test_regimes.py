import pandas as pd
import pytest


def data():
    return pd.DataFrame([dict(case=i,seed=s,policy=policy,input_sha=f's{i}-{s}',n=512,
                 bytes=1048576,mean_us=m,p95_us=m*2,p99_us=m*3,load=load,
                 schedule_mean_ns=1000,schedule_p50_ns=500,schedule_p95_ns=1000,
                 hosts=16*2**i,active_sources=8,active_decoders=8)
           for i,load in enumerate([.1,.4,.8]) for s in [4,5,6]
           for policy,m in [('ark_rand',200.),('count',180.),('rescap',150.+i*20.),
                            ('rack+social',100.),('joint+social',90.),('joint+count',110.)]])


def test_series_preserves_nonmonotone_cases_and_signs():
    from src.regimes import series,summary
    from src.findings import CA,B
    s=series(data(),CA)
    assert len(s)==3 and s[0]==pytest.approx(100/6)
    assert s[2]<0
    assert series(data(),B,'p95_us')==pytest.approx([10]*3)
    row=summary(data().query('case==1'),B)
    assert '10.0%' in row and '3/3' in row
    with pytest.raises(ValueError):series(data().drop(index=1),CA)


def test_scale_separates_changed_fanout_and_counts_observed_hosts(tmp_path):
    from src.regimes import size_page
    from src.document import Book
    b=Book(tmp_path)
    wide=data().query('case==0').assign(hosts=2048,n=16384)
    size_page(b,data(),wide)
    md=b.compose()[0]
    assert '2,048' in md and '16,384' in md and '拓扑' in md
    assert '8.0' in md
    assert (tmp_path/'figures/scale.svg').is_file()


def test_load_plot_and_strong_competitor_are_mandatory(tmp_path):
    from src.regimes import load_page
    from src.document import Book
    b=Book(tmp_path)
    load_page(b,data())
    md=b.compose()[0]
    assert '−5.6%' in md and 'count' in md and '0.80' in md
    assert (tmp_path/'figures/offered.svg').is_file()


def test_joint_extra_time_is_a_paired_network_difference_not_host_time():
    from src.regimes import extra_time
    d=data().query('case==0').copy()
    d['mean_us']+=d.seed*50
    d.loc[d.policy=='joint+social','schedule_mean_ns']=26000
    d.loc[d.policy=='joint+social','schedule_p50_ns']=1500
    r=extra_time(d.sample(frac=1,random_state=3))
    assert r['saving']==r['low']==r['high']==10
    assert r['extra_mean']==25 and r['extra_p50']==1
    d.loc[d.policy=='joint+social','mean_us']+=11
    assert extra_time(d)['saving']==-1
    d.loc[d.policy=='joint+social','schedule_mean_ns']=float('nan')
    with pytest.raises(ValueError):extra_time(d)
    d=data().query('case==0').copy()
    d.loc[d.policy=='rack+social','input_sha']='wrong'
    with pytest.raises(ValueError):extra_time(d)


def test_adjacent_loads_use_same_seed_draw_for_both_effects():
    from src.regimes import load_steps
    a=data().query('case==0').copy()
    a.loc[a.policy=='joint+social','mean_us']=[90.,40.,80.]
    b=a.assign(case=1,load=.7,input_sha=a.input_sha+'b')
    b.loc[b.policy=='joint+social','mean_us']+=4
    v,=load_steps(pd.concat([b,a]).sample(frac=1,random_state=42))
    assert [v['change'],v['low'],v['high']]==pytest.approx([-4]*3)
    assert v['decreased']==3
    with pytest.raises(ValueError):load_steps(pd.concat([a,b[b.seed!=6]]))
    with pytest.raises(ValueError):load_steps(pd.concat([a,b.assign(bytes=123)]))


def test_one_sided_charge_does_not_move_baseline_or_allow_changed_input():
    from src.regimes import against_ideal
    from src.findings import B, gain
    ideal=data().query('case==0').assign(control_ns=0,lag_ns=0,service_ns=0)
    delayed=ideal.assign(case=1,control_ns=50_000,mean_us=ideal.mean_us+50)
    assert gain(delayed,B)>0
    assert against_ideal(ideal,delayed,B)['gain_pct']==pytest.approx(-40)
    with pytest.raises(ValueError):against_ideal(delayed,ideal,B)
    with pytest.raises(ValueError):against_ideal(ideal,delayed.assign(input_sha='other'),B)
    with pytest.raises(ValueError):against_ideal(ideal,pd.concat([ideal,delayed]),B)
