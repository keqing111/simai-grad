import pytest
import pandas as pd


def test_report_effect_selects_one_pair_and_never_averages_loads():
    from src.addenda import fair_record
    rows=[dict(case=i,baseline='count',new='fair',metric='mean_us',band='short',gain_pct=g)
          for i,g in [(0,-.6),(1,1.2)]]
    d=pd.DataFrame(rows)
    assert fair_record(d,0,('count','fair'),'short')['gain_pct']==-.6
    with pytest.raises(ValueError):fair_record(d,1,('count','fair'),'medium')
    with pytest.raises(ValueError):fair_record(pd.concat([d,d]),1,('count','fair'),'short')


def test_shifts_are_in_points_and_sign_changes_not_just_percent():
    from src.addenda import shift_line
    r=dict(hosts=64,baseline='ark_rand',new='rescap',full=4.2,compressed=8.4,
           change=4.2,ci95_low=-1.01,ci95_high=7.82,sign_flips=2,pairs=6,normalized_time=1.237)
    line=shift_line(r)
    assert '4.2%' in line and '8.4%' in line and '+4.2' in line
    assert '2/6' in line and '1.24' in line
    with pytest.raises(ValueError):shift_line({**r,'change':-4.2})


def test_action_map_respects_control_and_selected_spine():
    from src.addenda import action_map
    import xml.etree.ElementTree as ET
    options=[dict(candidate=i,path=k,dst=32+8*i,score_ns=1000*(12+i+k),
                  control=int((i,k)==(3,1)),minimum=int((i,k)==(0,0)))
            for i in range(4) for k in range(4)]
    d=dict(options=options,base=13,chosen=0)
    t=' '.join(ET.fromstring(action_map(d)).itertext())
    assert '12.0' in t and 'D56' in t and '脊 2' in t and '原' in t and '新' in t
    with pytest.raises(ValueError):action_map({**d,'options':options[:-1]})
    with pytest.raises(ValueError):action_map({**d,'base':4})


def test_raw_release_comparison_is_paired_and_does_not_claim_a_one_seed_interval():
    from src.addenda import release_lines
    d=pd.DataFrame([dict(n=20,input_sha='paired',bytes=2000,mean_us=x,p95_us=x*1.2,case=0,
                    seed=1,policy=k,fallback_count=b)
                    for k,x,b in [('ecmp',100,0),('ark',90,10),('ark_literal',80,8),('ark_live',105,11)]])
    rows=release_lines(d,'原量')
    assert len(rows)==3 and '20.0%' in rows[1] and '40.0%' in rows[1]
    assert '−5.0%' in rows[2]
    d.loc[2,'bytes']=1900
    with pytest.raises(ValueError):release_lines(d,'原量')


def test_per_decision_budget_uses_full_source_uplinks_and_separates_clock_scales():
    from src.addenda import budget
    d=pd.DataFrame([dict(policy='joint+social',hosts=2048,per_leaf=16,spines=8,trunk=100,load=.65,
                 scale=256,schedule_mean_ns=50_000,schedule_p50_ns=40_000,schedule_p95_ns=75_000,qps=0)])
    r=budget(d,'joint+social',mean_bytes=1_664_000_000)
    assert r['capacity_gbps']==51200
    assert r['full_gap_us']==pytest.approx(400.)
    assert r['sim_gap_us']==pytest.approx(1.5625)
    assert r['mean_us']==50.
    assert r['sim_ratio']==32.
    assert r['full_ratio']==.125
    with pytest.raises(ValueError):budget(pd.concat([d,d.assign(scale=1)]),'joint+social')
    with pytest.raises(ValueError):budget(d,'missing')
