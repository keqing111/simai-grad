import pandas as pd
import pytest


def study():
    rows=[]
    for s in (1,2,3):
        for p,y in [('count',40),('rack+count',30),('joint+count',28),('rescap',36),
                    ('rack+rescap',28),('joint+rescap',20),('social',34),('rack+social',26),
                    ('joint+social',16)]:
            rows.append(dict(policy=p,seed=s,n=10,bytes=80,case=0,input_sha=str(s),
                             mean_us=y*s,p95_us=2*y*s,p99_us=3*y*s))
    return pd.DataFrame(rows)


def test_exact_interactions_use_pairing_and_have_correct_signs():
    from src.interaction import effects
    frame=effects(study().sample(frac=1,random_state=1))
    assert len(frame)==3*15
    t=frame[frame.metric=='mean_us'].set_index('contrast')
    assert t.loc['joint_at_count','saving_us']==4
    assert t.loc['joint_at_social','saving_us']==20
    assert t.loc['interaction_count_social','saving_us']==16
    assert t.loc['interaction_count_rescap','saving_us']==12
    assert t.loc['interaction_rescap_social','saving_us']==4
    assert t.loc['interaction_count_social','loo_min']==12
    assert t.loc['interaction_count_social','loo_max']==20
    assert t.loc['switch_both','saving_us']==28
    assert t.loc['order_average_joint','saving_us']==12
    assert t.loc['order_average_cost','saving_us']==16
    assert t.loc['switch_both','ci_low']==14 and t.loc['switch_both','ci_high']==42
    assert t.loc['switch_both','pairs']==3 and t.loc['switch_both','wins']==3
    assert frame[frame.metric=='p95_us'].set_index('contrast').loc['interaction_count_social','saving_us']==32


def test_missing_repeated_or_unpaired_cells_are_rejected():
    from src.interaction import effects
    df=study()
    for damaged in (df.iloc[1:],pd.concat([df,df.head(1)]),df[df.seed==2]):
        with pytest.raises(ValueError):effects(damaged)
    for key,val in [('input_sha','altered'),('bytes',81),('n',8),('mean_us',float('nan')),
                    ('case',1),('p95_us',-5)]:
        bad=df.copy()
        bad.loc[0,key]=val
        with pytest.raises(ValueError):effects(bad)

def test_replication_restricts_to_available_corners_and_keeps_k_separate():
    from src.interaction import replicate
    base=study()
    f=base[base.policy.isin(['rack+rescap','joint+rescap','rack+social','joint+social'])]
    a=f.assign(choices=2,case=0)
    b=f.assign(choices=8,case=1,mean_us=7*f.mean_us)
    data=pd.concat([a,b])
    df=replicate(data)
    assert len(df)==2*3*3
    d=df.query("contrast=='interaction_rescap_social' and metric=='mean_us'").set_index('choices')
    assert d.loc[2,'saving_us']==4
    assert d.loc[8,'saving_us']==28
    with pytest.raises(ValueError):replicate(data.iloc[1:])
    with pytest.raises(ValueError):replicate(data.assign(choices=2))
    with pytest.raises(ValueError):replicate(pd.concat([a,b.assign(seed=b.seed+1)]))
    bad=data.copy()
    bad.iloc[0,bad.columns.get_loc('input_sha')]='different'
    with pytest.raises(ValueError):replicate(bad)

def test_single_receiver_must_have_identical_packet_outcomes():
    from src.interaction import check_single
    df=study()
    f=df[df.policy.isin(['rack+social','joint+social'])].copy().assign(choices=1)
    f['mean_us']=1.
    f['p95_us']=2.
    f['p99_us']=3.
    refs=[dict(trial=f'choices/v0-s{s}-{p}',n=10,bytes=80,input_sha='a',qp_sha=str(s),pfc_sha='c')
          for s in range(1,4) for p in ('rack+social','joint+social')]
    assert check_single(f,refs)==3
    with pytest.raises(ValueError):check_single(f,refs[:-1])
    refs[0]['qp_sha']='mismatch'
    with pytest.raises(ValueError,match='qp_sha'):check_single(f,refs)
