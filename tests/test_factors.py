"""Seed-paired contrasts on the main and held-out factorial designs."""
from io import StringIO
import numpy as np
import pandas as pd
import pytest


def primary_rows():
    rows=[]
    for s in (1,2,3):
        for policy,y in [('work',100*s),('reswork',100*s+1),
                         ('cap',80*s),('rescap',80*s-6-2*s)]:
            rows.append(dict(seed=s,case=0,choices=4,policy=policy,n=50,bytes=800,
                             input_sha=str(s),mean_us=y,p95_us=2*y,p99_us=3*y))
    return pd.DataFrame(rows)


def factorial_rows(n=3):
    rows=[]
    records=[]
    for case,k in enumerate((1,4)):
        for s in range(1,n+1):
            seed=5500+s
            for score,base,new in [('self',90,87),('social',80,75),('socialcap',92,84)]:
                for mode in ('rack','joint'):
                    y=s*(base if mode=='rack' or k==1 else new)
                    policy=mode+'+'+score
                    rows.append(dict(seed=seed,case=case,choices=k,policy=policy,n=1024,bytes=800,
                                     input_sha=f'raw-{k}-{seed}',mean_us=y,p95_us=2*y,p99_us=3*y,
                                     elapsed_s=len(rows)+1,schedule_p50_ns=len(rows)+1,moved=k-1))
                    records.append(dict(trial=f'factorial/v{case}-s{seed}-{policy}',n='1024',bytes='800',
                                        input_sha=f'combined-{k}-{seed}',qp_sha=str(y),pfc_sha='p'))
    return pd.DataFrame(rows),records


def test_progress_is_conditioned_on_clipping_and_ratios_are_of_seed_means():
    from src.factors import primary_effects
    d=primary_effects(primary_rows().sample(frac=1,random_state=42))
    assert len(d)==15
    t=d[d.metric=='mean_us'].set_index('contrast')
    # No cap loses 1 for every seed. With cap the three savings are 8, 10 and 12.
    assert t.loc['progress_without_cap','saving_us']==-1
    assert t.loc['progress_without_cap','wins']==0
    r=t.loc['progress_with_cap']
    assert (r.saving_us,r.ci_low,r.ci_high,r.wins,r.pairs)==(10,8,12,3,3)
    assert np.allclose([r.gain_pct,r.gain_ci_low,r.gain_ci_high],[6.25,5,10])
    assert t.loc['cap_without_progress','saving_us']==40
    assert t.loc['cap_with_progress','saving_us']==51
    j=t.loc['interaction']
    assert (j.saving_us,j.ci_low,j.ci_high)==(11,9,13)
    assert pd.isna(j.gain_pct)
    assert d.query("metric=='p99_us' and contrast=='interaction'").saving_us.item()==33


def test_both_joint_contrasts_keep_opposite_signs_and_the_single_choice_null():
    from src.factors import joint_effects
    df,records=factorial_rows()
    d=joint_effects(df.sample(frac=1,random_state=42),records[::-1])
    assert len(d)==60
    null=d[(d.choices==1)&(d.contrast=='interaction')]
    assert len(null)==6
    assert (null[['saving_us','ci_low','ci_high','wins']]==0).all().all()
    assert (null.ties==3).all()
    t=d[(d.choices==4)&(d.metric=='mean_us')].set_index(['mechanism','contrast'])
    assert t.loc[('external','joint_at_self'),'saving_us']==6
    assert t.loc[('external','joint_at_social'),'saving_us']==10
    assert t.loc[('external','external_at_rack'),'saving_us']==20
    assert t.loc[('external','external_at_joint'),'saving_us']==24
    assert t.loc[('progress','progress_at_rack'),'saving_us']==24
    assert t.loc[('progress','progress_at_joint'),'saving_us']==18
    assert t.loc[('external','interaction'),'saving_us']==4
    r=t.loc[('progress','interaction')]
    assert (r.saving_us,r.ci_low,r.ci_high,r.wins)==(-6,-9,-3,0)
    tail=d[(d.choices==4)&(d.metric=='p95_us')&(d.contrast=='interaction')]
    assert sorted(tail.saving_us)==[-12,8]


@pytest.mark.parametrize('policy',['joint+self','joint+social','joint+socialcap'])
def test_single_choice_requires_equal_summaries_and_packet_receipts(policy):
    from src.factors import joint_effects
    df,records=factorial_rows()
    idx=df.index[(df.policy==policy)&(df.choices==1)][0]
    bad=df.copy()
    bad.loc[idx,'moved']=1
    with pytest.raises(ValueError):joint_effects(bad,records)
    for key in ('qp_sha','pfc_sha'):
        changed=records.copy()
        changed[idx]={**records[idx],key:'corrupt'}
        with pytest.raises(ValueError,match=key):joint_effects(df,changed)


def test_malformed_or_unpaired_inputs_do_not_create_an_interaction():
    from src.factors import primary_effects,joint_effects
    a=primary_rows()
    for damaged in (a.iloc[1:],pd.concat([a,a.head(1)]),a[a.seed==1],
                    a.assign(mean_us=float('nan')),a.assign(p99_us=0)):
        with pytest.raises(ValueError):primary_effects(damaged)
    b,records=factorial_rows()
    for damaged in (b.iloc[:-1],b[b.choices==4],b.assign(case=0),
                    b.assign(seed=b.seed+b.choices),b.assign(choices=2)):
        with pytest.raises(ValueError):joint_effects(damaged,records)
    for key,value in [('input_sha','new'),('bytes',801),('n',25)]:
        bad=b.copy()
        bad.loc[bad.index[-1],key]=value
        with pytest.raises(ValueError):joint_effects(bad,records)
    for bad in (records[:-1],records+records[:1],records[:-1]+[dict(records[-1],input_sha='new')]):
        with pytest.raises(ValueError):joint_effects(b,bad)


def test_published_table_rechecks_data_and_report_uses_real_primary(monkeypatch):
    from src import factors
    from src.document import Book
    from src.evaluate import load
    main=load('primary')
    data,records=factorial_rows(12)
    # Keep publication entirely in memory, without touching running simulations.
    monkeypatch.setattr(factors,'load',{'primary':main,'factorial':data}.__getitem__)
    monkeypatch.setattr(factors,'read',{'factorial':records}.__getitem__)
    stats=factors.compute()
    assert len(stats)==75
    def published(df):
        monkeypatch.setattr(factors,'OUTPUT',StringIO(df.to_csv(index=False)))
    published(stats)
    book=Book()
    factors.page(book)
    text=book.compose()[0]
    assert all(v in text for v in ('39.10','21.78','55.54','13.00','−19.50','12/12','0/12'))
    assert 'nan' not in text
    altered=stats.copy()
    altered.loc[0,'ci_low']+=.01
    published(altered)
    with pytest.raises(AssertionError):factors.verify()
