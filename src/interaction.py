"""Exploratory within-seed factorial contrasts. No extra simulations or independent samples."""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from .evaluate import load,resampling
from .study import ROOT,write_csv

SCORES=('count','rescap','social')
METRICS=('mean_us','p95_us','p99_us')
OUTPUT=ROOT/'results/interaction.csv'
HOLDOUT=ROOT/'results/interaction_choices.csv'


def contrasts(t):
    for cost in SCORES:
        yield 'rack_at_'+cost,t[cost]-t['rack+'+cost]
        yield 'joint_at_'+cost,t['rack+'+cost]-t['joint+'+cost]
    for pre,name in [('','fixed'),('rack+','rack'),('joint+','joint')]:
        yield 'score_at_'+name,t[pre+'count']-t[pre+'social']
    for left,right in [('count','rescap'),('rescap','social'),('count','social')]:
        a=t['rack+'+left]-t['joint+'+left]
        b=t['rack+'+right]-t['joint+'+right]
        yield f'interaction_{left}_{right}',b-a
    # Two equally weighted paths through the corners of the 2x2 submatrix.
    c,r,j,s=[t[k] for k in ('rack+count','rack+social','joint+count','joint+social')]
    total=c-s
    selection=((c-j)+(r-s))/2
    score=((c-r)+(j-s))/2
    if not np.allclose(selection+score,total):raise ValueError('non-additive accounting')
    yield 'switch_both',total
    yield 'order_average_joint',selection
    yield 'order_average_cost',score


def four_corners(t):
    a=t['rack+rescap']-t['joint+rescap']
    b=t['rack+social']-t['joint+social']
    yield 'joint_at_rescap',a
    yield 'joint_at_social',b
    yield 'interaction_rescap_social',b-a


def _summarize(df,cols,transform):
    f=df[df.policy.isin(cols)]
    n=f.seed.nunique()
    if (n<2 or f['case'].nunique()!=1 or len(f)!=n*len(cols)
            or f.duplicated(['seed','policy']).any() or f.seed.isna().any()):
        raise ValueError('incomplete factorial data')
    keys=['input_sha','bytes','n']
    if f[keys].isna().any().any() or (f.groupby('seed')[keys].nunique()!=1).any().any():
        raise ValueError('mismatched study inputs')
    rows=[]
    for metric in METRICS:
        t=f.pivot(index='seed',columns='policy',values=metric).sort_index()
        if not np.isfinite(t).all().all() or t.min().min()<=0:raise ValueError('invalid observations')
        for label,diff in transform(t):
            d=diff.to_numpy(float)
            lo,hi=np.quantile(d[resampling(n)].mean(axis=1),[.025,.975])
            loo=(d.sum()-d)/(n-1)
            rows.append(dict(metric=metric,contrast=label,pairs=n,saving_us=float(d.mean()),
                             ci_low=float(lo),ci_high=float(hi),wins=int((d>0).sum()),
                             ties=int((d==0).sum()),loo_min=float(loo.min()),loo_max=float(loo.max())))
    return pd.DataFrame(rows)


def effects(df):
    return _summarize(df,{x+y for x in ('','rack+','joint+') for y in SCORES},contrasts)


def replicate(df):
    if (df.empty or df.choices.isna().any() or df['case'].isna().any()
            or df.groupby('choices')['case'].nunique().max()!=1
            or df.groupby('case').choices.nunique().max()!=1):
        raise ValueError('candidate sets are not separate')
    cols={x+y for x in ('rack+','joint+') for y in ('rescap','social')}
    rows=[]
    for k,block in df.groupby('choices'):
        if set(block.seed)!=set(df.seed):raise ValueError('inconsistent seed set')
        rows.append(_summarize(block,cols,four_corners).assign(choices=k))
    return pd.concat(rows,ignore_index=True)


def check_single(data,receipts):
    """With no endpoint choice, both four-resource objectives must agree exactly."""
    from .receipts import select,match
    methods=['rack+social','joint+social']
    f=data[(data.choices==1)&data.policy.isin(methods)]
    if f.empty or f['case'].nunique()!=1:raise ValueError('no single-candidate control')
    cols=[k for k in f if k not in ('policy','elapsed_s','seed') and not k.startswith('schedule_')]
    a,b=[f[f.policy==p].set_index('seed',verify_integrity=True).sort_index()[cols] for p in methods]
    pd.testing.assert_frame_equal(a,b,check_exact=True)
    case=f['case'].iloc[0]
    for seed in a.index:
        match(*(select(receipts,f'choices/v{case}-s{seed}-{p}') for p in methods))
    return len(a)


def verify(holdout=True):
    df=effects(load('primary'))
    pd.testing.assert_frame_equal(df,pd.read_csv(OUTPUT),rtol=1e-10,atol=1e-10)
    if holdout:
        pd.testing.assert_frame_equal(replicate(load('choices')),pd.read_csv(HOLDOUT),rtol=1e-10,atol=1e-10)
    return df


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--primary-only',action='store_true')
    opt=p.parse_args()
    write_csv(OUTPUT,effects(load('primary')).to_dict('records'))
    if not opt.primary_only:
        write_csv(HOLDOUT,replicate(load('choices')).to_dict('records'))
    print(verify(not opt.primary_only).query('metric=="mean_us"').round(2).to_string(index=False))
