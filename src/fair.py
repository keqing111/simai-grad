"""Held-out response to the short-flow regression observed in the primary data."""
from __future__ import annotations
import argparse,subprocess
from itertools import product
import numpy as np
import pandas as pd
from .fabric import ROOT,run_suite
from .design import fair,check_limits
from .diagnostics import replay,read,distribution
from .evaluate import load,resampling
from .study import write_csv,sha

pairs=[('count','rescap'),('count','fair'),('rescap','fair'),('social','fair'),
       ('rack+social','joint+social'),('rack+social','rack+fair'),
       ('joint+social','joint+fair'),('rack+fair','joint+fair')]
bands=['all','short','medium','long']
fields={'mean_us':'mean_{}_us','mean_slowdown':'mean_slowdown_{}','p99_slowdown':'p99_slowdown_{}'}


def summarize(data):
    rows=[]
    if data.empty:raise ValueError('empty paired outcomes')
    for (c,a,b),block in data.groupby(['case','baseline','new']):
        counts=block.pivot(index='seed',columns='band',values='n')
        if (set(counts.columns)!=set(bands) or counts.isna().any().any() or (counts<=0).any().any()
            or (counts['all']!=counts[bands[1:]].sum(axis=1)).any()):
            raise ValueError('missing or unmatched size band')
        for k,g in block.groupby('band'):
            d=g.sort_values('seed')
            ids=resampling(len(d))
            for name,pattern in fields.items():
                x,y=[d[pattern.format(key)].to_numpy(float) for key in ('base','new')]
                if not (np.isfinite(x+y).all() and min(x)>0 and min(y)>0):raise ValueError('invalid cost')
                p=100*(1-y[ids].sum(axis=1)/x[ids].sum(axis=1))
                lo,hi=np.quantile(p,[.025,.975])
                rows.append(dict(case=int(c),baseline=a,new=b,band=k,metric=name,pairs=len(d),
                        baseline_value=float(x.mean()),new_value=float(y.mean()),wins=int((y<x).sum()),
                        ties=int((y==x).sum()),gain_pct=float(100*(1-y.sum()/x.sum())),ci95_low=lo,ci95_high=hi))
    return rows


def validate():
    f=load('fair')
    d=pd.read_csv(ROOT/'results/distribution/fair.csv')
    expected=set(product(range(len(fair.specs)),fair.seeds,pairs,bands))
    got={(r.case,r.seed,(r.baseline,r.new),r.band) for r in d.itertuples()}
    if expected!=got or len(got)!=len(d):raise ValueError('unmatched rows')
    for (case,a,b),subset in d[d.band=='all'].groupby(['case','baseline','new']):
        ref=f[f['case']==case].set_index(['policy','seed'])
        for r in subset.itertuples():
            for policy,key in [(a,'base'),(b,'new')]:
                t=ref.loc[(policy,r.seed)]
                if (r.n!=t.n or not np.isclose(getattr(r,f'mean_{key}_us'),t.mean_us,rtol=1e-12,atol=1e-10)):
                    raise ValueError('band totals disagree')
    pd.testing.assert_frame_equal(pd.DataFrame(summarize(d)),pd.read_csv(ROOT/'results/fair_bands.csv'),
                                  rtol=1e-10,atol=1e-10)


def audit():
    f=load('fair')
    states=[]
    dist=[]
    for (case,seed),group in f.groupby(['case','seed']):
        s=fair.specs[case]
        inputs={}
        for k in group.policy:
            w=ROOT/'runs/fair'/f'v{case}-s{seed}-{k}'
            data=inputs[k]=read(w)
            review=replay(w,data,s.fabric(),k)
            if review['checked']!=s.n:raise ValueError('incomplete decisions')
            states.append(dict(case=case,seed=seed,policy=k,**review,sha=sha(w/'flows.csv')))
        for base,new in pairs:
            for r in distribution(inputs[base],inputs[new],s.scale):
                dist.append(dict(case=case,seed=seed,baseline=base,new=new,**r))
    write_csv(ROOT/'results/decisions/fair.csv',states)
    write_csv(ROOT/'results/distribution/fair.csv',dist)
    write_csv(ROOT/'results/fair_bands.csv',summarize(pd.DataFrame(dist)))
    validate()
    print(len(states),'timelines',sum(s['checked'] for s in states),'scores',len(dist),'paired bands')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--verify-only',action='store_true')
    a=cli.parse_args()
    if not a.verify_only:
        used=int(subprocess.check_output(['du','-s','-B1',str(ROOT.parent)]).split()[0])
        check_limits(fair,a.workers,used)
        run_suite('fair',fair.specs,fair.seeds,fair.policies,a.workers,ROOT/'bin/SimAIFair',True)
    audit()
