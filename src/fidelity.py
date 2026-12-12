"""Compare SimAI treatment effects on strictly matched unscaled and compressed inputs."""
from dataclasses import replace
import numpy as np
import pandas as pd
from .design import plan,fidelity_pairs
from .evaluate import load,contrast,resampling
from .fabric import demands
from .study import ROOT,digest,render,write_csv


def equal_streams(large,small):
    if not large or len(large)!=len(small):raise ValueError('unpaired requests')
    for a,b in zip(large,small):
        rebuilt=replace(b,start_ns=a.start_ns,size=b.size*128,
                        offers=tuple(replace(x,size=x.size*128) for x in b.offers))
        # Each time is independently rounded from the same real arrival.
        if a!=rebuilt or abs(a.start_ns-128*b.start_ns)>64:
            raise ValueError('rescaling changed more than time or bytes')
    return len(large)


def gap(full,compressed,pair,metric='mean_us'):
    x,y=[contrast(df,*pair,metric)['gain_pct'] for df in (full,compressed)]
    def aligned(df):
        return df[df.policy.isin(pair)].set_index(['seed','policy']).sort_index()
    a,b=aligned(full),aligned(compressed)
    if (not a.index.equals(b.index) or not a.n.equals(b.n) or
        not (a.bytes.to_numpy()==128*b.bytes.to_numpy()).all()):
        raise ValueError('unmatched scales')
    av,bv=[df[metric].unstack('policy').loc[:,list(pair)].to_numpy(float) for df in (a,b)]
    ids=resampling(len(av))
    def effects(v):
        base,new=v[ids].sum(axis=1).T
        return 100.*(1.-new/base)
    lo,hi=(np.quantile(effects(bv)-effects(av),[.025,.975])
           if len(av)>1 else (np.nan,np.nan))
    flips=((av[:,0]-av[:,1])*(bv[:,0]-bv[:,1])<0).sum()
    return dict(metric=metric,baseline=pair[0],new=pair[1],pairs=len(av),
                full=x,compressed=y,change=y-x,ci95_low=lo,ci95_high=hi,sign_flips=int(flips))


def results():
    rows=[]
    for unscaled,small in fidelity_pairs.items():
        f,g=load(unscaled),load(small)
        full,trial=plan[unscaled],plan[small]
        spec=full.specs[0]
        for seed in full.seeds:
            demands_pair=[demands(q.specs[0],seed) for q in [full,trial]]
            equal_streams(*demands_pair)
            for df,inputs in zip([f,g],demands_pair):
                if set(df.loc[df.seed==seed,'input_sha'])!={digest(render(spec.fabric(),inputs))}:
                    raise ValueError('stream fingerprint mismatch')
        for base,new in [('ark_rand','rescap'),('ark','rescap'),('count','rescap'),
                         ('rack+social','joint+social'),('joint+count','joint+social')]:
            if base not in full.policies:continue
            for metric in ('mean_us','p95_us','p99_us'):
                r=gap(f,g,(base,new),metric)
                ratio=g.loc[g.policy==new,metric].mean()*128/f.loc[f.policy==new,metric].mean()
                rows.append(dict(hosts=spec.hosts,original=unscaled,scaled=small,
                                 **r,normalized_time=ratio))
    return rows


def verify_published():
    pd.testing.assert_frame_equal(pd.DataFrame(results()),pd.read_csv(ROOT/'results/fidelity.csv'),
                                  rtol=1e-10,atol=1e-10)


if __name__=='__main__':
    info=results()
    write_csv(ROOT/'results/fidelity.csv',info)
    verify_published()
    print('Matched scales',len(info),'contrasts')
