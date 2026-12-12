"""Observe ACK progress after admission. Never call from policy code."""
from pathlib import Path
from itertools import product
import argparse
import numpy as np
import pandas as pd
from .fabric import Spec, ROOT, run_one
from .study import parallel,sha
from .design import series

scenarios=[Spec(n=768,scale=128,load=l,choices=4) for l in (.1,.35,.65,.8,.95,1.1)]
scenarios.extend([Spec(n=768,scale=128,load=.45,choices=4,shape='hot'),
                  Spec(n=768,scale=128,load=.65,choices=4,shape='burst',burst=32)])
seeds=series(5101,5)
policies=('rescap','joint+social')


def summary(work):
    work=Path(work)
    df=pd.read_csv(work/'samples.csv')
    req=pd.read_csv(work/'flows.csv').sort_values('id')
    if df.empty or df.duplicated(['observer','old']).any():raise ValueError('missing or duplicate samples')
    old=req.iloc[df.old.values]
    new=req.iloc[df.observer.values]
    if (not np.array_equal(old.bytes.to_numpy(),df.bytes.to_numpy()) or
        not np.array_equal(new.ready_ns.to_numpy(),df.ns.to_numpy()) or
        (old.ready_ns.to_numpy()>df.ns.to_numpy()).any() or
        (old.finish_ns.to_numpy()<df.ns.to_numpy()).any() or
        (df.ack<0).any() or (df.sent<df.ack).any() or (df.sent>df.bytes).any()):
        raise ValueError('inconsistent sample')
    out={'observations':len(df),'shared':int((df.sharing>0).sum()),
         'multiple':int(df.sharing.map(lambda x:int(x).bit_count()>1).sum())}
    for label,idx in [('',np.ones(len(df),bool)),('shared_',df.sharing>0)]:
        k=df[idx]
        w=k.bytes-k.ack
        n=new.bytes.to_numpy()[idx]
        lower=k.bytes-k.sent
        # Unacknowledged and unsent bytes bracket receiver-side progress
        # in this loss-free, single-path setting.
        err=k.left_estimate-w
        out.update({label+key:float(value) for key,value in dict(
            err_frac=err.abs().sum()/w.sum(),
            bias=err.sum()/w.sum(),
            static_err_frac=(k.bytes-w).sum()/w.sum(),
            floor_hit=(k.left_estimate<=1).mean(),
            below_sent_bound=(k.left_estimate<lower).mean(),
            capped_err_frac=np.abs(np.minimum(k.left_estimate,n)-np.minimum(w,n)).sum()/np.minimum(w,n).sum(),
            no_progress_err_frac=(np.minimum(k.bytes,n)-np.minimum(w,n)).sum()/np.minimum(w,n).sum(),
            count_err_frac=(n-np.minimum(w,n)).sum()/np.minimum(w,n).sum()).items()})
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    def run(i,seed,policy):
        d=ROOT/'runs/probe'/f'v{i}-s{seed}-{policy}'
        raw=run_one(d,scenarios[i],seed,policy,binary=ROOT/'bin/SimAIObserver')
        m=summary(d)
        return {'case':i,**raw,**m,'sample_sha':sha(d/'samples.csv')}
    parallel(list(product(range(len(scenarios)),seeds,policies)),run,a.workers,ROOT/'results/probe.csv')
