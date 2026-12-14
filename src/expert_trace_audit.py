"""Audit a held-out external Qwen3 expert matrix and the six-layer communication totals."""
import argparse
from itertools import product
import pandas as pd
import numpy as np
from .expert_trace import (OUT,ITEMS,INDEX,LAYERS,SEEDS,extract,tables,choices,grid,schedule,trial)
from .moe_next_audit import check,encode
from .lab import render,ROOT
from .study import digest
from .ready_moe_control import fabric


def audit(write=False,raw=False):
    if raw:
        for k,x in extract().items():
            check(np.array_equal(x,tables()[k]),'trace content changed')
    receipts = pd.read_csv(OUT/'runs.csv')
    jobs = grid()
    check(len(jobs)==len(receipts),'incomplete packet test')
    for row,key in zip(receipts.to_dict('records'),jobs,strict=True):
        name,layer,seed,method = key
        _,x,meta = choices(name,layer,seed)[method]
        check(row['reference']==meta['reference'],'wrong reference')
        f = schedule(seed,x)
        h = len(f)//2
        check(len(f)==row['qps']==row['observed']==2*np.count_nonzero(x) and
              0<=row['last0']<h<=row['last1']<len(f) and row['second_ns']>0 and row['first_ns']>0,
              'bad phase boundary')
        check(sorted((i.src,i.dst,i.size) for i in f[:h])==sorted((i.dst,i.src,i.size) for i in f[h:]),
              'return differs')
        check(row['input_sha']==digest(render(fabric(128),f)) and
              row['bytes']==sum(i.size for i in f)==meta['bytes_total'],'receipt mismatch')
        if raw:
            check(trial(*key)==row,'different measured time or route')
    p = [meta for item in ITEMS for _,_,meta in choices(*item).values()]
    controls = pd.read_csv(ROOT/'evidence/moe/control.csv').query('n==128')
    check(controls.binary.nunique()==receipts.binary.nunique()==1 and
          controls.binary.iloc[0]==receipts.binary.iloc[0],'binary mismatch')
    d = pd.DataFrame(p).merge(receipts,on='reference',how='left',validate='many_to_one')
    d = d.merge(controls[['index','seed','first_ns']].rename(columns={'first_ns':'sync_ns'}),
                on=['seed','index'],how='left',validate='many_to_one')
    check(len(d)==len(ITEMS)*len(INDEX) and d.notna().all().all(),'unmatched policy')
    check((d.bytes==d.bytes_total).all() and (d.peak<=d.cap).all(),'bad plan')
    d['net_ns'] = d.first_ns+d.second_ns
    d['total_ns'] = d.net_ns+d.sync_ns
    keep = list(p[0])+['first_ns','second_ns','sync_ns','net_ns','total_ns']
    paired = d.groupby(['layout','method','seed'])[['net_ns','total_ns','sync_ns']].sum()
    draws = np.array(list(product(range(len(SEEDS)),repeat=len(SEEDS))))
    output = []
    for layout,g in d.groupby('layout'):
        for target in INDEX:
            sub = g[g.method==target]
            seconds = paired.loc[(layout,target)].sort_index()
            for ref in ['cpu','full','thin']:
                a = paired.loc[(layout,ref)].sort_index().total_ns.to_numpy()
                b = seconds.total_ns.to_numpy()
                lo,hi = np.quantile(100*(1-b[draws].sum(1)/a[draws].sum(1)),[.025,.975])
                output.append(dict(layout=layout,method=target,base=ref,
                    active=int(sub.active.sum()),n=len(sub),wins=int((a>b).sum()),ties=int((a==b).sum()),
                    base_us=round(a.mean()/1000,5),total_us=round(b.mean()/1000,5),
                    sync_us=round(seconds.sync_ns.mean()/1000,5),
                    gain=round(100*(1-b.sum()/a.sum()),5),low=round(lo,5),high=round(hi,5),
                    mean_peak=round(sub.arrival.mean(),5),mean_minimum=round(sub.optimum.mean(),5),
                    exact_count=int((sub.arrival==sub.optimum).sum()),
                    differs=int((sub.witness<sub.cap).sum())))
    for file,records in [('policies',d[keep].to_dict('records')),('summary',output)]:
        path = OUT/(file+'.csv')
        if write:
            path.write_text(encode(records))
        check(path.read_text()==encode(records),'changed '+file)
    print(len(jobs),'trials,',len(p),'policies,',receipts.qps.sum(),'QPs')
    print(pd.DataFrame(output).query('base=="cpu"').to_string(index=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    p.add_argument('--raw',action='store_true')
    a = p.parse_args()
    audit(a.write,a.raw)
