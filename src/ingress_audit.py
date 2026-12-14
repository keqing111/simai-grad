"""Rebuild and verify exact peak-flow certificates and paired network measurements."""
import argparse
import csv
import numpy as np
import pandas as pd
from .ingress import OUT,ITEMS,plan,trial,WIDTH
from .moe_fixed import OUT as OLD
from .moe_next import signature
from .moe_next_audit import check,encode
from .recheck import effects


def audit(write=False,raw=False):
    with (OUT/'runs.csv').open() as src:
        rows = list(csv.DictReader(src))
    check([(r['case'],int(r['seed'])) for r in rows]==ITEMS,'partial matrix')
    for row,key in zip(rows,ITEMS,strict=True):
        stats,_,flows = plan(*key)
        check(all(str(val)==row[k] for k,val in stats.items()),'bad schedule or proof')
        times = list(map(int,row['ends_ns'].split()))
        check(len(flows)==len(times)==int(row['qps']) and min(times)>0,'bad times')
        check(signature(times)==row['times_sha'] and max(times)==round(1000*float(row['cct_us']))
              and np.isclose(np.quantile(times,.95)/1000,float(row['p95_us']),rtol=1e-11),
              'wrong time statistic')
        check(sum(f.size for f in flows)==int(row['bytes']) and
              int(row['peak_in'])*WIDTH*8/400<=max(times),'wrong bytes or impossible peak')
        if raw:
            check({k:str(v) for k,v in trial(*key).items()}==row,'raw mismatch')
    d = pd.concat([pd.read_csv(b/'runs.csv') for b in (OUT,OLD)],ignore_index=True)
    check(len(d)==120 and d.binary.nunique()==1 and
          d.groupby(['seed','input_sha']).fct_sha.nunique().max()==1,'mixed executions')
    g = d.pivot(index=['case','seed'],columns='policy',values=['peak_in','peak_tasks','bytes','cct_us'])
    for k in ('hot-cpu','hot-net'):
        for col in ('peak_in','bytes','peak_tasks'):
            check((g[col,'minimum']<=g[col,k]).all(),'worse on a proven metric')
    report = []
    for scene,part in d.groupby('case'):
        report.extend(effects(part.rename(columns={'policy':'method'}),scene,
                      [('hot-cpu','minimum'),('hot-net','minimum')],
                      ['peak_in','bytes','peak_tasks','cct_us','p95_us'],
                      ['binary','pair_sha','logical_sha']))
    target = OUT/'effects.csv'
    if write:
        target.write_text(encode(report))
    check(target.read_text()==encode(report),'changed results')
    print('Certified 40 optima using capacity witnesses and independent cuts.')
    print(d.groupby(['case','policy'])[['peak_in','peak_tasks','bytes','cct_us']].mean().round(3))
    for k in ('hot-cpu','hot-net'):
        peak = g['peak_in',k]-g['peak_in','minimum']
        time = g['cct_us',k]-g['cct_us','minimum']
        print(k,'peak improved',int((peak>0).sum()),'of which slower',
              int(((peak>0)&(time<0)).sum()),'equal peak different time',
              int(((peak==0)&(time!=0)).sum()))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',action='store_true')
    p.add_argument('--write',action='store_true')
    a = p.parse_args()
    audit(a.write,a.raw)
