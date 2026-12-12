"""Evidence for the two-leaf QPS 25 ARK comparison. Aggregate active QPs by simulated time."""
from __future__ import annotations
import numpy as np
from .study import ROOT,write_csv
from .diagnostics import read
from .baseline import occupancy


def bins(rows,lo,hi,buckets=200,spines=4):
    # Work in integer ticks of (1/buckets) ns so even nonintegral bucket
    # boundaries are exact. The result is time-weighted active flow count.
    width=hi-lo
    if min(width,buckets,spines)<1:raise ValueError('invalid bounds')
    result=np.zeros((spines,buckets),dtype=np.int64)
    total=0
    for row in rows:
        start,end,k=[int(row[key]) for key in ('ready_ns','finish_ns','path')]
        if not lo<=start<end<=hi or not 0<=k<spines:raise ValueError('interval outside timeline')
        total+=end-start
        a=(start-lo)*buckets
        b=(end-lo)*buckets
        for i in range(a//width,(b-1)//width+1):
            result[k,i]+=min((i+1)*width,b)-max(i*width,a)
    if result.sum()!=total*buckets:raise ValueError('active time is not conserved')
    return result/width


def aligned(pair,count=200):
    starts=[]
    for rows in pair.values():
        times={r['id']:r['ready_ns'] for r in rows}
        if len(times)!=len(rows) or not rows:raise ValueError('missing request')
        starts.append(times)
    if len(pair)!=2 or set(pair)!={'ark','ecmp'} or starts[0]!=starts[1]:raise ValueError('unpaired timeline')
    lo=min(starts[0].values())
    hi=max(max(r['finish_ns'] for r in rows) for rows in pair.values())
    records=[]
    for policy,rows in pair.items():
        matrix=bins(rows,lo,hi,count)
        for k,col in enumerate(matrix):
            for idx,active in enumerate(col):
                records.append(dict(policy=policy,origin_ns=lo,duration_ns=hi-lo,spine=k,
                                    bucket=idx,avg_active=float(active)))
    return records


if __name__=='__main__':
    pair={p:read(ROOT/'runs/paper'/f's20261212-r25-{p}') for p in ('ecmp','ark')}
    if any(len(t)!=1000 for t in pair.values()):raise ValueError('incomplete QPS=25')
    write_csv(ROOT/'results/paper_spines.csv',aligned(pair))
    for name,rows in pair.items():
        print(name,occupancy(rows,4))
