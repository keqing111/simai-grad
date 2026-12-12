"""Evidence for the two-leaf QPS 25 ARK comparison. Aggregate active QPs by simulated time."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .study import ROOT,write_csv
from .diagnostics import read
from .baseline import occupancy


def reproduce(data):
    """ARK p.5, §4.2 for 1 QPS, Fig. 2(a,b) annotations for the other points.

    Use lower-is-better reductions (positive). Do not interpolate from the plotted FCT lines.
    The figure's 20 QPS mean annotation is larger than the 25 QPS value in the caption.
    """
    from .review import paper_rows
    frame=paper_rows(data).reset_index()
    if set(data.seed)!={20261212} or data.bytes.nunique()!=1:raise ValueError('different request sample')
    frame['published_mean']=[1.9,12.2,21.7,24.8,28.9,27.3,13.8]
    frame['published_p95']=[1.2,15.1,26.2,26.5,32.0,34.0,12.4]
    for k in ('mean','p95'):frame['gap_'+k+'_pp']=frame[k]-frame['published_'+k]
    frame['nominal_ratio']=frame.qps*8*int(data.bytes.iloc[0])/(1000*400e9)
    return frame


def verify_ark():
    expected=reproduce(pd.read_csv(ROOT/'results/paper.csv'))
    pd.testing.assert_frame_equal(expected,pd.read_csv(ROOT/'results/paper_comparison.csv'),
                                  rtol=1e-10,atol=1e-10)
    return expected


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
    write_csv(ROOT/'results/paper_comparison.csv',reproduce(pd.read_csv(ROOT/'results/paper.csv')).to_dict('records'))
    print(verify_ark().round(3).to_string(index=False))
    for name,rows in pair.items():
        print(name,occupancy(rows,4))
