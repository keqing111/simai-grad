"""Audit the independent AllReduce validation, retaining ties and shared schedules."""
from __future__ import annotations
from collections import Counter
from itertools import product
import argparse
import math
import numpy as np
import pandas as pd
from .study import digest,sha,write_csv
from .portfolios import (BASE,OUT,STATIC,MASK,METHODS,profile,topology,prices,cases,evaluate,
                         layouts,layout_candidates)

keys=['ranks','payload','count','rate','seed','mapping','rule','service_ns']
strata=['ranks','payload','count','rate','service_ns']
signature=['topology_sha','seed','service_ns','input_sha','binary']
SUITES=('dev','map','lane','confirm','extent','limits')


def verify(d,tasks):
    if len(d)!=len(tasks) or set(d[keys].itertuples(index=False,name=None))!=set(tasks):
        raise ValueError('missing or repeated case')
    if d.isna().any().any() or d.binary.nunique()!=1:raise ValueError('mixed binary or missing values')
    for field in ['topology_sha','input_sha','binary','fct_sha']:
        if not d[field].str.fullmatch('[0-9a-f]{64}').all():raise ValueError('bad hash')
    for (n,c,r,s),g in d.groupby(['ranks','count','rate','seed']):
        if not (g.topology_sha==digest(topology(*map(int,(n,c,r,s))).topology())).all():raise ValueError('bad topology')
    for r in d.itertuples():
        n,m=r.ranks,r.payload
        messages=2*n*(n.bit_length()-3)
        if (r.bytes!=2*(n-1)*m or r.cross_bytes!=(n//2-2)*m or r.qps!=r.checked+4*n
                or not messages<=r.checked<=4*messages
                or sum(getattr(r,'n_'+q) for q in STATIC)!=messages
                or not 0<r.bound_us<=r.span_us or not math.isfinite(r.span_us)
                or not 0<=r.peak_mixed<=4 or not 0<=r.bad_stages<=n.bit_length()-3
                or not 0<=r.exposed_bytes<=r.cross_bytes):
            raise ValueError('inconsistent DAG, QP or byte count')
    if (d.groupby(signature)[['span_us','qps','pfc','bound_us','fct_sha']].nunique()>1).any().any():
        raise ValueError('same inputs with different outcomes')


def compare_raw(ref,result):
    for field,val in result.items():
        ok=(math.isclose(ref[field],val,rel_tol=1e-12) if isinstance(val,float)
            else ref[field]==val)
        if not ok:raise ValueError('changed '+field)


def check_cache(work):
    if not (work/'manifest.json').is_file():raise ValueError(f'absent cache {work}')


def check_calibration(raw):
    path=OUT/'portfolio_cal.csv'
    d=pd.read_csv(path)
    items=product((2**i for i in range(7,22)),(25,50),MASK,METHODS)
    k=['size','rate','kind','method']
    if (list(d[k].itertuples(index=False,name=None))!=list(items) or not (d.bytes==8*d['size']).all()
            or not (d.seed==8011).all() or (d.span_us<=0).any()):
        raise ValueError('calibration design')
    if raw:
        for row in d.to_dict('records'):
            size,rate,kind,method=[row[x] for x in k]
            work=BASE/'cal'/f'{size}-{rate}-{kind}-{method}'
            check_cache(work)
            compare_raw(row,profile(work,size,rate,kind,method))
    # With no degraded link the unused rate cannot change the generated topology.
    identity=d.assign(link=d.rate.where(d.kind!='clean',100))
    return dict(suite='cal',rows=len(d),unique=len(identity.drop_duplicates(['link','kind','input_sha'])),
                qps=d.qps.sum(),bytes=d.bytes.sum(),sha=sha(path))


def audit(name,d,raw):
    verify(d,cases(name))
    if raw:
        lookup=prices()
        for row in d.to_dict('records'):
            n,size,count,rate,seed,mapping,rule,service=[row[x] for x in keys]
            work=BASE/f'n{n}-m{size}-c{count}-r{rate}-s{seed}-{mapping}-{rule}-o{service}'
            check_cache(work)
            net=topology(n,count,rate,seed)
            measured=evaluate(work,net,size,seed,mapping,rule,lookup,service)
            compare_raw(row,measured)
    return dict(suite=name,rows=len(d),unique=len(d.drop_duplicates(signature)),
                qps=d.qps.sum(),bytes=d.bytes.sum(),sha=sha(OUT/f'portfolio_{name}.csv'))


def contrast(g,base,target,ref_rule,rule):
    def get(m,q):
        return g[(g.mapping==m)&(g.rule==q)].set_index('seed').sort_index()
    a,b=get(base,ref_rule),get(target,rule)
    if (len(a)==0 or not a.index.is_unique or not a.index.equals(b.index)
            or not a.topology_sha.equals(b.topology_sha) or not a['bytes'].equals(b['bytes'])):
        raise ValueError('unpaired')
    x,y=a.span_us.to_numpy(),b.span_us.to_numpy()
    z=100*(1-y/x)
    samples=np.random.default_rng(8911).choice(z,size=(10000,len(z)),replace=True)
    lo,hi=np.quantile(samples.mean(axis=1),[.025,.975])
    return dict(base=base,target=target,base_rule=ref_rule,target_rule=rule,n=len(z),
                changed=int((a.input_sha!=b.input_sha).sum()),wins=int(sum(y<x)),ties=int(sum(x==y)),
                losses=int(sum(y>x)),base_us=float(x.mean()),target_us=float(y.mean()),
                gain=float(z.mean()),lo=float(lo),hi=float(hi),
                qp_gain=float(100*(1-b.qps/a.qps).mean()),
                bound_gain=float(100*(1-b.bound_us/a.bound_us).mean()))


def effects(name,d):
    result=[]
    for levels,g in d.groupby(strata):
        labels=dict(zip(strata,levels))
        methods=set(zip(g.mapping,g.rule))
        for m,q in [('best','fast_dense'),('auto','fast_dense'),('best','dense'),('auto','dense'),
                    ('lane_only','fast_dense'),('best','budget'),('pad','budget'),('rotate','dense')]:
            if (m,q) not in methods:continue
            for a,r in sorted(methods):
                if a==m and q==r:continue
                if q!=r and not (r=='dense' and q in ('fast_dense','budget')):continue
                result.append(dict(suite=name,**labels,**contrast(g,a,m,r,q)))
    return result


def choices(name,d):
    result=[]
    for levels,g in d.groupby(strata):
        if 'best' not in set(g.mapping):continue
        n,size,c,rate,service=map(int,levels)
        count=Counter()
        for s in g.seed.unique():
            order=layouts(topology(n,c,rate,int(s)),int(s))
            selected=next(k for k,v in order.items() if v==order['best'])
            count[selected]+=1
        result.append(dict(suite=name,**dict(zip(strata,levels)),
                           **{m:count[m] for m in ('plain','group','pad','kitor','parity')}))
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--suites',nargs='+',choices=('cal',)+SUITES,default=('cal',)+SUITES)
    p.add_argument('--raw',action='store_true')
    p.add_argument('--write',action='store_true')
    a=p.parse_args()
    report=[]
    pairs=[]
    counts=[]
    for name in a.suites:
        if name=='cal':entry=check_calibration(a.raw)
        else:
            data=pd.read_csv(OUT/f'portfolio_{name}.csv',float_precision='round_trip')
            entry=audit(name,data,a.raw)
            pairs.extend(effects(name,data))
            counts.extend(choices(name,data))
        report.append(entry)
        print(name,entry['rows'],entry['unique'],entry['qps'],entry['bytes'],flush=True)
    if a.write:
        if tuple(a.suites)!=('cal',)+SUITES:raise ValueError('partial study')
        for suffix,data in [('audit',report),('pairs',pairs),('choices',counts)]:
            write_csv(OUT/f'portfolio_{suffix}.csv',data)


if __name__=='__main__':main()
