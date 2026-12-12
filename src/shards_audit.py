"""Check same-class and wide-rack comparisons, keeping matched seeds and ties."""
import argparse
from itertools import combinations
import math
from statistics import median
from time import thread_time_ns
import pandas as pd

from .lab import render
from .layout_audit import contrast,compare_raw
from .shards import (SIZE,RULE,OUT,choose,net_for,compile_orders,certify,design,evaluate)
from .study import write_csv,sha,digest

KEYS=['leaves','width','count','seed','mapping']
SIGNATURE=['topology_sha','seed','input_sha','binary']
TAGS=('control','oracle','width','large')


def review(d,tasks,raw=False,plan=False):
    if (len(d)!=len(tasks) or set(d[KEYS].itertuples(index=False,name=None))!=set(tasks)
            or d.isna().any().any() or d.binary.nunique()!=1):
        raise ValueError('incomplete or duplicated design')
    for key in ('input_sha','binary','fct_sha','topology_sha'):
        if not d[key].str.fullmatch('[0-9a-f]{64}').all():raise ValueError('invalid digest '+key)
    if (d.groupby(SIGNATURE)[['qps','span_us','fct_sha','pfc','bound_us']].nunique()>1).any().any():
        raise ValueError('inconsistent replay')
    controlled=d[~d.mapping.isin(['plain','kitor'])]
    if (controlled.groupby(['leaves','width','count','seed'])[
            ['base_cost','qps','topology_sha','checked','bytes']].nunique()>1).any().any():
        raise ValueError('unmatched class-preserving treatments')
    for row in d.to_dict('records'):
        args=[row[k] for k in KEYS]
        l,w,c,s,method=args
        n=l*w
        fab=net_for(l,w,c,s)
        orders,costs=choose(fab,s,method)
        if (row['ranks']!=n or row['rule']!=RULE or row['payload']!=SIZE
                or row['bytes']!=2*(n-1)*SIZE or digest(fab.topology())!=row['topology_sha']
                or row['checked']!=row['qps']-2*(w.bit_length()-1)*n
                or not 4*n*(l.bit_length()-1)<=row['checked']<=8*n*(l.bit_length()-1)
                or not 0<row['bound_us']<=row['span_us'] or not math.isfinite(row['span_us'])
                or row['pfc']<0 or row['candidates']!=len(costs) or row['distinct']!=len(set(costs))
                or row['base_cost']!=costs[0] or row['cost']!=min(costs)
                or row['switched']!=int(min(costs)<costs[0])):
            raise ValueError('unexpected traffic or search result')
        if raw:
            compare_raw(row,evaluate(*args,raw=True))
        elif plan:
            flows=compile_orders(fab,SIZE,orders)
            certify(flows,fab,SIZE)
            if row['qps']!=len(flows) or row['input_sha']!=digest(render(fab,flows)):
                raise ValueError('changed schedule')


def comparisons(d):
    for (n,c),g in d.groupby(['ranks','count']):
        for ref,new in combinations(['plain','kitor','best','one','eight','oracle','auto'],2):
            if not {ref,new}<=set(g.mapping):continue
            x=contrast(g,ref,new,RULE,RULE)
            v=g[g.mapping==new]
            yield dict(ranks=n,count=c,**x,switched=int(v.switched.sum()),
                       scored=int(v.candidates.iloc[0]),flat=int((v.distinct==1).sum()))


def timing(d):
    # Excludes packet plan generation and measurement. Solver generation is offline.
    for n,g in d.groupby('ranks'):
        w=int(g.width.iloc[0])
        for seed in sorted(g.seed.unique()):
            f=net_for(int(n)//w,w,int(n)//w,int(seed))
            for method in ('best','auto','one','eight'):
                choose(f,int(seed),method)
                samples=[]
                for _ in range(5):
                    start=thread_time_ns()
                    choose(f,int(seed),method)
                    samples.append(thread_time_ns()-start)
                yield dict(ranks=n,width=w,seed=seed,mapping=method,median_cpu_us=median(samples)/1000)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tags',nargs='+',choices=TAGS,default=TAGS)
    p.add_argument('--raw',action='store_true')
    p.add_argument('--plans',action='store_true')
    p.add_argument('--write',action='store_true')
    p.add_argument('--timing',action='store_true')
    a=p.parse_args()
    if (a.write or a.timing) and tuple(a.tags)!=TAGS:raise ValueError('partial study')
    rows=[]
    index=[]
    tasks=[]
    for name in a.tags:
        file=OUT/f'shards_{name}.csv'
        d=pd.read_csv(file,float_precision='round_trip')
        here=design(name)
        review(d,here,raw=a.raw,plan=a.plans)
        tasks+=here
        rows.append(d)
        info=dict(tag=name,records=len(d),unique=len(d.drop_duplicates(SIGNATURE)),
                  qps=int(d.qps.sum()),net_bytes=int(d['bytes'].sum()),sha=sha(file))
        index.append(info)
        print(info,flush=True)
    d=pd.concat(rows,ignore_index=True)
    review(d,tasks)
    effects=list(comparisons(d))
    print('total signatures',len(d.drop_duplicates(SIGNATURE)),'paired comparisons',len(effects))
    for e in effects:
        if e['target']=='auto':
            print(e['ranks'],e['count'],e['base'],round(e['gain'],2),e['wins'],e['ties'],e['losses'])
    if a.write:
        write_csv(OUT/'shards_receipts.csv',index)
        write_csv(OUT/'shards_contrasts.csv',effects)
    if a.timing:write_csv(OUT/'shards_cost.csv',list(timing(d)))


if __name__=='__main__':main()
