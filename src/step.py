"""Switch precisely one decision on an identical measured prefix, then drain."""
from __future__ import annotations
import argparse
from itertools import product
from functools import lru_cache
import math
import pandas as pd
from .diagnostics import read,replay,score
from .study import ROOT,parallel,execute,write_csv,sha
from .fabric import demands
from .design import plan
from .evaluate import load,check_run
from .extras import totals,check_keys


driver=ROOT/'bin/SimAIStep'
histories={'count':'rescap','rack+social':'joint+social'}
primary=plan['primary']
spec=primary.specs[0]
topo=spec.fabric()


def select(entries):
    """Four equal windows. First strict (>1 ns) alternative from the midpoint."""
    n=len(entries)
    if not n or n%8 or any(i!=k for k,(i,a,b) in enumerate(entries)):
        raise ValueError('expected contiguous records, multiple of eight')
    result=[]
    for j in range(4):
        part=entries[j*n//4+n//8:(j+1)*n//4]
        idx,x,y=next((r for r in part if r[1]-r[2]>1),part[-1])
        result.append(dict(id=idx,window=j,strict=int(x-y>1),base_forecast=x,step_forecast=y))
    return result


def choose(work,rows,history,target,fabric):
    entries=[]
    def record(i,state,t,src,candidates,d,k):
        paths=[(state.path(src,dst,j),size,pen) for dst,size,pen in candidates
               if target.startswith('joint+') or dst==d for j in range(fabric.spines)]
        ids={p for r,_,_ in paths for e in r for p in state.owners[e]}
        work_left={p:state.remaining(p,t) for p in ids}
        cost={r:sum(score(state,r,sz,target,work_left))+pen for r,sz,pen in paths}
        entries.append((i,cost[state.path(src,d,k)],min(cost.values())))
    replay(work,rows,fabric,history,decision_hook=record)
    return select(entries)


def measure(rows):
    last=rows[-1]
    ready=last['ready_ns']
    old=[r['finish_ns']-ready for r in rows[:-1] if r['finish_ns']>ready]
    own=last['finish_ns']-ready
    return dict(own_us=own/1000,old_us=sum(old)/1000,total_us=(sum(old)+own)/1000,
                alive=len(old),destination=last['dst'],route=last['path'])


def compare(a,b):
    t=a[-1]['ready_ns']
    if len(a)!=len(b):raise ValueError('different requests')
    for i,(x,y) in enumerate(zip(a,b)):
        keys=['src','bytes','ready_ns','id','launch_ns']
        if i<len(a)-1:
            keys+=['dst','port','path','up_n','down_n','rx_n','tx_n']
            if min(x['finish_ns'],y['finish_ns'])<=t:keys+=['finish_ns']
        if any(x[k]!=y[k] for k in keys):raise ValueError(f'history differs at {i}')


def deltas(df):
    pairs=[]
    for (case,seed),pair in df.groupby(['case','seed']):
        a=pair.sort_values('policy').to_dict('records')
        history=a[0]['history']
        if len(a)!=2 or [r['policy'] for r in a]!=['base-'+history,'step-'+history]:
            raise ValueError('bad intervention pair')
        x,y=a
        same=['input_sha','n','history','window','strict','alive']
        if any(x[k]!=y[k] for k in same):raise ValueError('mismatched prefix')
        d=dict(case=case,seed=seed,**{k:x[k] for k in same},receiver_changed=int(x['destination']!=y['destination']),
               route_changed=int(x['route']!=y['route']))
        for key in ['own','old','total','forecast']:
            d[key+'_saved_us']=x[key+'_us']-y[key+'_us']
        if abs(d['own_saved_us']+d['old_saved_us']-d['total_saved_us'])>1e-6:
            raise ValueError('bad total')
        if d['strict'] and (not d['receiver_changed'] and not d['route_changed']):
            raise ValueError('strict improvement but same decision')
        pairs.append(d)
    return pairs


@lru_cache(None)
def reference(history,seed):
    w=ROOT/'runs/primary'/f'v0-s{seed}-{history}'
    rows=read(w)
    return rows,choose(w,rows,history,histories[history],topo)


def items():
    return [(4*j+q,seed,mode+'-'+history) for j,history in enumerate(histories)
            for seed,q,mode in product(primary.seeds,range(4),['base','step'])]


def folder(case,seed,policy):
    return ROOT/'runs/step'/f'v{case}-s{seed}-{policy}'


@lru_cache(None)
def workset(seed):
    return demands(spec,seed)


def trial(case,seed,policy):
    mode,history=policy.split('-',1)
    window=case%4
    primary_rows,targets=reference(history,seed)
    choice=targets[window]
    n=choice['id']+1
    path=folder(case,seed,policy)
    raw=execute(path,topo,workset(seed)[:n],policy,seed,binary=driver,audit=True,timeout=4000)
    rows=read(path)
    predicted=validate(rows,primary_rows,choice,mode)
    return dict(case=case,seed=seed,policy=policy,history=history,window=window,
                strict=choice['strict'],forecast_us=predicted/1e3,**measure(rows),**raw)


def validate(rows,primary_rows,choice,mode):
    n=choice['id']+1
    if len(rows)!=n:raise ValueError('unexpected intervention time')
    # All earlier decisions, including source ports, are identical to the long run.
    compare(primary_rows[:n],rows)
    last=rows[-1]
    predicted=choice[mode+'_forecast']
    if mode=='base':
        if any(last[k]!=primary_rows[n-1][k] for k in ('dst','port','path')):
            raise ValueError('control differs from primary')
    elif abs(last['estimate_ns']+last['external_ns']-predicted)>1.001:
        raise ValueError('unexpected alternative cost')
    return predicted


def audit():
    table=ROOT/'results/step.csv'
    df=pd.read_csv(table)
    check_keys(df,items())
    evidence=[]
    for (i,s),batch in df.groupby(['case','seed']):
        pair=[]
        for r in batch.to_dict('records'):
            path=folder(i,s,r['policy'])
            evidence.append(check_run(path,r,True))
            data=read(path)
            mode,hist=r['policy'].split('-',1)
            prior,picks=reference(hist,s)
            choice=picks[i%4]
            predicted=validate(data,prior,choice,mode)
            if (hist!=r['history'] or choice['window']!=r['window'] or choice['strict']!=r['strict'] or
                abs(predicted/1000-r['forecast_us'])>1e-7):
                raise ValueError('wrong prefix or decision score')
            if any(not math.isclose(v,r[k],rel_tol=1e-11,abs_tol=1e-8) for k,v in measure(data).items()):
                raise ValueError('step outcomes')
            pair.append(data)
        compare(*pair)
    record=totals('step',evidence)
    write_csv(ROOT/'results/audit/step.csv',[dict(**record,table_sha=sha(table))])
    write_csv(ROOT/'results/step_deltas.csv',deltas(df))
    print(record,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--verify-only',action='store_true')
    a=parser.parse_args()
    load('primary')
    if not a.verify_only:
        parallel(items(),trial,a.workers,ROOT/'results/step.csv')
    audit()
