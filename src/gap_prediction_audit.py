"""Recompute training-gap budgets from past notifications and audit each grant."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

from .gap_prediction import RAW,OUT,EXE,FAB,N,ITEMS,SEEDS,SCENES,GUARDS,setup,intervals
from .diagnostics import read
from .lab import render
from .study import digest,sha,write_csv
from .evaluate import check_run
from .recheck import require,effects


def budget(guard,history,truth):
    if guard=='fit':
        return truth
    if guard in ('pin','static'):
        return 0
    if guard=='idle':
        return 1_000_000_000
    if guard=='history' and history:
        return min(history[-4:])
    require(guard in ('nominal','clock','history'),'unknown prediction method')
    return 150000


def train_stats(train,scene,seed,method,announced):
    require(len(train)==1920 and all(r['path']==r['job'] for r in train),'bad training layout')
    require(sum(r['bytes'] for r in train)==4*7*(1<<20)*20,'training volume')
    windows,ends = [],[]
    require(len(announced)==38,'wrong number of predictions')
    for job in range(2):
        x = [r for r in train if r['job']==job]
        t,available,seen = 0,[],[]
        schedule = intervals(scene,seed,job)
        for i in range(120):
            if i and i%6==0:
                gap = schedule[i//6-1]
                expected = budget(GUARDS[method],seen,gap)
                require(announced[job,i]==(t,expected),'incorrect or noncausal budget')
                available.append((t,t+gap,t+expected))
                seen.append(gap)
                t += gap
            phase = x[i*8:i*8+8]
            require(len(phase)==8 and all(r['ready_ns']==t and r['step']==i for r in phase),
                    'barrier mismatch')
            t = max(r['finish_ns'] for r in phase)
        ends.append(t)
        windows.append(available)
    return ends,windows


def grant(x,windows,ends,method):
    p,t = x['path'],x['ready_ns']
    if p>=2 or method in ('pin','iso') or t>=ends[p]:
        return 0,0,0
    match = [(s,b) for a,s,b in windows[p] if a<=t<=s]
    require(len(match)==1 and method!='static','grant during training')
    end,limit = match[0]
    if method=='clock':
        require(x['bytes']*8<=100*(limit-t-5000),'bad bare minimum')
    elif method!='idle':
        # The score is rounded to integer ns in the output record.
        require(0<x['estimate_ns']<=limit-t-5000,'prediction ignored')
    return 1,x['bytes'],int(x['finish_ns']>end)


def audit(scene,seed,method):
    original,flows,policy = setup(scene,seed,method)
    w = RAW/f'{scene}-{seed}-{method}'
    meta = json.loads((w/'manifest.json').read_text())
    checks = check_run(w,dict(meta['summary'],policy=policy,seed=seed),paths=True)
    require(meta['parameters']==dict(policy=policy,seed=seed,stream=digest(render(FAB,flows)),
             topology=digest(FAB.topology()),options=dict(audit=True,timeout=900)),'parameters changed')
    require(checks['observed']==len(flows) and checks['executable']==sha(EXE),'wrong build or topology')
    rows = read(w)
    require(all(r['ack_q']==0 and r['ack_path']==r['ack_seen'] and r['acks']>0
                and r['launch_ns']==r['ready_ns'] for r in rows),'unverified ACK or launch')
    with (w/'notices.csv').open() as f:
        notices = [tuple(map(int,row)) for row in csv.reader(f)]
    require(len(notices)==38,'bad notification count')
    train = rows[N:len(original)]
    ends,windows = train_stats(train,scene,seed,method,{(j,i):(t,b) for j,i,t,b in notices})
    chains = [[x] for x in rows[:N]]
    for x in rows[len(original):]:
        require(8<=x['job']<8+N,'unexpected KV fragment')
        chains[x['job']-8].append(x)
    if method=='iso':
        require(max(ends)<min(x['ready_ns'] for x in rows[:N]),'overlapping isolated reference')
    loans = used = late = 0
    fcts = []
    for i,(req,chain) in enumerate(zip(flows[:N],chains,strict=True)):
        t = req.start_ns
        dst = chain[0]['dst']
        require(sum(x['bytes'] for x in chain)==original[i].size and
                dst in {a.dst for a in req.offers},'KV selection or bytes')
        for step,x in enumerate(chain):
            require((x['step'],x['src'],x['dst'],x['ready_ns'])==(step,req.src,dst,t),'broken stream')
            n,b,over = grant(x,windows,ends,method)
            loans += n
            used += b
            late += over
            t = x['finish_ns']
        fcts.append(t-req.start_ns)
    ports = [(x['src'],x['dst'],x['port'],x['ack_path']) for x in train]
    return dict(scene=scene,seed=seed,method=method,qps=len(flows),
        parent_sha=digest(render(FAB,original)),input_sha=meta['summary']['input_sha'],
        qp_sha=sha(w/'fct.txt'),flow_sha=sha(w/'flows.csv'),notices_sha=sha(w/'notices.csv'),
        ports_sha=digest(str(ports)),binary=checks['executable'],end0=ends[0],end1=ends[1],
        borrowed=loans,borrowed_bytes=used,late=late,kv_bytes=sum(f.size for f in original[:N]),
        acks=sum(r['acks'] for r in rows),nacks=sum(r['nacks'] for r in rows),
        durations_ns=' '.join(map(str,fcts)))


def raw():
    with (RAW/'completed.csv').open() as f:
        completed = list(csv.DictReader(f))
    rows = []
    for job,original in zip(ITEMS,completed,strict=True):
        current = audit(*job)
        require(all(str(current[k])==v for k,v in original.items()),'receipt mismatch')
        rows.append(current)
    return rows


def reduce(rows):
    require([(r['scene'],int(r['seed']),r['method']) for r in rows]==ITEMS,'incomplete matrix')
    d = pd.DataFrame(rows)
    require(d.binary.nunique()==1,'mixed build')
    for k in ('end0','end1','borrowed','borrowed_bytes','late','kv_bytes','qps','seed','acks','nacks'):
        d[k] = d[k].astype('int64')
    x = np.array([list(map(int,s.split())) for s in d.durations_ns])/1000
    require(x.shape==(len(ITEMS),N) and (x>0).all(),'invalid request times')
    require((d.late<=d.borrowed).all() and (d.borrowed_bytes<=d.kv_bytes).all(),'invalid loans')
    d['train_us'] = d[['end0','end1']].max(axis=1)/1000
    d['kv_us'] = x.mean(axis=1)
    d['p95_us'],d['p99_us'] = np.quantile(x,[.95,.99],axis=1)
    d['borrow_pct'] = 100*d.borrowed_bytes/d.kv_bytes
    d['train_limit'] = d.train_us<=1.05*d.groupby(['scene','seed']).train_us.transform('first')
    matches = [('iso',k) for k in GUARDS if k!='iso'] + [(k,'history') for k in GUARDS if k not in ('history','iso')]
    matches.extend((x,y) for x in ('whole','static','pin') for y in ('nominal','clock','exact','idle'))
    contrasts,means = [],[]
    for scene,part in d.groupby('scene',sort=False):
        for method,g in part.groupby('method',sort=False):
            row = dict(scene=scene,method=method,within=int(g.train_limit.sum()))
            for name in ('train_us','kv_us','p95_us','p99_us','borrow_pct','borrowed','late'):
                row[name] = round(g[name].mean(),5)
            means.append(row)
        for m in matches:
            metrics = ['train_us'] if m[0]=='iso' else ['train_us','p95_us','kv_us','p99_us']
            contrasts.extend(effects(part,scene,[m],metrics,['parent_sha','ports_sha','kv_bytes']))
    return means,contrasts


def publish(write=False,verify_raw=False):
    rows = raw() if write or verify_raw else []
    if not write:
        with (OUT/'runs.csv').open() as f:
            stored = list(csv.DictReader(f))
        if verify_raw:
            require(stored==[{k:str(v) for k,v in row.items()} for row in rows],'different raw data')
        rows = stored
    means,contrasts = reduce(rows)
    if write:
        write_csv(OUT/'runs.csv',rows)
    with TemporaryDirectory() as tmp:
        for name,data in [('summary.csv',means),('effects.csv',contrasts)]:
            f = OUT/name
            if write:
                write_csv(f,data)
            else:
                copy = Path(tmp)/name
                write_csv(copy,data)
                require(copy.read_bytes()==f.read_bytes(),'summary mismatch')
    print(pd.DataFrame(means).round(3).to_string(index=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    p.add_argument('--raw',action='store_true')
    args = p.parse_args()
    publish(args.write,args.raw)
