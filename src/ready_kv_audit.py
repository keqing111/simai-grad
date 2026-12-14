"""Validate 256-endpoint live KV decisions from raw runs or published timings."""
import argparse
import csv
import gzip
import re
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd

from .ready_kv import (RAW,OUT,N,HISTORY,SEEDS,SHAPES,ITEMS,EXTRA_ITEMS,CONFIG,
                       POLICY,SERVICE,trial,inputs,location)
from .diagnostics import Active,score,read
from .recheck import require,effects
from .study import sha,write_csv

KEYS = ('scene','shape','seed','method')
ALL_JOBS = ITEMS+EXTRA_ITEMS


def veto_count(candidates,endpoint_cost,full_cost):
    """Exact screen for the primary minimum. Ties cannot be discarded."""
    best,skipped = float('inf'),0
    for dst,_ in sorted(candidates.items(),key=lambda pair:endpoint_cost[pair[0]]):
        require(endpoint_cost[dst]<=min(full_cost[dst])+1e-4,'bad lower bound')
        if endpoint_cost[dst]>best+1e-4:
            skipped+=1
        else:
            best = min(best,min(full_cost[dst]))
    require(abs(best-min(min(x) for x in full_cost.values()))<1e-4,'screen lost optimum')
    return skipped


def verify_scores(topo,lag,policy,rows,traffic):
    """Replay per-member service rather than subtracting virtual link clocks."""
    state = Active(topo)
    members = state.owners
    endpoint = policy.split('+')[0]
    sacrificed = pruned = 0
    require(len(traffic)==len(rows),'decision count')
    for i,(row,line) in enumerate(zip(rows,traffic,strict=True)):
        _,src,_,_,_,_,_,_,*rest = map(int,line.split())
        opts = list(zip(rest[::3],rest[1::3],rest[2::3],strict=True))
        t = row['launch_ns']
        state.before(t)
        dst,k = row['dst'],row['path']
        require(i==row['id'] and src==row['src'] and 0<=k<topo.spines and
                (dst,row['bytes'],0) in opts,'invalid released transmission')
        path = state.path(src,dst,k)
        counts = [len(members[e]) for e in path]
        require(counts==[row[x+'_n'] for x in ('tx','up','down','rx')],'active state mismatch')
        if endpoint=='joincap':
            def order(o):
                d,b,_ = o
                return b+sum(min(b,state.size[j]) for j in members['R',d])
            require(min(opts,key=order)[0]==dst,'split receiver mismatch')
        elif endpoint=='rack':
            def rack(o):
                d = o[0]
                return len(members['R',d]),sum(len(members['D',d//8,p]) for p in range(4))
            require(min(opts,key=rack)[0]==dst,'rack receiver mismatch')
        else:
            require(endpoint=='joint','unsupported policy')
        plans = [(state.path(src,d,s),b) for d,b,_ in opts if endpoint=='joint' or d==dst
                 for s in range(topo.spines)]
        ids = {j for p,_ in plans for e in p for j in members[e]}
        left = {j:state.remaining(j,t) for j in ids}
        chosen = score(state,path,row['bytes'],policy,left)
        require(max(abs(a-row[b]) for a,b in zip(chosen,('estimate_ns','external_ns')))<=.501,
                'reported score mismatch')
        estimates = [score(state,p,b,policy,left) for p,b in plans]
        best = min(sum(x) for x in estimates)
        require(abs(sum(chosen)-best)<1e-4,'non-minimal primary score')
        if policy=='joint+social' and len(opts)==4:
            sacrificed+=int(chosen[0]>min(x[0] for x in estimates)+1e-4)
            candidates = {d:b for d,b,_ in opts}
            bounds = {d:sum(score(state,(('T',src),('R',d)),b,policy,left))
                      for d,b in candidates.items()}
            costs = {d:[sum(x) for x in estimates[4*j:4*j+4]] for j,d in enumerate(candidates)}
            pruned+=veto_count(candidates,bounds,costs)
        state.accept(dict(row,ready_ns=t,finish_ns=row['finish_ns']+lag),path)
    return dict(sacrificed=sacrificed,pruned=pruned)


def raw_entry(key):
    scene,shape,seed,method = key
    info = trial(*key,reuse=True)
    w = location(*key)
    spec = inputs(scene,shape,seed)[0]
    rows = read(w)
    evidence = verify_scores(spec.fabric(),spec.lag_ns,POLICY[method],rows,
                             (w/'reference/traffic.txt').read_text().splitlines())
    info.update(evidence if method=='free' else dict(sacrificed=-1,pruned=-1))
    tie_times = {r['launch_ns'] for r in rows}&{r['finish_ns'] for r in rows}
    info['probe_ties'] = len(tie_times) if spec.service_ns else 0
    info['order_sha'] = (sha(w/'ordering/event_order.txt') if info['probe_ties'] else '-')
    cpu = np.loadtxt(w/'schedule_ns.txt',dtype=np.int64,ndmin=1)
    require(len(cpu)==N and (cpu>=0).all(),'invalid CPU samples')
    info.update(cpu_median_ns=float(np.median(cpu)),cpu_p95_ns=float(np.quantile(cpu,.95)),
                cpu_mean_ns=float(cpu.mean()),packets=sum(x['packets'] for x in rows))
    encode = lambda k:' '.join(str(x[k]) for x in rows)
    return info,dict(**dict(zip(KEYS,key)),ready_ns=encode('ready_ns'),launch_ns=encode('launch_ns'),
                     finish_ns=encode('finish_ns'),payload=encode('bytes'))


def load_csv(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def raw_data():
    table,requests = [],[]
    receipts = load_csv(RAW/'runlist.csv')+load_csv(RAW/'service.csv')
    for j,(key,expected) in enumerate(zip(ALL_JOBS,receipts,strict=True),1):
        info,request = raw_entry(key)
        require(all(str(info[k])==v for k,v in expected.items()),'changed raw record')
        table.append(info)
        requests.append(request)
        if j%24==0:
            print('verified',j,'online and replay pairs',flush=True)
    return table,requests


def key_of(row):
    return row['scene'],row['shape'],int(row['seed']),row['method']


def launch_times(ready,service):
    last = 0
    result = []
    for start in ready:
        last = max(int(start),last)+service
        result.append(last)
    return np.array(result,dtype=np.int64)


def timing(row,info):
    def decode(k):
        x = np.array(list(map(int,row[k].split())),dtype=np.int64)
        require(x.shape==(N,),'wrong timing dimensions')
        return x
    ready,launch,finish,payload = map(decode,('ready_ns','launch_ns','finish_ns','payload'))
    require(ready[0]==0 and ready[-1]>0 and (np.diff(ready)>=0).all(),'time ordering')
    require((payload>0).all() and (payload%256==0).all() and payload.sum()==int(info['bytes']),
            'changed payload')
    require((launch==launch_times(ready,SERVICE.get(info['scene'],0))).all()
            and (finish>launch).all(),'incorrect service queue')
    ties = len(set(launch)&set(finish)) if info['scene'] in SERVICE else 0
    require(ties==int(info['probe_ties']) and
            (re.fullmatch('[0-9a-f]{64}',info['order_sha']) if ties else info['order_sha']=='-'),
            'missing probe record')
    fct = finish-ready
    for k,value in [('mean_us',(fct/1000).mean()),('p95_us',np.quantile(fct/1000,.95)),
                    ('p99_us',np.quantile(fct/1000,.99))]:
        require(abs(float(info[k])-value)<1e-8,'timing statistics')
    return fct,dict(wait_us=(launch-ready).mean()/1000,wait95_us=np.quantile(launch-ready,.95)/1000,
                    span_us=ready[-1]/1000,post_us=(finish-launch).mean()/1000)


def verify(table,requests):
    require(list(map(key_of,table))==list(map(key_of,requests))==ALL_JOBS,'incomplete grid')
    observed,source,cache = {},{},{}
    timeline = {}
    metrics = []
    for row,r in zip(table,requests,strict=True):
        c,a,s,m = key_of(row)
        for k in ('parent_sha','cache_sha','input_sha','flow_sha','qp_sha','binary','reference'):
            require(re.fullmatch('[0-9a-f]{64}',row[k]) is not None,'invalid digest')
        require(int(row['checked'])==N and int(row['packets'])>=N and int(row['pfc'])>=0,'bad audit')
        require(0<=int(row['changed'])<=N and 0<=int(row['ties'])<=N and
                0<=int(row['excess'])<=N,'bad LRU counters')
        require(0<int(row['min_bytes'])<=int(row['bytes'])<=int(row['uncached']),
                'invalid byte accounting')
        if m=='free':
            require(0<=int(row['sacrificed'])<=N and 0<=int(row['pruned'])<=N*3,'bad diagnostics')
        else:
            require(int(row['sacrificed'])==int(row['pruned'])==-1,'unexpected diagnostic')
        if m in ('rack','tied'):
            require(int(row['excess'])==0 and int(row['min_bytes'])==int(row['bytes']),
                    'exceeded minimum')
        lower = HISTORY+500*(s-SEEDS[0])
        require(lower<=int(row['offset'])<=lower+500-N,'window overlap')
        stamp = (row['parent_sha'],row['offset'],row['uncached'],r['ready_ns'])
        require(source.setdefault((a,s),stamp)==stamp,'unpaired request stream')
        depth = CONFIG[c][0] if c in CONFIG else 32
        require(cache.setdefault((a,s,depth,m in ('rack','tied')),row['cache_sha'])==row['cache_sha'],
                'unpaired cache')
        sig = s,row['input_sha'],POLICY[m],SERVICE.get(c,0),CONFIG[c][1] if c in CONFIG else 0
        require(observed.setdefault(sig,row['flow_sha'])==row['flow_sha'],'same input diverged')
        fct,diag = timing(r,row)
        timeline[c,a,s,m] = fct
        metrics.append(dict(**row,**diag))
    d = pd.DataFrame(metrics)
    require(d.binary.nunique()==1 and d.reference.nunique()==1,'mixed builds')
    for name in ('seed','bytes','mean_us','p95_us','p99_us','cpu_median_ns','cpu_p95_ns','cpu_mean_ns',
                 'uncached','changed','excess','ties','min_bytes','offset','checked','pfc','packets',
                 'sacrificed','pruned'):
        d[name] = pd.to_numeric(d[name])
    return d,timeline


def summaries(table,requests):
    d,timeline = verify(table,requests)
    full = []
    for row in d.to_dict('records'):
        c,a,s,m = key_of(row)
        row['origin'] = c
        row['gain_bytes_pct'] = (1-row['bytes']/row['uncached'])*100
        if c not in ('s3','s5'):
            full.append(row)
        if c in ('s3','s5') or (c=='s4' and m=='own'):
            full.append(dict(row,scene='cost'))
    logical = pd.DataFrame(full)
    means,contrasts,gates = [],[],[]
    for (c,a),g in logical.groupby(['scene','shape'],sort=False):
        for m,group in g.groupby('method',sort=False):
            require(len(group)==len(SEEDS) and group.seed.is_unique,'missing method')
            avg = dict(scene=c,shape=a,method=m)
            for k in ('mean_us','p95_us','p99_us','bytes','changed','excess','ties','gain_bytes_pct',
                      'cpu_mean_ns','cpu_median_ns','cpu_p95_ns','wait_us','wait95_us','post_us','span_us'):
                avg[k] = round(float(group[k].mean()),6)
            avg['sacrifice_pct'] = round(float(group.sacrificed.mean())*100/N,6) if m=='free' else ''
            avg['skip_pct'] = round(float(group.pruned.mean())*100/(4*N),6) if m=='free' else ''
            means.append(avg)
        pairs = [('split','own')]+[(m,'free') for m in g.method.unique() if m!='free']
        if c=='base':
            pairs.append(('rack','tied'))
        local = {}
        for r in effects(g,c,pairs,('mean_us','p95_us','p99_us','bytes'),
                         ['parent_sha','offset','uncached']):
            old,new = r['base'],r['new']
            x,y = [np.stack([timeline[t.origin,a,t.seed,m] for t in
                      g[g.method==m].sort_values('seed').itertuples()]) for m in (old,new)]
            local[old,new,r['metric']] = r
            contrasts.append(dict(shape=a,**r,hurt10_pct=round(float(np.mean(y*10>x*11))*100,6),
                                  help10_pct=round(float(np.mean(y*10<x*9))*100,6)))
        def value(old,k='mean_us',metric='reduction',new='free'):
            return local[old,new,k][metric]
        main = all(value(m)>=target and value(m,metric='wins')>=5
                   for m,target in [('split',3),('own',1)])
        side = all(value(m,'p95_us')>=-3 and value(m,'bytes')>=-2 for m in ('split','own'))
        gates.append(dict(scene=c,shape=a,vs_split=value('split'),vs_own=value('own'),
                          own_vs_split=value('split',new='own'),wins_split=value('split',metric='wins'),
                          wins_own=value('own',metric='wins'),gain_pass=int(main),side_pass=int(side),
                          passes=int(main and side)))
    return {'means.csv':means,'effects.csv':contrasts,'gates.csv':gates}


def report(write=False,raw=False):
    if write or raw:
        table,req = raw_data()
    if write:
        OUT.mkdir(exist_ok=True,parents=True)
        write_csv(OUT/'trials.csv',table)
        with TemporaryDirectory() as tmp:
            f = Path(tmp)/'requests.csv'
            write_csv(f,req)
            (OUT/'requests.csv.gz').write_bytes(gzip.compress(f.read_bytes(),mtime=0))
    saved = load_csv(OUT/'trials.csv')
    with gzip.open(OUT/'requests.csv.gz','rt') as fp:
        times = list(csv.DictReader(fp))
    if raw or write:
        require(saved==[{k:str(v) for k,v in row.items()} for row in table] and
                times==[{k:str(v) for k,v in row.items()} for row in req],'modified tables')
    out = summaries(saved,times)
    with TemporaryDirectory() as tmp:
        for name,data in out.items():
            path = Path(tmp)/name
            write_csv(path,data)
            if write:
                (OUT/name).write_bytes(path.read_bytes())
            require(path.read_bytes()==(OUT/name).read_bytes(),'changed '+name)
    manifest = ''.join(f'{sha(OUT/name)}  {name}\n' for name in ['trials.csv','requests.csv.gz',*out])
    if write:
        (OUT/'SHA256SUMS').write_text(manifest)
    require((OUT/'SHA256SUMS').read_text()==manifest,'wrong checksums')
    print('KV online and replay pairs',len(saved),'requests',len(saved)*N,
          'PFC',sum(int(x['pfc']) for x in saved),'packets',sum(int(x['packets']) for x in saved))
    print(pd.DataFrame(out['gates.csv']).to_string(index=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',action='store_true')
    p.add_argument('--write',action='store_true')
    report(**vars(p.parse_args()))
