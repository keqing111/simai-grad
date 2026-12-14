"""Check parallel release schedules, replay and end-to-end network costs."""
import argparse
import csv
import gzip
from heapq import heapreplace
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

from .diagnostics import read
from .ready_kv_parallel import (OUT,RAW,N,ITEMS,SERVICE,SHAPES,SEEDS,ALL,POLICY,trial,location,
                                launches,inputs,require,sha)
from .ready_kv_audit import verify_scores,load_csv,key_of
from .ready_kv import OUT as BASE
from .study import write_csv
from .recheck import effects

SERIAL = {'s3':'split','s4':'own','s5':'free'}


def key(r):
    return (int(r['p']),r['shape'],int(r['seed']),r['method'])


def heap_launch(ready,p,service):
    require(p>0 and service>=0,'invalid capacity')
    queue = [(0,i) for i in range(p)]
    output = []
    for t in ready:
        end,lane = queue[0]
        commit = max(t,end)+service
        heapreplace(queue,(commit,lane))
        output.append(commit)
    return output


def extract():
    data,times = [],[]
    for job,expected in zip(ITEMS,load_csv(RAW/'parallel/runlist.csv'),strict=True):
        r = trial(*job,reuse=True)
        require({k:str(v) for k,v in r.items()}==expected,'modified receipt')
        p,a,s,m = job
        spec,_,orig,_,_ = inputs('base',a,s)
        w = location(*job)
        rows = read(w)
        verify_scores(spec.fabric(),0,POLICY[m],rows,(w/'reference/traffic.txt').read_text().splitlines())
        fields = lambda k:' '.join(str(x[k]) for x in rows)
        times.append(dict(p=p,shape=a,seed=s,method=m,ready_ns=' '.join(str(f.start_ns) for f in orig),
                          launch_ns=fields('launch_ns'),finish_ns=fields('finish_ns'),payload=fields('bytes')))
        data.append(dict(r,packets=sum(x['packets'] for x in rows)))
    return data,times


def original():
    base = {}
    with gzip.open(BASE/'requests.csv.gz','rt') as file:
        for x,r in zip(load_csv(BASE/'trials.csv'),csv.DictReader(file),strict=True):
            require(key_of(x)==key_of(r),'missing serial pair')
            c,a,s,m = key_of(x)
            if c in SERIAL and m==SERIAL[c]:
                base[1,a,s,m] = (dict(x,p=1,service=SERVICE[m]),dict(r,p=1))
    require(set(base)=={(1,a,s,m) for a in SHAPES for s in SEEDS for m in ALL},'bad serial control')
    return base


def derive(data,times):
    require([key(x) for x in data]==[key(x) for x in times]==ITEMS,'wrong grid')
    base = original()
    rows = []
    for job,(r,t) in [*base.items(),*zip(ITEMS,zip(data,times,strict=True),strict=True)]:
        p,a,s,m = job
        b,u = base[1,a,s,m]
        require(all(str(r[k])==str(b[k]) for k in
                ('parent_sha','cache_sha','binary','reference','service','offset','checked')),
                'changed inputs')
        require(t['ready_ns']==u['ready_ns'] and int(r['checked'])==N,'changed order')
        ready,launch,finish,payload = (np.array(list(map(int,t[k].split())),dtype=np.int64) for k in
                    ('ready_ns','launch_ns','finish_ns','payload'))
        require(all(x.shape==(N,) for x in [ready,launch,finish,payload]) and
                (np.diff(ready)>=0).all() and ready[0]==0,'invalid timeline')
        require(launch.tolist()==heap_launch(ready,p,SERVICE[m])==launches(ready,p,SERVICE[m]),
                'invalid dispatch times')
        require((finish>launch).all() and int(r['bytes'])==payload.sum() and (payload>0).all(),
                'changed completion')
        fct = (finish-ready)/1000.
        require(abs(fct.mean()-float(r['mean_us']))<1e-8,'wrong mean')
        post = (finish-launch).mean()/1000
        if p!=1:
            require(abs(post-float(r['post_us']))<1e-8,'wrong wire time')
        else:
            require(abs(np.quantile(fct,.95)-float(r['p95_us']))<1e-8,'changed baseline')
        rows.append(dict(p=p,shape=a,seed=s,method=m,mean_us=fct.mean(),p95_us=np.quantile(fct,.95),
                         p99_us=np.quantile(fct,.99),wait_us=(launch-ready).mean()/1000,post_us=post,
                         bytes=int(r['bytes']),parent_sha=r['parent_sha'],packets=int(r['packets'])))
    frame = pd.DataFrame(rows)
    means,all_effects = [],[]
    for (p,a),g in frame.groupby(['p','shape']):
        for m,h in g.groupby('method'):
            require(set(h.seed)==set(SEEDS) and len(h)==len(SEEDS),'missing paired seed')
            avg = {k:round(float(h[k].mean()),6) for k in
                   ('mean_us','p95_us','p99_us','wait_us','post_us','bytes')}
            means.append(dict(p=p,shape=a,method=m,**avg))
        all_effects.extend(effects(g,f'{a}-p{p}',[('split','own'),('split','free'),('own','free')],
                           ['mean_us','p95_us','p99_us','bytes','wait_us','post_us'],['parent_sha']))
    return {'means.csv':means,'effects.csv':all_effects}


def report(raw=False,write=False):
    if raw or write:
        data,times = extract()
    if write:
        OUT.mkdir(exist_ok=True,parents=True)
        write_csv(OUT/'trials.csv',data)
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/'requests.csv'
            write_csv(dest,times)
            (OUT/'requests.csv.gz').write_bytes(gzip.compress(dest.read_bytes(),mtime=0))
    trials = load_csv(OUT/'trials.csv')
    with gzip.open(OUT/'requests.csv.gz','rt') as fp:
        requests = list(csv.DictReader(fp))
    if raw or write:
        for f,s in [(data,trials),(times,requests)]:
            require([{k:str(v) for k,v in r.items()} for r in f]==s,'not raw result')
    summary = derive(trials,requests)
    with TemporaryDirectory() as tmp:
        for name,table in summary.items():
            t = Path(tmp)/name
            write_csv(t,table)
            if write:
                (OUT/name).write_bytes(t.read_bytes())
            require(t.read_bytes()==(OUT/name).read_bytes(),'changed '+name)
    manifest = ''.join(f'{sha(OUT/k)}  {k}\n' for k in ['trials.csv','requests.csv.gz',*summary,
                        '../kv/trials.csv','../kv/requests.csv.gz'])
    if write:
        (OUT/'SHA256SUMS').write_text(manifest)
    require((OUT/'SHA256SUMS').read_text()==manifest,'checksum failure')
    print('parallel online and replay pairs',len(trials),'requests',N*len(trials),
          'packets',sum(int(x['packets']) for x in trials),'pause',sum(int(x['pfc']) for x in trials))
    print(pd.DataFrame(summary['means.csv']).round(3).to_string(index=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',action='store_true')
    p.add_argument('--write',action='store_true')
    report(**vars(p.parse_args()))
