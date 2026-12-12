"""Independently audit an existing SimAI broadcast experiment. Never launches simulations."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from statistics import fmean

import numpy as np

from .lab import Fabric, ROOT
from .study import digest, write_csv
from .evaluate import check_run
from .diagnostics import read


BASE = ROOT/'results/diversity'
TOTAL = 4 * 2**20


@dataclass(frozen=True, order=True)
class Case:
    hosts:int
    spines:int
    chunks:int
    width:int
    depth:int
    policy:str
    seed:int

    @property
    def name(self):
        return (f'n{self.hosts}-k{self.spines}-m4-c{self.chunks}-w{self.width}'
                f'-d{self.depth}-{self.policy}-s{self.seed}')

    def signature(self, stream):
        net = Fabric(self.hosts//8, 8, self.spines)
        conf = dict(stream=stream, topology=digest(net.topology()), seed=self.seed,
                    policy=self.policy, options=dict(audit=True, extra=[self.depth]))
        return digest(json.dumps(conf, sort_keys=True))


def suites():
    def cases(n,k,c,w,d,p,s):
        return {Case(*x) for x in product([n], k, c, w, d, p, s)}
    return dict(
        pilot=cases(64,[4],[16,32],[1,2,4,8,64],[1,2],['fixed','ecmp'],[7751]),
        sweep=cases(64,[1,2,4,8],[8,16,32,64],[1,2,4,8,64],[1],['fixed'],[7751]),
        scale=cases(128,[1,2,4,8],[16,32,64],[1,2,128],[1],['fixed'],[7761]),
        control=cases(128,[1,2,4,8],[96,128],[128],[1],['fixed'],[7761]),
        paired=cases(128,[1,2,4],[32],[1,2],[1],['ecmp','count','fixed'],range(7762,7767)))


def edges(n,chunks,width):
    """Expand the figure-3 exchange rule using full possession sets."""
    def chain(i,c):
        for h in range(width*i,width*(i+1)-1):
            yield h,h+1,c

    for c in range(chunks):
        yield from chain(0,c)
    groups=n//width
    if groups==1:
        return
    have=[set() for i in range(groups)]
    dims=groups.bit_length()-1
    for t in range(dims+chunks-1):
        have[0].add(min(t,chunks-1))
        incoming={}
        for i,s in enumerate(have):
            j=i^(1<<(t%dims))
            if j==0 or not s:
                continue
            c=max(s)
            if c in have[j] or j in incoming:
                raise ValueError('duplicate cubical transfer')
            incoming[j]=c
            yield width*(i+1)-1,width*j,c
            yield from chain(j,c)
        for j,c in incoming.items():
            have[j].add(c)
    if any(len(s)!=chunks for s in have):
        raise ValueError('missing block')


def timeline(case,rows):
    expected=(case.hosts-1)*case.chunks
    if len(rows)!=expected:
        raise ValueError('unexpected number of QPs')
    delivered={}
    send,recv=defaultdict(list),defaultdict(list)
    tx,up,down=Counter(),Counter(),Counter()
    packets=cross=seen=0
    traffic=[]
    for i,(u,v,c) in enumerate(edges(case.hosts,case.chunks,case.width)):
        seen+=1
        r=rows[i]
        n=TOTAL//case.chunks+int(c<TOTAL%case.chunks)
        if (r['id'],r['src'],r['dst'],r['job'],r['step'],r['bytes'])!=(i,u,v,c,i+1,n):
            raise ValueError('different broadcast plan')
        if (v,c) in delivered or (u and (u,c) not in delivered):
            raise ValueError('invalid forwarding')
        ready=delivered.get((u,c),0)
        end=r['finish_ns']
        for queue in (send[u],recv[v]):
            if len(queue)>=case.depth:
                ready=max(ready,queue[-case.depth])
            queue.append(end)
        if not ready==r['ready_ns']==r['launch_ns']<end:
            raise ValueError('payload or NIC slot not respected')
        delivered[v,c]=end
        tx[u]+=n
        p=r['observed']
        route=-1
        if u//8!=v//8:
            cross+=1
            if case.policy=='fixed':
                route=(u//case.width)%case.spines
            if not (0<=p<case.spines and (route<0 or p==route) and r['packets']>=math.ceil(n/9000)):
                raise ValueError('invalid crossing')
            up[u//8,p]+=n
            down[v//8,p]+=n
            packets+=r['packets']
        elif p!=-1 or r['packets']:
            raise ValueError('inconsistent local forwarding')
        if r['path']!=p:
            raise ValueError('observed path differs')
        traffic.append(f'0 {u} {v} {n} {route} {c} {i+1} 0\n')
    if seen!=expected or sum(tx.values())!=TOTAL*(case.hosts-1):
        raise ValueError('incomplete broadcast')
    last=[max(recv[i]) for i in range(1,case.hosts)]
    first=max(delivered[i,0] for i in range(1,case.hosts))
    bound=max(max(tx.values()),TOTAL,max(up.values(),default=0))*.008/100
    if max(bound,max(down.values(),default=0)*.008/100)>max(last)/1000+1e-6:
        raise ValueError('link bound violation')
    return dict(input_sha=digest(''.join(traffic)),bytes=sum(tx.values()),qps=seen,cross=cross,
                cross_bytes=sum(up.values()),cross_packets=packets,span_us=max(last)/1000,
                ideal_us=bound,mean_us=fmean(last)/1000,p95_us=float(np.quantile(last,.95))/1000,
                first_block_us=first/1000)


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load_cases(folder=BASE):
    cases={}
    tags=defaultdict(list)
    for tag,expected in suites().items():
        actual=set()
        for r in read_csv(folder/f'fanout_{tag}.csv'):
            x=Case(*[int(r[k]) if k!='policy' else r[k] for k in Case.__annotations__])
            if x not in expected or x in actual or cases.setdefault(x,r)!=r:
                raise ValueError(f'missing or inconsistent input identity in {tag}')
            actual.add(x)
            tags[x].append(tag)
            if (int(r['total'])!=TOTAL or int(r['bytes'])!=(x.hosts-1)*TOTAL or
                int(r['qps'])!=(x.hosts-1)*x.chunks or
                not all(re.fullmatch('[a-f0-9]{64}', r[k]) for k in ('input_sha','binary','fct_sha'))):
                raise ValueError('wrong broadcast payload or hash')
        if actual!=expected:
            raise ValueError(f'incomplete {tag}')
    if len({r['binary'] for r in cases.values()})!=1:
        raise ValueError('mixed executables')
    return cases,tags


def audit_one(case,r,tags,folder=ROOT/'runs/fanout'):
    work=folder/case.name
    obj=json.loads((work/'manifest.json').read_text())
    sig=case.signature(r['input_sha'])
    if (sig!=obj['input_signature'] or obj['hashes']['fct.txt']!=r['fct_sha']
        or obj['executable_sha']!=r['binary']):
        raise ValueError(f'wrong input or evidence at {work}')
    stats=obj['summary']
    check_run(work,dict(policy=case.policy,seed=case.seed,**stats),paths=True)
    got=timeline(case,read(work))
    packets=got.pop('cross_packets')
    if got.pop('input_sha')!=r['input_sha'] or int(r['pfc_pause'])!=stats['pfc_pause']:
        raise ValueError('changed stream or pause count')
    for k,v in got.items():
        if not math.isclose(float(r[k]), v, rel_tol=1e-12):
            raise ValueError(f'wrong {k} in {work}')
    config=dict(line.split()[:2] for line in (work/'SimAI.conf').read_text().splitlines()
                if len(line.split())>=2)
    if any(config[k]!=val for k,val in dict(CC_MODE='1',PACKET_PAYLOAD_SIZE='9000',
                                             HAS_WIN='1',BUFFER_SIZE='32').items()):
        raise ValueError('different RDMA settings')
    return dict(case=case.name,tags='+'.join(tags),signature=sig,qps=got['qps'],bytes=got['bytes'],
                cross=got['cross'],cross_bytes=got['cross_bytes'],cross_packets=packets,
                pfc_pause=stats['pfc_pause'],fct_sha=r['fct_sha'],binary=r['binary'],
                **{k.split('.')[0].lower()+'_sha':v for k,v in obj['hashes'].items() if k!='fct.txt'})


def summary(cases,tags):
    """Tune independently within each family. Report separate fixed-block paired effects."""
    groups=defaultdict(list)
    for x,r in sorted(cases.items()):
        if 'paired' in tags[x]:
            mode='paired'
        elif set(tags[x])&{'sweep','scale','control'}:
            mode='sweep'
        else:
            continue
        groups[mode,x.hosts,x.spines,x.policy,x.seed,x.width].append((x,r))
    winners=defaultdict(dict)
    for (mode,n,k,p,s,w),items in groups.items():
        x,r=min(items,key=lambda pair:float(pair[1]['span_us']))
        winners[mode,n,k,p,w][s]=(x,r)
    results=[]
    for (mode,n,k,p,w),items in sorted(winners.items()):
        if w==1:
            continue
        before=winners[mode,n,k,p,1]
        if set(before)!=set(items):
            raise ValueError('unpaired contrast')
        def values(source,key):
            return [float(source[s][1][key]) for s in sorted(items)]
        a,b=[values(t,'span_us') for t in (before,items)]
        eff=[(1-j/i)*100 for i,j in zip(a,b)]
        results.append(dict(mode=mode,hosts=n,spines=k,policy=p,width=w,seeds=len(a),
            base_chunks=int(values(before,'chunks')[0]),new_chunks=int(values(items,'chunks')[0]),
            base_us=fmean(a),new_us=fmean(b),reduction_pct=fmean(eff),min_pct=min(eff),
            max_pct=max(eff),wins=sum(v>0 for v in eff),base_first_us=fmean(values(before,'first_block_us')),
            new_first_us=fmean(values(items,'first_block_us')),
            base_cross_bytes=int(fmean(values(before,'cross_bytes'))),
            new_cross_bytes=int(fmean(values(items,'cross_bytes')))))
    return results


def validate_receipts(cases,tags,rows):
    if len(rows)!=len(cases) or len(set(r['signature'] for r in rows))!=len(rows):
        raise ValueError('missing or duplicate simulation signatures')
    if len({r['simai_sha'] for r in rows})!=1:
        raise ValueError('mixed simulator configurations')
    for x,t in zip(sorted(cases),rows):
        r=cases[x]
        if (t['case']!=x.name or t['tags']!='+'.join(tags[x]) or
            t['signature']!=x.signature(r['input_sha']) or t['traffic_sha']!=r['input_sha'] or
            any(str(t[key])!=r[key] for key in ('qps','bytes','cross','cross_bytes','pfc_pause','fct_sha','binary'))):
            raise ValueError('inconsistent audit receipt')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',action='store_true')
    p.add_argument('--write',action='store_true')
    a=p.parse_args()
    if a.write and not a.raw:
        p.error('--write needs --raw')
    cases,tags=load_cases()
    files=[BASE/f'fanout_{s}.csv' for s in ('summary','receipts')]
    table=summary(cases,tags)
    receipts=([audit_one(x,cases[x],tags[x]) for x in sorted(cases)] if a.raw else read_csv(files[1]))
    validate_receipts(cases,tags,receipts)
    for f,records in zip(files,[table,receipts]):
        if a.write:
            write_csv(f,records)
        elif read_csv(f)!=[{k:str(v) for k,v in r.items()} for r in records]:
            raise ValueError(f'check failed for {f}')
    print('table_rows',sum(map(len,tags.values())),'signatures',len(cases),
          'totals',{k:sum(int(r[k]) for r in receipts)
                    for k in ('qps','bytes','cross','cross_bytes','cross_packets','pfc_pause')})


if __name__=='__main__':
    main()
