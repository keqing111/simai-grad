"""Read-only verification of completed MoE experiments. No simulator calls."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import json
import math
import re

import numpy as np

from .lab import Fabric, ROOT
from .study import digest, metrics, sha, verify_fct, write_csv

BASE = ROOT/'results/diversity'
RUNS = ROOT/'runs/exchange'


@dataclass(frozen=True, order=True)
class Case:
    hosts: int
    shape: str
    low: int
    buffer: int
    seed: int
    policy: str

    @property
    def name(self):
        head='' if self.buffer==32 else f'b{self.buffer}-'
        return f'{head}h{self.hosts}-{self.shape}-t64-r{self.low}-s{self.seed}-{self.policy}'

    def signature(self,stream):
        leaves=self.hosts//8
        links=tuple((i,i%4) for i in range(leaves)) if self.low<100 else ()
        topo=Fabric(leaves,8,4,slow_links=links,reduced=self.low)
        opts={'audit':True}
        if self.buffer!=32:
            opts['buffer_mib']=self.buffer
        policy=self.policy if self.policy in ('count','ecmp') else 'fixed'
        params=dict(stream=stream,topology=digest(topo.topology()),seed=self.seed,
                    policy=policy,options=opts)
        return digest(json.dumps(params,sort_keys=True))


def suites(include_large=False):
    def grid(n,shapes,lows,buf,seeds,policies):
        return {Case(n,s,r,buf,i,p) for s,r,i,p in product(shapes,lows,seeds,policies.split())}
    small=('moe','flat')
    skew=('moe','hot')
    lo=range(5511,5514)
    hi=range(5571,5579)
    d=dict(
        dev=grid(64,small,[25,100],32,lo,
                 'ecmp count rail greedy equal avoid min quota min-lane quota-lane'),
        test=grid(64,small,[25],32,lo,'paired paired-split avoid-lane'),
        validate=grid(128,skew,[25,50],128,hi,'count greedy min quota paired paired-split avoid-lane'),
        stress=grid(128,skew,[25,50],32,hi,'count greedy paired'),
        scale=grid(128,skew,[25,50],128,hi,'avoid equal ecmp'))
    if include_large:
        d['large']=grid(256,skew,[25,50],128,range(5601,5605),'count avoid paired-split min quota')
    return d


@lru_cache(maxsize=24)
def matrix(n,shape,seed):
    """Replay only the source PRNGs. Sort all experts instead of using argpartition."""
    def rng(k):
        return np.random.default_rng(np.random.SeedSequence([seed,k]))
    stream=rng(5301)
    hot=int(rng(5302).integers(n//8)) if shape=='hot' else -1
    out=[]
    for u in range(n):
        if shape=='flat':
            count=[512//(n//8)]*(n//8)
        else:
            race=stream.exponential(size=(64,n))
            if hot>=0:
                race[:,hot*8:hot*8+8]/=1.6
            ranks=np.argsort(race,axis=1)[:,:8]
            count=np.bincount((ranks//8).ravel(),minlength=n//8)
        for j,copies in enumerate(count):
            if copies and u//8!=j:
                out.append((u,8*j+u%8,int(copies)*8192))
    rng(5303).shuffle(out)
    return tuple(out)


@lru_cache(maxsize=8192)
def proportions(rule,leaves,low,i,j,lane):
    """Integer numerators, with a common denominator equal to their sum."""
    mode=rule.removesuffix('-lane')
    slow={i,j}
    free=4-len(slow)
    if low==100 or mode=='equal':
        w=[1]*4
    elif mode=='min':
        w=[low if k in slow else 100 for k in range(4)]
    elif mode=='quota':
        w=[low*free if k in slow else 300+low-len(slow)*low for k in range(4)]
    elif mode=='paired-split' and i==j:
        num=(leaves-1)*low
        den=(leaves//4-1)*(300+low)
        w=[3*num if k==i else den-num for k in range(4)]
    elif mode in ('avoid','paired-split'):
        w=[int(k not in slow) for k in range(4)]
    else:
        raise ValueError('unknown policy')
    if rule.endswith('-lane'):
        den=sum(w)
        bounds=[8*sum(w[:k]) for k in range(5)]
        w=[max(0,min(y,(lane+1)*den)-max(x,lane*den)) for x,y in zip(bounds,bounds[1:])]
    return tuple(w)


def paired_path(case,a,b,lane):
    if case.low==100:
        return lane%4
    fast=sorted(set(range(4))-{a%4,b%4})
    if len(fast)==2:
        return fast[lane%2]
    leaves=case.hosts//8
    groups=leaves//4-1
    total=8*(leaves-1)*case.low//(300+case.low)
    index=((b-a)%leaves)//4-1
    boundary=total*(index+1)//groups
    offset=(lane+index)%8
    if offset<boundary-total*index//groups:
        return a%4
    return fast[(index*8+offset-boundary)%3]


def verify_policy(case,messages,mapping):
    """Check whole-QP placement and all split sizes using exact integer arithmetic."""
    if len(mapping)!=len(messages):
        raise ValueError('logical demand count')
    policy=case.policy
    up,down=Counter(),Counter()
    if policy=='greedy':
        messages=sorted(messages,key=lambda t:-t[2])
    for u,v,n in messages:
        a,b=u//8,v//8
        lane=(u%8+a+b)%8
        plan=mapping.get((u,v),{})
        if sum(plan.values())!=n or any(p not in range(4) or size<=0 for p,size in plan.items()):
            raise ValueError('different message or invalid path')
        if policy in ('ecmp','count','paired','rail','greedy'):
            if len(plan)!=1:
                raise ValueError('whole-message policy fragmented a message')
            path=next(iter(plan))
            if policy in ('greedy','count'):
                delta=n if policy=='greedy' else 1
                def key(k):
                    x=(up[a,k]+delta)*(100//case.low if k==a%4 else 1)
                    y=(down[b,k]+delta)*(100//case.low if k==b%4 else 1)
                    tie=(k-u-a-b)%4 if policy=='greedy' else 0
                    return max(x,y),x+y,tie
                if key(path)!=min(map(key,range(4))):
                    raise ValueError('suboptimal choice at admission')
                up[a,path]+=delta
                down[b,path]+=delta
            elif policy=='paired' and path!=paired_path(case,a,b,lane):
                raise ValueError('incorrect paired rail')
            elif policy=='rail' and path!=lane%4:
                raise ValueError('incorrect static rail')
        else:
            w=proportions(policy,case.hosts//8,case.low,a%4,b%4,lane)
            den=sum(w)
            enlarged=[]
            unrounded=[]
            for k,weight in enumerate(w):
                floor,remainder=divmod(n*weight,den)
                extra=plan.get(k,0)-floor
                if extra not in (0,1) or (extra and not remainder):
                    raise ValueError('incorrect fractional allocation')
                (enlarged if extra else unrounded).append(remainder)
            if min(enlarged,default=den)<max(unrounded,default=0):
                raise ValueError('incorrect rounding priority')


def timeline(case,messages,rows):
    tx,rx,origin,target,up,down,finish=[Counter() for _ in range(7)]
    plan=defaultdict(dict)
    traffic=[]
    packets=0
    for i,row in enumerate(rows):
        u,v,size,p=(row[k] for k in ('src','dst','bytes','observed'))
        if (row['id']!=i or row['ready_ns'] or row['launch_ns'] or row['finish_ns']<=0
                or row['path']!=p or p in plan[u,v] or row['packets']<(size+8999)//9000):
            raise ValueError('invalid QP or packet observation')
        desired=-1 if case.policy in ('count','ecmp') else p
        traffic.append(f'0 {u} {v} {size} {desired} -1 0 0\n')
        plan[u,v][p]=size
        finish[u,v]=max(finish[u,v],row['finish_ns'])
        packets+=row['packets']
        tx[u]+=size
        rx[v]+=size
        origin[u//8]+=size
        target[v//8]+=size
        up[u//8,p]+=size
        down[v//8,p]+=size
    if list(plan)!=[(u,v) for u,v,n in messages]:
        raise ValueError('inconsistent message order')
    verify_policy(case,messages,plan)
    times=np.array(list(finish.values()))/1000
    access=max(max(rx.values()),max(tx.values()))*.008/100
    total=max(max(origin.values()),max(target.values()))*.008/(300+case.low)
    trunk=max(n*.008/(case.low if p==leaf%4 else 100)
              for c in (up,down) for (leaf,p),n in c.items())
    return dict(logical=len(plan),bytes=sum(tx.values()),qp_count=len(rows),checked=len(rows),
                packets=packets,ideal_us=max(total,access),planned_bound_us=max(trunk,access),
                cct_us=float(times.max()),mean_us=float(times.mean()),
                p95_message_us=float(np.quantile(times,.95)),
                rx_skew=case.hosts*max(rx.values())/sum(rx.values()),
                input_sha=digest(''.join(traffic)),logical_sha=digest(json.dumps(messages)))

def read_table(name):
    with (BASE/f'exchange_{name}.csv').open() as fp:
        return list(csv.DictReader(fp))


def load_tables(include_large):
    tables={}
    paired={}
    for tag,expected in suites(include_large).items():
        found=set()
        for r in read_table(tag):
            c=Case(int(r['hosts']),r['shape'],int(r['low']),int(r['buffer_mib']),int(r['seed']),r['policy'])
            if c in tables or c not in expected or int(r['tokens'])!=64:
                raise ValueError(f'invalid row {tag} {c}')
            found.add(c)
            key=c.hosts,c.shape,c.seed
            logical=tuple(r[k] for k in ('logical','logical_sha','bytes','rx_skew'))
            if paired.setdefault(key,logical)!=logical:
                raise ValueError('unpaired logical demands')
            if any(not re.fullmatch(r'[a-f0-9]{64}',r[k]) for k in
                   ('input_sha','logical_sha','executable','qp_sha')):
                raise ValueError('missing evidence hash')
            qp=int(r['qp_count'])
            times=[float(r[k]) for k in ('mean_us','p95_message_us','cct_us','ideal_us','planned_bound_us')]
            if (not 0<int(r['logical'])<=qp<=4*int(r['logical']) or int(r['checked'])!=qp
                    or not all(math.isfinite(t) and t>0 for t in times)
                    or times[2]<max(times) or times[3]>times[4]+1e-6):
                raise ValueError('invalid table metric')
            tables[c]=r
        if found!=expected:
            raise ValueError(f'incomplete {tag}')
    if len({v['executable'] for v in tables.values()})!=1:
        raise ValueError('mixed builds')
    return tables


def receipt_key(case,row):
    return dict(case=case.name,signature=case.signature(row['input_sha']),
                table_sha=digest(json.dumps(row,sort_keys=True)),logical_sha=row['logical_sha'],
                traffic_sha=row['input_sha'],fct_sha=row['qp_sha'],binary=row['executable'],
                qps=int(row['qp_count']),bytes=int(row['bytes']),pfc=int(row['pfc_pause']),
                drops=int(row['drops']))


def audit_one(case,row):
    work=RUNS/case.name
    record=receipt_key(case,row)
    obj=json.loads((work/'manifest.json').read_text())
    if (record['signature']!=obj['input_signature'] or
        digest(json.dumps(obj['parameters'],sort_keys=True))!=record['signature'] or
        obj['executable_sha']!=record['binary']):
        raise ValueError('wrong inputs or build')
    hashes=obj['hashes']
    for filename in ('flows.csv','fct.txt','pfc.txt','traffic.txt','topo.txt','SimAI.conf'):
        if hashes[filename]!=sha(work/filename):
            raise ValueError(f'damaged {work}/{filename}')
    if (hashes['traffic.txt']!=record['traffic_sha'] or hashes['fct.txt']!=record['fct_sha']
            or hashes['topo.txt']!=obj['parameters']['topology']):
        raise ValueError(f'wrong hash in {work}')
    config=(work/'SimAI.conf').read_text()
    required={'CC_MODE 1','PACKET_PAYLOAD_SIZE 9000','HAS_WIN 1',f'BUFFER_SIZE {case.buffer}'}
    if not required.issubset(config.splitlines()):
        raise ValueError('wrong network settings')
    with (work/'flows.csv').open() as fp:
        rows=sorted([{k:int(v) for k,v in r.items()} for r in csv.DictReader(fp)],key=lambda r:r['id'])
    verify_fct(work,rows)
    m=metrics(rows)
    with (work/'pfc.txt').open() as fp:
        m['pfc_pause']=sum(line.split()[-1]=='1' for line in fp)
    if any(not math.isclose(obj['summary'][k],v,rel_tol=1e-12) for k,v in m.items()):
        raise ValueError('manifest mismatch')
    measured=timeline(case,matrix(case.hosts,case.shape,case.seed),rows)
    measured['pfc_pause']=m['pfc_pause']
    measured['drops']=(work/'console.log').read_text().count('Drop: queue:')
    packets=measured.pop('packets')
    for k,v in measured.items():
        ok=(row[k]==v) if isinstance(v,str) else math.isclose(float(row[k]),v,rel_tol=1e-12)
        if not ok:
            raise ValueError(f'{case.name} inconsistent {k}')
    return dict(**record,packets=packets,flows_sha=hashes['flows.csv'],pfc_sha=hashes['pfc.txt'],
                topo_sha=hashes['topo.txt'],config_sha=hashes['SimAI.conf'],
                normalized_sha=digest(config.replace(f'BUFFER_SIZE {case.buffer}','BUFFER_SIZE *')),
                console_sha=sha(work/'console.log'))


def validate_receipts(tables,receipts):
    if len(tables)!=len(receipts) or len({r['normalized_sha'] for r in receipts})!=1:
        raise ValueError('incomplete audit or network configuration change')
    by_signature={}
    for (case,row),evidence in zip(sorted(tables.items()),receipts):
        if any(str(evidence[k])!=str(v) for k,v in receipt_key(case,row).items()):
            raise ValueError('inconsistent receipt')
        if int(evidence['packets'])<int(evidence['qps']):
            raise ValueError('missing packet observations')
        signature=evidence['signature']
        if signature in by_signature:
            other=by_signature[signature]
            if any(other[k]!=evidence[k] for k in ('fct_sha','flows_sha','pfc_sha','config_sha','binary')):
                raise ValueError('identical signatures with different outputs')
        by_signature[signature]=evidence
    return by_signature


def interrupted(tables,raw):
    """Check historic prefixes when present. A clean reproduction need not induce losses."""
    seen=set()
    for r in read_table('interrupted'):
        name=r['case']
        policy=name.rsplit('-',1)[-1]
        case=Case(128,'moe',25,128,5571,policy)
        if (policy not in ('min','quota') or name!='h128-moe-t64-r25-s5571-'+policy or name in seen
                or r['buffer_mib']!='32' or not 0<int(r['observed'])<int(r['offered'])
                or int(r['drops'])<=0 or tables[case]['input_sha']!=r['traffic_sha']
                or tables[case]['qp_count']!=r['offered']):
            raise ValueError('invalid failed-case metadata')
        seen.add(name)
        work=RUNS/name
        if raw and work.exists():
            if (sha(work/'traffic.txt')!=r['traffic_sha'] or sha(work/'fct.txt')!=r['fct_prefix_sha']
                    or (work/'console.log').read_text().count('Drop: queue:')!=int(r['drops'])
                    or len((work/'fct.txt').read_text().splitlines())!=int(r['observed'])
                    or 'BUFFER_SIZE 32' not in (work/'SimAI.conf').read_text().splitlines()):
                raise ValueError('interruption log mismatch')
    if len(seen)!=2:
        raise ValueError('incomplete interruption accounting')


def contrast(base,new):
    if not base or set(base)!=set(new):
        raise ValueError('unpaired seeds')
    def col(src,key):
        return np.array([float(src[s][key]) for s in sorted(src)])
    x,y=col(base,'cct_us'),col(new,'cct_us')
    gains=100*(1-y/x)
    idx=np.random.default_rng(35600+len(x)).integers(len(x),size=(20000,len(x)))
    lo,hi=np.quantile(gains[idx].mean(axis=1),[.025,.975])
    result=dict(pairs=len(x),base_us=x.mean(),new_us=y.mean(),gain_pct=gains.mean(),
                lo95_pct=lo,hi95_pct=hi,wins=int(sum(y<x)),ties=int(sum(y==x)),losses=int(sum(y>x)))
    for label,k in [('mean','mean_us'),('p95','p95_message_us'),('qps','qp_count')]:
        a,b=col(base,k),col(new,k)
        result['base_'+label]=a.mean()
        result['new_'+label]=b.mean()
        result[label+'_gain_pct']=100*(1-b/a).mean()
    return {k:round(float(v),8) if not isinstance(v,int) else v for k,v in result.items()}


def summary(tables):
    groups=defaultdict(lambda:defaultdict(dict))
    for c,r in tables.items():
        groups[c.hosts,c.shape,c.low,c.buffer][c.policy][c.seed]=r
    out=[]
    for (hosts,shape,low,buffer),policies in sorted(groups.items()):
        targets={'quota','quota-lane','paired','paired-split'} & policies.keys()
        for new in sorted(targets):
            for base in sorted(set(policies)-{new}):
                out.append(dict(hosts=hosts,shape=shape,low=low,buffer_mib=buffer,
                                baseline=base,new=new,**contrast(policies[base],policies[new])))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--include-large',action='store_true',help='require the complete 256-host suite')
    p.add_argument('--raw',action='store_true')
    p.add_argument('--write',action='store_true')
    opt=p.parse_args()
    if opt.write and not opt.raw:
        p.error('--write requires --raw')
    extended=(BASE/'exchange_summary.csv').exists() and any(
        int(r['hosts'])==256 for r in read_table('summary'))
    tables=load_tables(opt.include_large or extended)
    interrupted(tables,opt.raw)
    if opt.raw:
        receipts=[]
        for i,(case,row) in enumerate(sorted(tables.items()),1):
            receipts.append(audit_one(case,row))
            if i%100==0:
                print('checked',i,'/',len(tables),flush=True)
    else:
        receipts=read_table('receipts')
    unique=validate_receipts(tables,receipts)
    for name,records in (('summary',summary(tables)),('receipts',receipts)):
        if opt.write:
            write_csv(BASE/f'exchange_{name}.csv',records)
        elif read_table(name)!=[{k:str(v) for k,v in r.items()} for r in records]:
            raise ValueError(f'different {name}')
    for scope,data in [('labels',receipts),('unique_inputs',unique.values())]:
        print(scope,len(data),{k:sum(int(r[k]) for r in data) for k in ('qps','bytes','packets','pfc','drops')})


if __name__=='__main__':
    main()
