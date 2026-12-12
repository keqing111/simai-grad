"""Offline audit on the measured timeline. Does not predict network completions."""
from __future__ import annotations
import argparse,csv,heapq
from collections import Counter,defaultdict
from pathlib import Path
from itertools import chain
import numpy as np
from .neighbors import weight
from .study import ROOT,write_csv,sha
from .evaluate import groups,load


def distribution(a,b,scale):
    """Paired request outcomes for homogeneous, 100 Gbit/s workloads."""
    keys=('id','src','ready_ns','bytes')
    if not a or len(a)!=len(b) or any(x['id']!=i or any(x[k]!=y[k] for k in keys)
                for i,(x,y) in enumerate(zip(a,b))):
        raise ValueError('unpaired flow')
    sizes=np.asarray([x['bytes'] for x in a],dtype=np.int64)
    if np.any(sizes*scale%131072):raise ValueError('non-integer tokens')
    tokens=sizes*scale//131072
    x,y=[np.asarray([r['finish_ns']-r['ready_ns'] for r in rows]) for rows in (a,b)]
    if min(x.min(),y.min())<=0:raise ValueError('nonpositive duration')
    labels=['all','short','medium','long']
    bands=[tokens>0,tokens<=4096,(4096<tokens)&(tokens<=16384),tokens>16384]
    data=[]
    for band,mask in zip(labels,bands):
        if not mask.any(): continue
        ref,tgt=x[mask],y[mask]
        out=dict(band=band,n=int(mask.sum()),faster=int((tgt<ref).sum()),
                 slower=int((tgt>ref).sum()),same=int((tgt==ref).sum()),
                 hurt10=int((tgt*10>ref*11).sum()),help10=int((tgt*10<ref*9).sum()))
        floor=sizes[mask]*8./100
        for v,p in ((ref,'base'),(tgt,'new')):
            out.update({f'mean_{p}_us':float(v.mean())/1000,
                        f'p95_{p}_us':float(np.quantile(v,.95))/1000,
                        f'p99_slowdown_{p}':float(np.quantile(v/floor,.99)),
                        f'mean_slowdown_{p}':float(np.mean(v/floor))})
        data.append(out)
    return data


class Active:
    """Accumulate each flow's share independently instead of taking clock differences."""
    def __init__(self,topo):
        self.owners=defaultdict(dict)
        self.last={}
        self.rate={}
        host=topo.hosts
        for i in range(host):
            for kind in ('T','R'):
                self.rate[(kind,i)]=topo.reduced if i in topo.slow_hosts else topo.edge
        for leaf in range(topo.leaves):
            for k in range(topo.spines):
                for kind in ('U','D'):
                    self.rate[(kind,leaf,k)]=topo.reduced if (leaf,k) in topo.slow_links else topo.trunk
        self.per_leaf=topo.per_leaf
        self.route={}
        self.size={}
        self.pending=[]

    def path(self,src,dst,k):
        return ('T',src),('U',src//self.per_leaf,k),('D',dst//self.per_leaf,k),('R',dst)

    def share(self,e,t):
        if not self.owners[e]: return 0.
        return (t-self.last[e])*self.rate[e]/(8*len(self.owners[e]))

    def change(self,e,i,t,add):
        members=self.owners[e]
        delta=self.share(e,t)
        if delta:
            for prior in members:members[prior]+=delta
        if add:members[i]=0.
        else:del members[i]
        self.last[e]=t

    def accept(self,row,path):
        i=row['id']
        self.route[i]=path
        self.size[i]=row['bytes']
        for e in path:self.change(e,i,row['ready_ns'],True)
        heapq.heappush(self.pending,(row['finish_ns'],i))

    def before(self,t):
        # All independent starts are scheduled before any simulation steps.
        # Equal-time completion callbacks thus follow scheduled arrivals.
        while self.pending and self.pending[0][0]<t:
            u,i=heapq.heappop(self.pending)
            for e in self.route.pop(i):self.change(e,i,u,False)
            del self.size[i]

    def remaining(self,i,t):
        delivered=min(self.owners[e][i]+self.share(e,t) for e in self.route[i])
        return max(1.,self.size[i]-delivered)


def score(state,path,size,policy,left):
    lookup=state.owners
    rate=state.rate
    endpoint,_,method=policy.rpartition('+')
    if method in ('bwrh','bwrhf'):
        items=[(rate[e],{i:left[i] for i in lookup[e]}) for e in path]
        return weight(size,items)[method],0.
    if method in ('count','rescap'):
        selected=path[1:] if endpoint=='joint' else path[1:-1]
        def load(e):
            shared=len(lookup[e])*size if method=='count' else sum(min(size,left[i]) for i in lookup[e])
            return 8*(size+shared)/rate[e]
        return max(map(load,selected)),0.
    if method not in ('social','socialcap','self','repeat','fair'):
        raise ValueError('unsupported policy')
    impacts=defaultdict(float)
    times=[]
    repeated=0.
    for e in path:
        t=8*size/rate[e]
        for i in lookup[e]:
            rem=state.size[i] if method=='socialcap' else left[i]
            delay=8*min(rem,size)/rate[e]
            impacts[i]=max(impacts[i],delay)
            repeated+=delay
            t+=delay
        times.append(t)
    if method=='fair':
        return max(times),size*sum(delay/state.size[i] for i,delay in impacts.items())
    return max(times),0. if method=='self' else repeated if method=='repeat' else sum(impacts.values())


def replay(work,rows,topo,policy,decision_hook=None):
    """Check minimum primary score only. Equal-cost tie breaks are deliberately accepted."""
    s=Active(topo)
    members=s.owners
    selecting=policy.startswith('joint+')
    scored=policy not in ('ecmp','ark','ark_rand')
    data=dict(n=0,checked=0,busy_chosen=0,unavoidable_fixed=0,unavoidable_any=0,
              avoidable_fixed=0,shared_many=0,rx_occupied=0,rack_change=0,moved=0)
    raw=(Path(work)/'traffic.txt').read_text().splitlines()
    if len(raw)!=len(rows):raise ValueError('traffic length')
    previous=-1
    for n,(line,row) in enumerate(zip(raw,rows)):
        t,src,first,b,_,job,step,gap,*rest=map(int,line.split())
        if step or job!=-1 or t<previous or (row['id'],row['src'],row['ready_ns'],row['launch_ns'])!=(n,src,t,t):
            raise ValueError('must be ordered independent requests with ideal control')
        previous=t
        s.before(t)
        d,k=row['dst'],row['path']
        candidates=list(zip(rest[::3],rest[1::3],rest[2::3])) or [(first,b,0)]
        if (d,row['bytes'],row['penalty_ns']) not in candidates or not 0<=k<topo.spines:
            raise ValueError('invalid decision')
        if '+' not in policy and d!=first:raise ValueError('fixed endpoint changed')
        path=s.path(src,d,k)
        counts=tuple(len(members[e]) for e in path)
        if counts!=tuple(row[x+'_n'] for x in ('tx','up','down','rx')):
            raise ValueError('active state mismatch')
        data['n']+=1
        occupied=bool(counts[1]+counts[2])
        data['busy_chosen']+=occupied
        data['rx_occupied']+=int(counts[3]>0)
        data['moved']+=d!=first
        data['rack_change']+=d//topo.per_leaf!=first//topo.per_leaf
        others=Counter(chain.from_iterable(members[e] for e in path))
        data['shared_many']+=max(others.values(),default=0)>1
        def blocked(dest):
            return all(members['U',src//topo.per_leaf,j] or members['D',dest//topo.per_leaf,j]
                       for j in range(topo.spines))
        busy=blocked(first)
        data['unavoidable_fixed']+=busy
        data['unavoidable_any']+=all(blocked(x) for x,_,_ in candidates)
        data['avoidable_fixed']+=occupied and not blocked(d)
        if policy.startswith('rack+'):
            def order(op):
                r=op[0]//topo.per_leaf
                return len(members['R',op[0]]),sum(len(members['D',r,j]) for j in range(topo.spines))
            if min(candidates,key=order)[0]!=d:raise ValueError('wrong preliminary receiver')
        if scored:
            plans=[(s.path(src,dst,j),size,pen) for dst,size,pen in candidates
                   if selecting or d==dst for j in range(topo.spines)]
            ids={i for opt,_,_ in plans for e in opt for i in members[e]}
            left={i:s.remaining(i,t) for i in ids}
            chosen=score(s,path,row['bytes'],policy,left)
            if max(abs(v-row[k]) for v,k in zip(chosen,('estimate_ns','external_ns')))>.501:
                raise ValueError(f'score differs for {policy}, {n}, {chosen}')
            best=min(sum(score(s,p,sz,policy,left))+q for p,sz,q in plans)
            if sum(chosen)+row['penalty_ns']>best+.001:raise ValueError('not a minimum')
            data['checked']+=1
        if decision_hook is not None:
            # No selected flow's completion time is passed to the hook.
            decision_hook(n,s,t,src,candidates,d,k)
        s.accept(row,path)
    return data


def read(work):
    with open(work/'flows.csv') as f:
        return sorted(({k:int(v) for k,v in r.items()} for r in csv.DictReader(f)),key=lambda r:r['id'])


def factorial_check(df,g):
    records=[]
    for r in df.itertuples():
        path=ROOT/'runs/factorial'/f'v{r.case}-s{r.seed}-{r.policy}'
        info=replay(path,read(path),g.specs[r.case].fabric(),r.policy)
        if info['checked']!=r.n:raise ValueError('unchecked decision')
        records.append(dict(case=r.case,seed=r.seed,policy=r.policy,**info,sha=sha(path/'flows.csv')))
    write_csv(ROOT/'results/decisions/factorial.csv',records)
    print('factorial',len(records),'timelines',sum(r['checked'] for r in records),'minimum score checks')


tags=['primary','unscaled16','unscaled64','largefull','neighbors','factorial']
def analyze(tag):
    df=load(tag)
    g=groups[tag]
    if tag=='factorial':return factorial_check(df,g)
    if len(g.specs)!=1:raise ValueError('single case only')
    spec=g.specs[0]
    assert spec.edge==spec.trunk==100 and not spec.slow and not spec.lag_ns
    checks=[]
    dist=[]
    paths=['rescap','joint+social','ark','ark_rand','ecmp','count','joint+count','rack+social',
           'joint+rescap','joint+repeat','joint+self','bwrh','bwrhf','joint+bwrh','joint+bwrhf']
    for seed,batch in df.groupby('seed'):
        rows={}
        for r in batch.itertuples():
            if r.policy not in paths:continue
            work=ROOT/'runs'/tag/f'v0-s{seed}-{r.policy}'
            a=rows[r.policy]=read(work)
            info=replay(work,a,spec.fabric(),r.policy)
            checks.append(dict(seed=seed,policy=r.policy,**info,sha=sha(work/'flows.csv')))
        for base,target in [('ark','rescap'),('ark_rand','rescap'),('count','rescap'),
                            ('rack+social','joint+social'),('joint+count','joint+social'),
                            ('bwrh','rescap'),('joint+bwrh','joint+social')]:
            if {base,target}<=rows.keys():
                for record in distribution(rows[base],rows[target],spec.scale):
                    dist.append(dict(seed=seed,baseline=base,new=target,**record))
    write_csv(ROOT/'results/decisions'/f'{tag}.csv',checks)
    write_csv(ROOT/'results/distribution'/f'{tag}.csv',dist)
    print(tag,len(checks),'timelines',sum(r['n'] for r in checks),'states',
          sum(r['checked'] for r in checks),'minimum score checks',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('tags',choices=tags,nargs='+')
    for tag in cli.parse_args().tags:analyze(tag)
