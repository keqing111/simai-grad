"""Rack assignment and per-stage striping for a barrier-based recursive AllReduce."""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import product
import argparse,csv,math,random
from .lab import Flow,Fabric,ROOT
from .study import parallel,execute,sha,digest
from .evaluate import check_run
from .diagnostics import read
from .hetero import fabric,build,layout,assignment,audit_rows,certify

BASE=ROOT/'runs/portfolio'
OUT=ROOT/'results/diversity'
METHODS=('whole','split','dense','fast','spoke','wheel')
STATIC=METHODS+('equal','fast_dense')
MASK={'clean':(), 'single':((0,0),), 'aligned':((0,0),(1,0)), 'opposite':((0,0),(1,1))}


def layout_candidates(fab):
    """Use no more healthy racks than the available slack to complete power-of-two groups."""
    if fab.per_leaf!=4 or fab.spines!=4 or fab.leaves&(fab.leaves-1):
        raise ValueError('requires four rails and power-of-two leaves')
    affected=dict(fab.slow_links)
    if len(affected)!=len(fab.slow_links):raise ValueError('at most one slow direction per leaf')
    plain=list(range(fab.leaves))
    clean=[i for i in plain if i not in affected]
    group=sorted(plain,key=lambda i:-affected.get(i,4))
    blocks=[[i for i in plain if affected.get(i)==k] for k in range(3,-1,-1)]
    width=fab.leaves
    while sum((-len(b))%width for b in blocks)>len(clean):width//=2
    pad=[]
    for b in blocks:
        need=(-len(b))%width
        pad.extend(b+clean[:need])
        clean=clean[need:]
    return dict(plain=plain,group=group,pad=pad+clean)


def conflicts(fab,order):
    slow=dict(fab.slow_links)
    return [sum(i<j and x in slow and y in slow and slow[x]!=slow[y]
                for i,x in enumerate(order) for j in [i^(1<<bit)] for y in [order[j]])
            for bit in range(fab.leaves.bit_length()-1)]


@lru_cache(None)
def allocation(size,rates,method):
    if method in METHODS[:4]:return assignment(4,size,rates,method)
    if method in ('fast_dense','equal'):
        selected=[p for p,r in enumerate(rates) if r==max(rates) or method=='equal']
        row=[(selected[i],v) for i,v in assignment(1,size,(1,)*len(selected),'split')[0]]
        return [row]*4
    if method not in ('spoke','wheel') or size%4:raise ValueError('bad scheme')
    hi=[k for k,r in enumerate(rates) if r==max(rates)]
    lo=[k for k in range(4) if k not in hi]
    if not lo:return [[(p,size)] for p in hi]
    if not 1<=len(lo)<=2:raise ValueError('too many constrained paths')
    low=size*min(rates)//sum(rates)*4
    def two(p,q,x):return [(p,size-x),(q,x)] if x else [(p,size)]
    if len(lo)==2:
        share=low//8*4 if method=='wheel' else 0
        return [two(p,q,x) for x in (share,low-share) for p,q in zip(hi,lo)]
    if method=='spoke':
        # One lane fills all residual capacity after three dedicated healthy lanes.
        last=assignment(1,size-low,(1,1,1),'split')[0]
        return [[(p,size)] for p in hi]+[[(hi[i],v) for i,v in last]+[(lo[0],low)]]
    cuts=assignment(1,low,(1,1,1),'split')[0]
    last=assignment(1,size,(1,1,1),'split')[0]
    return [two(hi[i],lo[0],v) for i,v in cuts]+[[(hi[i],v) for i,v in last]]


def rates_for(fab,a,b,slow):
    return tuple(fab.reduced if k in (slow.get(a),slow.get(b)) else fab.trunk for k in range(4))


def profile(work,size,rate,kind,method):
    net=Fabric(2,4,4,edge=200,slow_links=MASK[kind],reduced=rate)
    rates=rates_for(net,0,1,dict(net.slow_links))
    lines=allocation(size,rates,method)
    flows=[Flow(0,i,i^4,n,k) for i in range(8) for k,n in lines[i%4]]
    seed=8011
    m=execute(work,net,flows,'fixed',seed,audit=True)
    check_run(work,dict(policy='fixed',seed=seed,**m),paths=True)
    steps=audit_rows(net,flows,read(work))
    if len(steps)!=1 or m['bytes']!=8*size:raise ValueError('incorrect profile')
    return dict(size=size,rate=rate,kind=kind,method=method,seed=seed,qps=len(flows),
                span_us=m['span_us'],bytes=m['bytes'],input_sha=m['input_sha'],qp_sha=sha(work/'fct.txt'))


def calibrate(workers):
    items=list(product((2**i for i in range(7,22)),(25,50),MASK,METHODS))
    def cell(size,rate,kind,method):
        return profile(BASE/'cal'/f'{size}-{rate}-{kind}-{method}',size,rate,kind,method)
    parallel(items,cell,workers,OUT/'portfolio_cal.csv')


def prices(path=OUT/'portfolio_cal.csv'):
    prof=defaultdict(dict)
    with path.open() as inp:
        for row in csv.DictReader(inp):
            prof[int(row['size']),int(row['rate']),row['kind']][row['method']]=(
                float(row['span_us']),int(row['qps']))
    if len(prof)!=120 or any(set(d)!=set(METHODS) for d in prof.values()):
        raise ValueError('incomplete calibration')
    return prof


def choose(cost,kinds,rule):
    if rule in STATIC:return {k:rule for k in kinds}
    if rule=='global':
        best=min(cost[kinds[0]],key=lambda q:(max(cost[k][q][0] for k in kinds),
                                              sum(cost[k][q][1] for k in kinds)))
        return {k:best for k in kinds}
    if rule not in ('min','budget'):raise ValueError('unknown decision')
    winners={k:min(cost[k],key=lambda q:cost[k][q]) for k in kinds}
    if rule=='min':return winners
    limit=1.02*max(cost[k][q][0] for k,q in winners.items())
    return {k:min((q for q in cost[k] if cost[k][q][0]<=limit),
                  key=lambda q:cost[k][q][::-1]) for k in kinds}


def category(slow,a,b):
    if a not in slow and b not in slow:return 'clean'
    if a not in slow or b not in slow:return 'single'
    return 'aligned' if slow[a]==slow[b] else 'opposite'


def nearest(fab,seed):
    # Kitor 2023, Alg. 4.2. Inverse aggregate bandwidth replaces the core distance.
    slow=dict(fab.slow_links)
    order=[None]*fab.leaves
    order[0]=0
    spare=list(range(1,fab.leaves))
    random.Random(20000+seed).shuffle(spare)
    ref=added=0
    while spare:
        pos=next((ref^(1<<b) for b in range(fab.leaves.bit_length()-1)
                  if order[ref^(1<<b)] is None),None)
        if pos is None:raise ValueError('no unmapped neighbor')
        winner=max(spare,key=lambda r:sum(rates_for(fab,order[ref],r,slow)))
        spare.remove(winner)
        order[pos]=winner
        added+=1
        if added==2:ref,added=pos,0
    return order


def layouts(fab,seed):
    c=layout_candidates(fab)
    c['kitor']=nearest(fab,seed)
    affected=dict(fab.slow_links)
    # All edges of a binary hypercube go between opposite parities.
    inds=sorted(range(fab.leaves),key=lambda i:i.bit_count()%2)
    order=[None]*fab.leaves
    for j,x in zip(inds,sorted(c['plain'],key=lambda i:affected.get(i,4))):order[j]=x
    c['parity']=order
    def cost(v):
        # Compare the weighted worst-pair time, then the conflicting-pair volume.
        bad=conflicts(fab,v)
        return sum((x>0)<<i for i,x in enumerate(reversed(bad))),sum(x<<i for i,x in enumerate(reversed(bad)))
    c['best']=min(c.values(),key=cost)
    return c


def rotate(fab,base):
    slow=dict(fab.slow_links)
    bins=defaultdict(list)
    for x in base:bins[slow.get(x)].append(x)
    result=[]
    for j in range(4):
        shift={}
        for block in bins.values():
            n=len(block)
            shift.update((x,block[(k+j*n//4)%n]) for k,x in enumerate(block))
        result.append([shift[x] for x in base])
    return result


def wire_cost(fab,orders,rule):
    """Payload-only uplink serialization. The reverse direction has identical load."""
    if rule not in ('dense','fast_dense'):raise ValueError('requires lane-invariant fractions')
    slow=dict(fab.slow_links)
    total=0.
    for bit in range(fab.leaves.bit_length()-1):
        wired=Counter()
        for perm in orders:
            for i,x in enumerate(perm):
                y=perm[i^(1<<bit)]
                rates=rates_for(fab,x,y,slow)
                if rule=='fast_dense':rates=[r if r==fab.trunk else 0 for r in rates]
                for p,w in enumerate(rates):
                    wired[x,p]+=w/sum(rates)
        total+=max(work/(fab.reduced if slow.get(x)==p else fab.trunk)
                   for (x,p),work in wired.items())/(1<<bit)
    return round(total,13)


def lanes(fab,seed,mapping,rule='dense'):
    choices=layouts(fab,seed)
    if mapping=='rotate':return rotate(fab,choices['best'])
    if mapping in ('auto','lane_only'):
        base=choices['best' if mapping=='auto' else 'plain']
        return min(([base]*4,rotate(fab,base)),key=lambda x:wire_cost(fab,x,rule))
    if mapping in ('sample','random'):
        gen=random.Random(seed+30301)
        def candidate():
            if mapping=='sample':return [gen.sample(choices['plain'],fab.leaves)]*4
            return [gen.sample(choices['plain'],fab.leaves) for _ in range(4)]
        return min((candidate() for _ in range(8)),key=lambda x:wire_cost(fab,x,rule))
    return [choices[mapping]]*4


def schedule(fab,size,mapping,rule,lookup,observed=None,seed=0):
    orders=lanes(observed or fab,seed,mapping,rule)
    order=orders[0]
    slow=dict(fab.slow_links)
    layers=defaultdict(list)
    for f in build(fab,size,'local'):
        if f.src//4==f.dst//4:
            u,v=f.src,f.dst
        else:
            u,v=[4*orders[h%4][h//4]+h%4 for h in (f.src,f.dst)]
        layers[f.step].append(replace(f,src=u,dst=v))
    actions=Counter()
    flows=[]
    first=Counter()
    for layer in layers.values():
        stage=sorted(layer,key=lambda f:f.src)
        if stage[0].src//4==stage[0].dst//4:
            flows.extend(stage)
            continue
        payload=stage[0].size
        pairs={(f.src//4,f.dst//4) for f in stage}
        kind={(a,b):category(slow,a,b) for a,b in pairs}
        kinds=sorted(set(kind.values()))
        cost={k:lookup[payload,fab.reduced,k] for k in kinds} if rule not in STATIC else {}
        selected=choose(cost,kinds,rule)
        for f in stage:
            a,b=f.src//4,f.dst//4
            if f.step==2 and kind[a,b]=='opposite':first[a]+=1
            method=selected[kind[a,b]]
            rates=rates_for(fab,a,b,slow)
            parts=allocation(payload,rates,method)[f.src%4]
            flows.extend(replace(f,size=n,path=k) for k,n in parts)
            actions[method]+=1
    counts=[conflicts(fab,o) for o in orders]
    bad=[sum(v) for v in zip(*counts)]
    return flows,dict(conflicts=sum(bad)/4,bad_stages=sum(x>0 for x in bad),
                      peak_mixed=max(first.values(),default=0),
                      exposed_bytes=sum(size*fab.hosts//(4<<i) for i,x in enumerate(bad) if x),
                      **{f'n_{q}':actions[q] for q in STATIC})


def evaluate(work,fab,size,seed,mapping,rule,lookup,service=0,observed=None):
    flows,meta=schedule(fab,size,mapping,rule,lookup,observed,seed)
    if mapping in ('rotate','auto','lane_only','random'):
        from .lanecert import certify as certify_lanes
        certify_lanes(flows,fab.hosts,size)
    else:certify(flows,fab.hosts,size)
    opts={'extra':[0,0,service]} if service else {}
    m=execute(work,fab,flows,'fixed',seed,audit=True,**opts)
    audit=check_run(work,dict(policy='fixed',seed=seed,**m),paths=True)
    stages=audit_rows(fab,flows,read(work),service=service)
    if m['bytes']!=2*size*(fab.hosts-1) or stages[-1]['end_ns']!=round(m['span_us']*1000):
        raise ValueError('collective mismatch')
    return dict(**meta,qps=m['n'],checked=audit['observed'],bytes=m['bytes'],
                cross_bytes=sum(s['cross_bytes'] for s in stages),
                bound_us=sum(s['bound_ns'] for s in stages)*.001,
                span_us=m['span_us'],pfc=m['pfc_pause'],input_sha=m['input_sha'],
                fct_sha=sha(work/'fct.txt'),binary=audit['executable'])

def topology(n,count,rate,seed):
    if not 0<=count<=n//4 or rate not in (25,50):raise ValueError('bad degradation case')
    net=fabric(n,'clean',seed)
    gen=random.Random(seed)
    leaves=list(range(net.leaves))
    gen.shuffle(leaves)
    directions=[gen.randrange(4) for _ in leaves]
    slow=tuple(sorted((i,directions[i]) for i in leaves[:count]))
    return replace(net,slow_links=slow,reduced=rate)


def run_suite(name,lookup,tasks,workers):
    if len(tasks)!=len(set(tasks)):raise ValueError('duplicate run')
    def run(n,size,count,rate,seed,mapping,rule,service):
        fab=topology(n,count,rate,seed)
        work=BASE/f'n{n}-m{size}-c{count}-r{rate}-s{seed}-{mapping}-{rule}-o{service}'
        result=evaluate(work,fab,size,seed,mapping,rule,lookup,service)
        return dict(ranks=n,payload=size,count=count,rate=rate,seed=seed,mapping=mapping,
                    rule=rule,service_ns=service,topology_sha=digest(fab.topology()),**result)
    parallel(tasks,run,workers,OUT/f'portfolio_{name}.csv')


def cases(name):
    if name=='confirm':
        methods=[(m,q) for m in ('plain','kitor','group','best','auto')
                 for q in ('dense','fast_dense')]
        methods+=[(m,'fast_dense') for m in ('lane_only','random','sample')]
        return [(128,4194304,c,25,s,m,q,0)
                for s,c,(m,q) in product(range(8301,8313),(16,32,4,24),methods)]
    if name=='extent':
        return [(n,4194304,c,25,s,m,'fast_dense',0)
                for n,s in product((256,512),range(8401,8405))
                for c,m in product((n//8,n//4),('plain','kitor','best','auto','random'))]
    if name=='limits':
        settings=[(0,25,4194304,0),(16,50,4194304,0),(32,50,4194304,0),
                  (16,25,65536,0),(32,25,65536,0),(16,25,1048576,0),(32,25,1048576,0),
                  (16,25,4194304,10),(32,25,4194304,10)]
        return [(128,p,c,r,s,m,q,o) for (c,r,p,o),s,m,q in product(
            settings,range(8501,8507),('plain','best','auto'),('dense','fast_dense'))]
    if name=='map':
        methods=[('kitor','dense'),('kitor','budget'),('best','dense'),('best','budget'),
                 ('best','fast_dense'),('best','global'),('best','equal')]
        return [(128,4194304,c,25,s,m,q,0) for c,s,(m,q) in product((16,4,32),(189,190,191),methods)]
    if name=='lane':
        return [(128,4194304,c,25,s,'rotate',q,0) for c,s,q in product(
            (32,16,4),(189,190,191),('dense','budget','global','fast_dense'))]
    if name=='dev':
        methods=[('plain','dense'),('group','dense'),('plain','budget'),('group','budget')]
        methods+=[('pad',r) for r in (*METHODS,'min','budget')]
        return [(128,4194304,c,25,s,m,q,0) for c,s,(m,q) in product((4,16,32),(189,190,191),methods)]
    raise ValueError(name)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('suite')
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if a.suite=='cal':calibrate(a.workers)
    else:run_suite(a.suite,prices(),cases(a.suite),a.workers)


if __name__=='__main__':main()
