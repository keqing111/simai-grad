"""Two-leaf profile and disjoint-layout AllReduce packet trials."""
import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from itertools import product

from .diagnostics import read
from .evaluate import check_run
from .hetero import audit_rows
from .lab import Fabric, Flow, ROOT, render
from .lanecert import certify
from .portfolios import MASK, allocation, category, lanes, topology
from .recheck import require
from .study import digest, execute, parallel, sha

RAW = ROOT/'runs/ready_ar'
OUT = ROOT/'evidence/ar'
CAL_SEED = 22100
SIZES = tuple(2**k for k in range(13,20))
KINDS = ('single','aligned','opposite')


def weights(rate):
    # round half up for the positive integers
    return [0]+[(rate*k+2)//4 for k in range(1,7)]


def cal_grid():
    return [(size,rate,kind,w) for rate,kind,size in product((25,50),KINDS,SIZES)
            for w in weights(rate)]


def parts(size,slow,a,b,weight):
    p = tuple(weight if k in (slow.get(a),slow.get(b)) else 100 for k in range(4))
    if not weight:
        return allocation(size,p,'fast_dense')[0]
    return allocation(size,p,'dense')[0]


def probe(size,rate,kind,w):
    f = Fabric(2,4,4,edge=200,trunk=100,slow_links=MASK[kind],reduced=rate)
    ps = parts(size,dict(f.slow_links),0,1,w)
    return f,[Flow(0,r,r^4,b,k) for r in range(8) for k,b in ps]


def measure(folder,fab,flows,seed):
    m = execute(folder,fab,flows,'fixed',seed,audit=True,timeout=900)
    check = check_run(folder,dict(m,policy='fixed',seed=seed),paths=True)
    stages = audit_rows(fab,flows,read(folder))
    require(stages[-1]['end_ns']==round(m['span_us']*1000),'wrong finish')
    return dict(qps=len(flows),checked=check['observed'],total_bytes=m['bytes'],
                cross_bytes=sum(t['cross_bytes'] for t in stages),
                span_ns=stages[-1]['end_ns'],pfc=m['pfc_pause'],
                stage_ns=' '.join(str(t['span_ns']) for t in stages),
                input_sha=m['input_sha'],topology_sha=digest(fab.topology()),
                fct_sha=sha(folder/'fct.txt'),binary=check['executable'])


def calibration(size,rate,kind,w):
    fab,flows = probe(size,rate,kind,w)
    meta = measure(RAW/'cal'/f'{size}-{rate}-{kind}-{w}',fab,flows,CAL_SEED)
    return dict(size=size,rate=rate,kind=kind,weight=w,**meta)


def calibrate(workers):
    parallel(cal_grid(),calibration,workers,OUT/'probe.csv')

MIB = 1<<20
CONDITIONS = dict(
    half=(128,16,25,4),sparse=(128,4,25,4),allslow=(128,32,25,4),
    mild=(128,16,50,4),fullmild=(128,32,50,4),small=(128,16,25,1),
    scale=(256,32,25,4),scalesparse=(256,8,25,4),
)
METHODS = dict(load=('plain','nominal'),order=('best','nominal'),
               local=('plain','cal'),joint=('best','cal'),
               rotate=('auto','nominal'),avoid=('best','avoid'),
               rotate_avoid=('auto','avoid'),binary_choice=('best','binary_choice'),
               nearest=('kitor','nominal'))


def conditions():
    for scene,(n,count,rate,mb) in CONDITIONS.items():
        seeds = range(22101,22109) if n==128 else range(22201,22207)
        methods = list(METHODS) if n==128 and mb==4 else list(METHODS)[:4]
        yield scene,seeds,methods


def fit(records):
    by = defaultdict(dict)
    for val in records:
        cell = int(val['size']),int(val['rate']),val['kind']
        by[cell][int(val['weight'])]=int(val['span_ns'])
    choices = {}
    for size,rate,kind in product(SIZES,(25,50),KINDS):
        key = size,rate,kind
        times = by[key]
        require(sorted(times)==weights(rate),'bad calibration')
        def prefer(w):
            return times[w],abs(rate-w),w
        choices[key] = {'nominal':rate,'avoid':0,
                        'binary_choice':min([0,rate],key=prefer),
                        'cal':min(weights(rate)[1:],key=prefer)}
    return choices


@lru_cache(None)
def profile():
    with (OUT/'probe.csv').open() as fp:
        return fit(csv.DictReader(fp))


def mapping(scene,seed,method):
    n,count,rate,mb = CONDITIONS[scene]
    fab = topology(n,count,rate,seed)
    mode,rule = METHODS[method]
    perms = lanes(fab,seed,mode,'fast_dense' if rule=='avoid' else 'dense')
    return fab,mb*MIB,perms,rule


@lru_cache(None)
def fragments(payload,w,x,y):
    return tuple(parts(payload,{0:x,1:y},0,1,w))


def assemble(fab,size,orders,rule,choices):
    slow = dict(fab.slow_links)
    flags = [slow.get(leaf) for leaf in range(fab.leaves)]
    flows = []
    for t in range(2*(fab.hosts.bit_length()-1)):
        level = min(t,2*(fab.hosts.bit_length()-1)-1-t)
        payload = size>>(level+1)
        if level<2:
            for src in range(fab.hosts):
                flows.append(Flow(0,src,src^(1<<level),payload,src%4,0,t))
            continue
        peers = [[None]*fab.leaves for _ in range(4)]
        for h,order in enumerate(orders):
            for i,u in enumerate(order):
                peers[h][u] = order[i^(1<<(level-2))]
        for src in range(fab.hosts):
            u,h = divmod(src,4)
            v = peers[h][u]
            kind = category(slow,u,v)
            w = 100 if kind=='clean' else choices[payload,fab.reduced,kind][rule]
            flows.extend(Flow(0,src,4*v+h,b,k,0,t) for k,b in fragments(payload,w,flags[u],flags[v]))
    return flows


def plan(scene,seed,method):
    fab,size,orders,rule = mapping(scene,seed,method)
    flows = assemble(fab,size,orders,rule,profile())
    certify(flows,fab.hosts,size)
    return fab,flows


def index():
    events,jobs = [],[]
    for scene,seeds,methods in conditions():
        for seed in seeds:
            seen = {}
            for method in methods:
                fab,size,orders,rule = mapping(scene,seed,method)
                flows = assemble(fab,size,orders,rule,profile())
                key = digest(render(fab,flows))
                action = seen.setdefault(key,method)
                ref = f'{scene}-{seed}-{action}'
                if action==method:
                    jobs.append((scene,seed,method))
                events.append(dict(scene=scene,seed=seed,method=method,reference=ref,
                                   input_sha=key,topology_sha=digest(fab.topology())))
    return events,jobs


def trial(scene,seed,method):
    fab,flows = plan(scene,seed,method)
    ref = f'{scene}-{seed}-{method}'
    data = measure(RAW/'ar'/ref,fab,flows,seed)
    return dict(reference=ref,**data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--calibrate',action='store_true')
    a = p.parse_args()
    if a.calibrate:
        calibrate(a.workers)
    else:
        events,jobs = index()
        print('planned:',len(events),'executing:',len(jobs),flush=True)
        parallel(jobs,trial,a.workers,OUT/'runs.csv')
