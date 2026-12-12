"""Multi-job collective calendars. SimAI supplies every measured completion time."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import time

import numpy as np

from .lab import ROOT, Flow, Fabric
from .study import execute, parallel, rng, verify_fct, write_csv

WORK = ROOT / 'runs/stagger'
RESULTS = ROOT / 'results/diversity'


@dataclass(frozen=True)
class Case:
    leaves: int = 8
    degree: int = 4
    iters: int = 6
    gap_us: int = 72
    mixed: bool = False
    jitter_us: int = 0
    size: int = 262144
    algorithm: str = 'rd'


@dataclass(frozen=True)
class Job:
    leaves: tuple[int, int]
    hosts: tuple[int, ...]
    color: int
    gap: int


@dataclass(frozen=True)
class Shape:
    """Profiled local prefix (per local dimension) and cross-rack interval in ns."""
    local: int
    remote: int

    @property
    def duration(self):
        return 2*self.local + self.remote


@dataclass(frozen=True)
class Slot:
    dim: int = 0      # Local dimensions before the inter-rack dimension
    launch: int = 0   # First step release time, ns
    gate: int = 0     # Absolute earliest start of the inter-rack exchange, ns


def routes(case, seed):
    if case.leaves % 2 or case.algorithm not in ('rd','rab') or case.size % 8:
        raise ValueError('need even leaf count and 8-way RD/Rab input')
    fab = Fabric(leaves=case.leaves, per_leaf=4*case.degree, spines=4)
    graph, delays = rng(seed, 900), rng(seed, 901)
    jobs = []
    for c in range(case.degree):
        for a,b in graph.permutation(case.leaves).reshape(-1,2):
            pair = (int(a),int(b))
            hosts = tuple(l*fab.per_leaf + 4*c + i for l in pair for i in range(4))
            ratio = delays.uniform(.5,1.5) if case.mixed else 1
            jobs.append(Job(pair,hosts,c,round(ratio*case.gap_us*1000)))
    graph.shuffle(jobs)
    return fab, jobs


def compatibility(profiles):
    return 1 - float(np.maximum(0,np.sum(profiles, axis=0)-1).mean())


def circle(case, jobs, shape, bins=128):
    """Time-shift search using both incident racks. Finite horizon for unequal periods."""
    periods = [shape.duration+j.gap for j in jobs]
    common = len(set(periods)) == 1
    horizon = max(periods) * (1 if common else case.iters)
    grid = np.arange(bins if common else bins*case.iters)*horizon/(bins if common else bins*case.iters)
    demand = np.zeros((case.leaves,len(grid)), dtype=np.int16)
    chosen = [None]*len(jobs)
    offsets = [0]*len(jobs)
    for _ in range(4):
        prev = offsets.copy()
        for i,(j,p) in enumerate(zip(jobs, periods)):
            a,b = j.leaves
            if chosen[i] is not None:
                demand[[a,b]] -= chosen[i]
            shifts = np.arange(bins)*p/bins
            start = shifts + (0 if case.algorithm == 'rd' else shape.local)
            t = grid[None,:]-start[:,None]
            candidates = (t%p < shape.remote)
            if not common:
                candidates &= (t>=0) & (t<p*case.iters)
            # Adding one saturated demand increases excess by 1 iff the rack is occupied.
            busy = (demand[a]>0).astype(int)+(demand[b]>0)
            idx = int((candidates @ busy).argmin())
            offsets[i] = round(shifts[idx])
            chosen[i] = candidates[idx]
            demand[[a,b]] += chosen[i]
        if offsets == prev:
            break
    return offsets


def reserve(case, jobs, shape, flexible=False, width=None, anchored=False):
    """Construct contention-free intervals on both leaves in the profile model."""
    busy = [[] for _ in range(case.leaves)]
    plans = [[] for _ in jobs]
    next_ready = [0]*len(jobs)
    width = width or shape.remote
    for _ in range(case.iters):
        for i in sorted(range(len(jobs)),key=lambda i:(next_ready[i],jobs[i].color,i)):
            a,b = jobs[i].leaves
            base = min(jobs[i].color,2) if anchored else 0
            prefix = shape.local if case.algorithm == 'rab' else base*shape.local
            start = next_ready[i] + prefix
            for lo,hi in sorted(busy[a]+busy[b]):
                if start+width <= lo:
                    break
                start = max(start, hi)
            # RD uses each bit once. Exchange local bits first if they fit in the wait.
            dim = min(2, (start-next_ready[i])//shape.local) if flexible else base
            post = (2-dim)*shape.local
            if case.algorithm == 'rab':
                dim,post = 2,shape.local
            plans[i].append(Slot(dim, gate=start))
            busy[a].append((start, start+width))
            busy[b].append((start, start+width))
            next_ready[i] = start + shape.remote + post + jobs[i].gap
    return plans


def schedule(case, jobs, shape, method):
    if case.algorithm == 'rab' and method not in RAB:
        raise ValueError('this reordering would alter the cross-rack volume')
    if method == 'anchored':
        return reserve(case,jobs,shape,width=shape.local,anchored=True)
    if method in ('reserve','flex','short','compact'):
        width = shape.local if method in ('short','compact') else shape.remote
        return reserve(case,jobs,shape,method in ('flex','compact'),width)
    period = shape.duration + round(np.mean([j.gap for j in jobs]))
    shifts = circle(case,jobs,shape) if method == 'circle' else None
    plans = []
    for i,j in enumerate(jobs):
        dim = 0 if case.algorithm == 'rd' else 2
        delay = 0
        if method == 'even':
            delay = round(i*period/len(jobs))
        elif method in ('colored','hand'):
            delay = round(j.color*period/case.degree)
            if method == 'hand':
                dim = min(2,delay//shape.local)
                delay -= dim*shape.local
        elif method in ('packed','tight'):
            delay = j.color*(shape.local if method == 'packed' else shape.remote)
            dim = min(2,delay//shape.local)
            delay -= dim*shape.local
        elif method == 'spacing':
            delay = j.color*shape.remote
        elif method == 'rotate':
            dim = j.color % 3
        elif method == 'circle':
            delay = shifts[i]
        elif method == 'far':
            dim = 0
        elif method != 'sync':
            raise ValueError(method)
        plans.append([Slot(dim,delay)] + [Slot(dim)]*(case.iters-1))
    return plans


def workload(case, jobs, plans, seed):
    """Unroll RD or recursive halving/doubling. No reduction kernels are simulated."""
    noise = rng(seed,902)
    flows = []
    for i,(job,slots) in enumerate(zip(jobs,plans)):
        for it,slot in enumerate(slots):
            gap = job.gap
            if case.jitter_us:
                gap = max(0,gap+int(noise.integers(-case.jitter_us,case.jitter_us+1))*1000)
            masks = [1,2]
            masks.insert(slot.dim,4)
            rounds = [(m,case.size) for m in masks]
            if case.algorithm == 'rab':
                rounds = [(m,case.size>>(idx+1)) for idx,m in enumerate(masks)]
                rounds += rounds[::-1]
            for r,(mask,size) in enumerate(rounds):
                step = it*len(rounds)+r
                start = max(slot.launch if r == 0 else 0,slot.gate if r == slot.dim else 0)
                for rank,src in enumerate(job.hosts):
                    flows.append(Flow(start,src,job.hosts[rank^mask],size,rank%4,i,step,
                                      gap if it and r == 0 else 0))
    return flows


def inspect_rows(case, fab, fs, rows):
    """Check step barriers, bidirectional placement, unique QPs and observed spines."""
    if len(rows) != len(fs):
        raise ValueError('missing QP')
    ports = set()
    end, waiting, network = defaultdict(int), defaultdict(int), defaultdict(int)
    starts = {}
    spans = defaultdict(list)
    cross = packets = 0
    for idx,r in enumerate(sorted(rows,key=lambda row:row['id'])):
        f = fs[idx]
        key = f.src,f.dst,r['port']
        if key in ports or not 1024<=r['port']<=65535:
            raise ValueError('bad port')
        ports.add(key)
        if (r['id'],r['job'],r['step'],r['src'],r['dst'],r['bytes']) != (
                idx,f.job,f.step,f.src,f.dst,f.size):
            raise ValueError('unexpected flow')
        a,b = f.src//fab.per_leaf,f.dst//fab.per_leaf
        path = f.path if a != b else -1
        if r['observed'] != path or r['path'] != path:
            raise ValueError('unexpected spine')
        if a != b:
            if r['packets'] < (f.size+8999)//9000:
                raise ValueError('insufficient packets')
            packets += r['packets']
            cross += f.size
        k = f.job,f.step
        prev = end[f.job,f.step-1] + f.gap_ns
        if r['ready_ns'] != max(prev, f.start_ns) or not r['ready_ns']<=r['launch_ns']<r['finish_ns']:
            raise ValueError('broken step barrier')
        if k not in starts:
            starts[k] = r['ready_ns']
            waiting[f.job] += starts[k]-prev
        end[k] = max(r['finish_ns'],end[k])
        if a != b:
            spans[a,path].append((r['ready_ns'],r['finish_ns']))
    for (j,s),start in starts.items():
        network[j] += end[j,s]-start
    last = case.iters*(3 if case.algorithm=='rd' else 6)-1
    jobs = sorted(network)
    jct = np.array([end[j,last] for j in jobs])/1000
    overlapped = total = 0
    for ranges in spans.values():
        high = 0
        for lo,hi in sorted(ranges):
            overlapped += max(0,min(high,hi)-lo)
            total += hi-lo
            high = max(high,hi)
    return dict(jct_us=float(jct.mean()), max_jct_us=float(jct.max()),
                wait_us=np.mean(list(waiting.values()))/1000,
                network_us=np.mean(list(network.values()))/1000,
                overlap=overlapped/total, cross_bytes=cross, observed_packets=packets,
                qp=len(ports), jct_ns_by_job=' '.join(str(end[j,last]) for j in jobs))


def replay(work, case, fab, fs, seed):
    result = execute(work,fab,fs,'fixed',seed,audit=True)
    with (work/'flows.csv').open() as stream:
        rows = [{k:int(v) for k,v in r.items()} for r in csv.DictReader(stream)]
    verify_fct(work,rows)
    result.update(inspect_rows(case, fab, fs, rows))
    return rows,result


def calibrate(algorithm, size):
    case = Case(leaves=2,degree=1,iters=6,gap_us=80,size=size,algorithm=algorithm)
    fab,jobs = routes(case,7100)
    plans = [[Slot(0 if algorithm == 'rd' else 2)]*case.iters]
    fs = workload(case,jobs,plans,7100)
    rows,res = replay(WORK/f'profile-{algorithm}-{size}',case,fab,fs,7100)
    ends = {}
    for row in rows:
        s = row['step']
        ends[s] = max(ends.get(s,0),row['finish_ns']-row['ready_ns'])
    if algorithm == 'rd':
        local = [v for k,v in ends.items() if k%3 != 0]
        remote = [v for k,v in ends.items() if k%3 == 0]
    else:
        local = [ends[k]+ends[k+1] for k in range(6*case.iters) if k%6 in (0,4)]
        remote = [ends[k]+ends[k+1] for k in range(2,6*case.iters,6)]
    shape = Shape(round(np.mean(local)),round(np.mean(remote)))
    return shape,dict(algorithm=algorithm,size=size,local_ns=shape.local,remote_ns=shape.remote,**res)


RD = ('sync','even','colored','rotate','hand','circle','reserve','flex')
FULL = RD + ('packed','short','compact')
RAB = ('far','sync','even','colored','circle','reserve','spacing')
BATCHES = {
    'pilot': (dict(equal=Case(leaves=4),mixed=Case(leaves=4,mixed=True),
                   sat=Case(leaves=4,mixed=True,gap_us=32)),[5101],RD),
    'main': (dict(equal=Case(),mixed=Case(mixed=True),
                  sat=Case(mixed=True,gap_us=32),
                  jitter=Case(mixed=True,jitter_us=20),
                  loose=Case(mixed=True,gap_us=160)),range(5201,5205),FULL),
    'rab': (dict(equal=Case(algorithm='rab'),mixed=Case(algorithm='rab',mixed=True)),
            range(5201,5205),RAB),
    'scale': (dict(equal=Case(leaves=16),mixed=Case(leaves=16,mixed=True)),
              (5301,5302),('sync','hand','packed','tight','flex','compact')),
    'small': (dict(equal=Case(size=32768,gap_us=16),mixed=Case(size=32768,gap_us=16,mixed=True)),
              range(5401,5405),('sync','hand','packed','tight','reserve','flex','short','compact')),
    'small_rab': (dict(equal=Case(size=32768,gap_us=16,algorithm='rab'),
                       mixed=Case(size=32768,gap_us=16,mixed=True,algorithm='rab')),
                  range(5401,5405),('far','sync','colored','reserve','spacing')),
}
BATCHES['controls'] = (*BATCHES['main'][:2],('tight','anchored'))


def run(batch,workers=2):
    cases,seeds,methods = BATCHES[batch]
    profiles = {k:calibrate(*k) for k in sorted({(c.algorithm,c.size) for c in cases.values()})}
    write_csv(RESULTS/f'stagger_{batch}_profiles.csv',[res for _,res in profiles.values()])
    def one(name,seed,method):
        case = cases[name]
        shape = profiles[case.algorithm,case.size][0]
        fab,jobs = routes(case,seed)
        started = time.perf_counter_ns()
        plan = schedule(case,jobs,shape,method)
        plan_us = (time.perf_counter_ns()-started)/1000
        fs = workload(case,jobs,plan,seed)
        work = WORK/f'{batch}-{name}-{seed}-{method}'
        _,res = replay(work,case,fab,fs,seed)
        print(name,seed,method,'JCT',round(res['jct_us'],2),'wait',round(res['wait_us'],2),
              'overlap',round(res['overlap'],3),flush=True)
        return dict(case=name,seed=seed,method=method,**vars(case),hosts=fab.hosts,
                    jobs=len(jobs),plan_us=plan_us,**res)
    parallel(list(product(cases,seeds,methods)),one,workers,RESULTS/f'stagger_{batch}.csv')


def summarize(batch, data):
    cases = defaultdict(dict)
    for row in data:
        key = int(row['seed']),row['method']
        rows = cases[row['case']]
        if key in rows:
            raise ValueError('duplicate seed and policy')
        rows[key] = row
    output = []
    for case,rows in cases.items():
        seeds = sorted({s for s,m in rows})
        methods = sorted({m for s,m in rows})
        if len(rows) != len(seeds)*len(methods):
            raise ValueError('unpaired seeds')
        for seed in seeds:
            rs = [rows[seed,m] for m in methods]
            gaps = [float(r['jct_us'])-float(r['network_us'])-float(r['wait_us']) for r in rs]
            if (np.ptp(gaps)>1e-6 or len({r['bytes'] for r in rs})!=1 or
                    len({r['cross_bytes'] for r in rs if r['method']!='far'})>1):
                raise ValueError('unmatched inputs')

        def values(method, field='jct_us'):
            return np.array([float(rows[s,method][field]) for s in seeds])

        manual = [m for m in methods if m in (
            'sync','even','colored','rotate','hand','packed','tight','far','spacing')]
        best = min(manual,key=lambda m:values(m).mean())
        base = values(best)
        oracle = np.min([values(m) for m in manual],axis=0)
        for method in methods:
            v = values(method)
            means = {k:values(method,k).mean()
                     for k in ('jct_us','max_jct_us','network_us','wait_us','overlap')}
            output.append(dict(batch=batch,case=case,method=method,seeds=len(seeds),
                               **means,manual=best,wins=int((v<base).sum()),
                               gain_pct=100*(1-v.mean()/base.mean()),
                               oracle_gain_pct=100*(1-v.mean()/oracle.mean())))
    return output


def report():
    tables = defaultdict(list)
    for batch,(cases,seeds,methods) in BATCHES.items():
        with (RESULTS/f'stagger_{batch}.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        if {(r['case'],int(r['seed']),r['method']) for r in rows} != set(product(cases,seeds,methods)):
            raise ValueError(f'incomplete batch {batch}')
        tables['main' if batch == 'controls' else batch].extend(rows)
    write_csv(RESULTS/'stagger_summary.csv',
              [r for b,rows in tables.items() for r in summarize(b,rows)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('batch',nargs='+',choices=[*BATCHES,'summary'])
    parser.add_argument('--workers',type=int,default=2,choices=(1,2))
    args = parser.parse_args()
    for batch in args.batch:
        if batch == 'summary':
            report()
        else:
            run(batch,args.workers)
