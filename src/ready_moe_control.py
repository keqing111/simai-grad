"""SimAI control and data measurements for fixed-resident MoE quotas."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import numpy as np
from .diagnostics import read
from .evaluate import check_run
from .lab import Fabric,Flow,ROOT,render
from .study import execute,rng,sha,digest,parallel
from .moe_next_audit import check

OUT = ROOT/'evidence/moe'
CACHE = ROOT/'runs/ready_moe'
SEEDS = tuple(range(20301,20309))
HOSTS = (128,256)
WIDTHS = (7,9,16)
CONTROLS = list(product(HOSTS,SEEDS,WIDTHS))


def fabric(n):
    return Fabric(n//8,8,4,edge=100,trunk=100)


def control(n,seed,index):
    check((n,seed,index) in CONTROLS,'unregistered control')
    offsets = list(range(1,n))
    rng(seed,65501).shuffle(offsets)
    return [Flow(0,s,s^d,index*n//16,(s+d+seed)%4 if d>=8 else -1,job=0)
            for d in offsets for s in range(n)]


def check_control(n,index,flows):
    counts = Counter()
    known = [{s} for s in range(n)]
    for f in flows:
        s,d = f.src,f.dst
        check(f.job==0 and f.step==0 and f.size==n*index//16 and s not in known[d],
              'invalid aggregate length or repeated source')
        known[d].add(s)
        if s//8!=d//8:
            check(f.path in range(4),'bad path')
            counts['up',s^d,s//8,f.path] += 1
            counts['down',s^d,d//8,f.path] += 1
        else:
            check(f.path==-1,'bad local path')
    check(all(a==set(range(n)) for a in known) and set(counts.values())=={2},'invalid AllGather')


def measure(ref,n,seed,flows):
    net = fabric(n)
    w = CACHE/ref
    rec = execute(w,net,flows,'fixed',seed,audit=True,buffer_mib=128)
    checked = check_run(w,dict(policy='fixed',seed=seed,**rec),paths=True)
    rows = read(w)
    check(rec['input_sha']==digest(render(net,flows)) and rec['bytes']==sum(x.size for x in flows),
          'bad traffic')
    check(checked['observed']==sum(f.src//8!=f.dst//8 for f in flows),'bad path count')
    check('Drop: queue:' not in (w/'console.log').read_text(),'queue dropped')
    stops = [0,0,0]
    packets = 0
    last = [0,0]
    for i,(f,x) in enumerate(zip(flows,rows,strict=True)):
        check(x['step']==f.step and x['job']==0 and x['ready_ns']==x['launch_ns']==stops[f.step],
              'invalid barrier')
        check(f.path==x['observed']==x['path'],'observed spine mismatch')
        if x['finish_ns']>stops[f.step+1]:
            stops[f.step+1]=x['finish_ns']
            last[f.step]=i
        packets+=x['packets']
    check(max(stops)/1000==rec['span_us'],'span mismatch')
    return dict(reference=ref,input_sha=rec['input_sha'],bytes=rec['bytes'],qps=len(flows),
                observed=checked['observed'],pfc=rec['pfc_pause'],packets=packets,
                fct_sha=sha(w/'fct.txt'),binary=checked['executable'],first_ns=stops[1],
                second_ns=max(stops)-stops[1],last0=last[0],last1=last[1])


def trial(n,seed,index):
    flows = control(n,seed,index)
    check_control(n,index,flows)
    return dict(n=n,seed=seed,index=index,**measure(f'control-{n}-{seed}-{index}',n,seed,flows))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=3,choices=range(1,5))
    parallel(CONTROLS,trial,cli.parse_args().workers,OUT/'control.csv')
