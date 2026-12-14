"""Post hoc barrier diagnostics for the four-flow extension and mixed holdout."""
import argparse
import csv
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from .collective_next import OUT,RAW,START,read
from .collective_mixed import inputs
from .study import write_csv
from .recheck import require


def scope():
    for s,m in product(range(18801,18809),('count','reorder')):
        yield f'extended-{s}-{m}',s,m
    for s,m in product(range(18901,18909),('order50','joint')):
        yield f'mixed-{s}-0-{m}',s,m


def extract():
    for ref,s,m in scope():
        rows = read(RAW/ref)
        occupied = {}
        for row in rows:
            if row['job']==-1:
                key = row['src']//8,row['path']
                occupied[key] = occupied.get(key,0)+1
        if ref.startswith('mixed'):
            require(occupied=={(u,p):b for u,(p,b) in inputs(s,0)[0].items()},'mislabeled pressure')
        start = START
        for step in range(14):
            stage = [x for x in rows if x['job']==0 and x['step']==step]
            require(all(x['ready_ns']==x['launch_ns']==start for x in stage),'broken barrier')
            end = max(x['finish_ns'] for x in stage)
            last = [x for x in stage if x['finish_ns']==end]
            racks = {r for x in last for r in (x['src']//8,x['dst']//8)}
            counts = [n for (r,p),n in occupied.items() if r in racks]
            busy = sum(any((x[k]//8,x['path']) in occupied for k in ('src','dst')) for x in last)
            yield dict(reference=ref,seed=s,method=m,step=step,time_ns=end-start,tied=len(last),
                       peak=max(counts,default=0),on_busy=busy)
            start = end


def verify(raw=False,write=False):
    target = OUT/'barriers.csv'
    if write:
        write_csv(target,list(extract()))
    elif raw:
        with TemporaryDirectory() as tmp:
            duplicate = Path(tmp)/target.name
            write_csv(duplicate,list(extract()))
            require(duplicate.read_bytes()==target.read_bytes(),'stage evidence changed')
    with target.open() as file:
        rows = list(csv.DictReader(file))
    require([(x['reference'],int(x['seed']),x['method'],int(x['step'])) for x in rows]==
            [(r,s,m,i) for r,s,m in scope() for i in range(14)],'wrong stages')
    d = pd.read_csv(target)
    sources = pd.concat([pd.read_csv(OUT/name) for name in ('extended.csv','mixed.csv')])
    totals = d.groupby('reference').time_ns.sum()
    require((totals==(1000*sources.set_index('reference').span_us.loc[totals.index]).round()).all(),
            'barrier totals differ')
    require(((d.tied>0)&d.on_busy.between(0,d.tied)&d.peak.between(0,4)&(d.time_ns>0)).all(),
            'invalid last-flow count')
    d['remote'] = d.step.between(2,11)
    remote = d[d.remote & d.method.isin(['joint','order50'])]
    print(d.groupby(['method','remote']).time_ns.sum().unstack()/8000)
    print(remote.assign(has_four=remote.peak==4,on_path=remote.on_busy>0).groupby('method')
          [['has_four','on_path']].sum())


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    p.add_argument('--raw',action='store_true')
    a = p.parse_args()
    verify(a.raw,a.write)
