"""SimAI stress test without revealing the length of the next compute interval."""
import argparse
from dataclasses import replace
from itertools import product
import random

from .lab import ROOT,render
from .mixed import Mix,shared_inputs
from .protect import FAB
from .shared_next import split,N,ITERS
from .gap_prediction_build import RAW,EXE
from .study import digest,execute,parallel,sha

OUT = ROOT/'followup/gaps'
SEEDS = range(19601,19609)
SCENES = ('jitter','phase')
GUARDS = dict(iso='pin',pin='pin',whole='fit',static='static',exact='fit',
              idle='idle',nominal='nominal',clock='clock',history='history')
ITEMS = list(product(SCENES,SEEDS,GUARDS))


def intervals(scene,seed,job):
    if scene not in SCENES or job not in (0,1):
        raise ValueError('unknown phase')
    values = [75000]*9+[150000]+[225000]*9
    if scene=='jitter':
        random.Random(seed+job*170017).shuffle(values)
    elif (seed+job)%2:
        values.reverse()
    return values


def setup(scene,seed,method):
    mix = Mix(jobs=2,n=N,scale=512,load=.55,train_bytes=1<<20,iters=ITERS)
    original = shared_inputs(mix,seed)
    gaps = [intervals(scene,seed,j) for j in range(2)]
    parent = [replace(f,gap_ns=gaps[f.job][f.step//6-1]) if f.gap_ns else f for f in original]
    if sum(bool(f.gap_ns) for f in parent)!=19*2*8:
        raise ValueError('wrong iteration count')
    if method=='iso':
        flows = [replace(f,start_ns=f.start_ns+2_000_000_000) if f.job<0 else f for f in parent]
    elif method in ('pin','whole'):
        flows = parent
    else:
        flows = split(parent,N)
    return parent,flows,'prio-'+GUARDS[method]+'-joint+social'


def trial(scene,seed,method):
    parent,flows,policy = setup(scene,seed,method)
    w = RAW/f'{scene}-{seed}-{method}'
    rec = execute(w,FAB,flows,policy,seed,binary=EXE,audit=True,timeout=900)
    return dict(scene=scene,seed=seed,method=method,qps=len(flows),
                parent_sha=digest(render(FAB,parent)),input_sha=rec['input_sha'],
                qp_sha=sha(w/'fct.txt'),flow_sha=sha(w/'flows.csv'),notices_sha=sha(w/'notices.csv'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    parallel(ITEMS,trial,p.parse_args().workers,RAW/'completed.csv')
