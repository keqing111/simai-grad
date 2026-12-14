"""Independent 16-leaf tests with public input lengths and timestamp sensitivity."""
import argparse
from dataclasses import replace
from .fabric import Spec,demands
from .lab import Fabric
from .pilots import allreduce
from .protect_build import build_variant,replace_once
from .shared_next import RAW,CAP,ITERS,split
from .shared_next_build import controller
from .study import execute,parallel

DEST = RAW/'holdout_build'
EXE = DEST/'SimAISharedHoldout'
FAB = Fabric(16,8,4)
N = 384
SHAPES = ('conversation','toolagent')
SEEDS = tuple(range(17401,17407))
METHODS = ('iso','pin','static','fit','part-fit','part-static','part-idle','part-clock',
           'part-idle256','part-fit256','part-fit1024','part-fit5','part-clock5')
TRIALS = [(shape,seed,m) for seed in SEEDS for shape in SHAPES for m in METHODS]


def clock(routing,replay):
    routing,replay = controller(routing,replay)
    routing = replace_once(routing, 'guard=="fit","invalid guard"',
                           'guard=="fit" || guard=="clock","invalid guard"')
    hook = '                if (guard=="fit" && cost.finish+5000>until.at(k)-decision) continue;'
    routing = replace_once(routing,hook,hook+'''
                if (guard=="clock" && 8.*d.size/100+5000>until.at(k)-decision) continue;''')
    return routing,replay


def inputs(shape,seed,shift):
    spec = Spec(hosts=96,per_leaf=6,spines=4,n=N,scale=512,choices=4,load=.55,
                shape=shape,offset=100+(seed-17401)*1900,jitter=True)
    def node(h):
        return h//6*8+h%6
    original = []
    for f in demands(spec,seed):
        original.append(replace(f,src=node(f.src),dst=node(f.dst),start_ns=f.start_ns+shift,
                                offers=tuple(replace(x,dst=node(x.dst)) for x in f.offers)))
    for j in range(2):
        original.extend(allreduce([i*8+6+j for i in range(16)],2**20,'rab',
                                  job=j,iters=ITERS,compute=150000))
    return spec,original


def setup(shape,seed,method):
    if (shape,seed,method) not in TRIALS:
        raise ValueError('outside holdout grid')
    spec,original = inputs(shape,seed,2_000_000_000 if method=='iso' else 0)
    guard = 'pin' if method=='iso' else method.removeprefix('part-').rstrip('0123456789')
    flows = original
    if method.startswith('part-'):
        b = CAP//2 if method.endswith('256') else CAP*2 if method.endswith('1024') else CAP
        flows = split(original,N,b)
        if method.endswith('5'):
            flows = [replace(f,gap_ns=5000) if f.job>=8 and f.step else f for f in flows]
    return RAW/f'{shape}-{seed}-{method}',spec,original,flows,f'prio-{guard}-joint+social'


def trial(shape,seed,method):
    w,m,_,flows,policy = setup(shape,seed,method)
    result = execute(w,FAB,flows,policy,seed,binary=EXE,audit=True,timeout=600)
    return dict(shape=shape,seed=seed,method=method,qps=result['n'],
                input_sha=result['input_sha'],elapsed_s=result['elapsed_s'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',action='store_true')
    p.add_argument('--workers',type=int,choices=range(1,5),default=4)
    args = p.parse_args()
    if args.build:
        build_variant(DEST,EXE,clock,'shared_holdout')
    else:
        parallel(TRIALS,trial,args.workers,RAW/'holdout.csv')
