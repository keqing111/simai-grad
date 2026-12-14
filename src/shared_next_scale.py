"""Larger per-token payload, new windows, paired timestamps and endpoints."""
from dataclasses import replace
from .fabric import Spec,demands
from .pilots import allreduce
from .shared_next import RAW,CAP,ITERS,split
from .shared_next_holdout import FAB,EXE,SHAPES
from .study import execute,parallel

N = 64
OFFSETS = (1300,3300,6800,8700)
SEEDS = tuple(range(17501,17505))
METHODS = ('iso','pin','static','fit','part-fit','part-idle256','part-clock','part-fit5')
TRIALS = [(shape,seed,m) for seed in SEEDS for shape in SHAPES for m in METHODS]


def setup(shape,seed,method):
    if (shape,seed,method) not in TRIALS:
        raise ValueError('outside larger-payload grid')
    spec = Spec(hosts=96,per_leaf=6,spines=4,n=N,scale=64,choices=4,load=.55,
                shape=shape,offset=OFFSETS[seed-17501],jitter=True)
    def node(h):
        return h//6*8+h%6
    original = []
    shift = 2_000_000_000 if method=='iso' else 0
    for f in demands(spec,seed):
        original.append(replace(f,src=node(f.src),dst=node(f.dst),start_ns=f.start_ns+shift,
                                offers=tuple(replace(x,dst=node(x.dst)) for x in f.offers)))
    for j in range(2):
        original.extend(allreduce([i*8+6+j for i in range(16)],2**20,'rab',
                                  job=j,iters=ITERS,compute=150000))
    guard = 'pin' if method=='iso' else method.removeprefix('part-').rstrip('0123456789')
    flows = original
    if method.startswith('part-'):
        flows = split(original,N,CAP//2 if method.endswith('256') else CAP)
        if method.endswith('5'):
            flows = [replace(f,gap_ns=5000) if f.job>=8 and f.step else f for f in flows]
    return RAW/f'{shape}-{seed}-{method}',spec,original,flows,f'prio-{guard}-joint+social'


def trial(shape,seed,method):
    w,m,_,flows,policy = setup(shape,seed,method)
    result = execute(w,FAB,flows,policy,seed,binary=EXE,audit=True,timeout=600)
    return dict(shape=shape,seed=seed,method=method,qps=result['n'],
                input_sha=result['input_sha'],elapsed_s=result['elapsed_s'])


if __name__=='__main__':
    parallel(TRIALS,trial,2,RAW/'scale.csv')
