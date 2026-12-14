"""Predeclared 32 MiB cap plus training duration controls."""
import argparse
from dataclasses import replace
from .fabric import Spec, demands
from .lab import ROOT
from .pilots import allreduce
from .shared_next import CAP, split
from .shared_next_holdout import FAB, EXE, SHAPES
from .study import execute, parallel

N = 64
LIMIT = 32 * 2**20
RAW = ROOT/'runs/shared_cap'
OUT = ROOT/'followup/shared_cap'
OFFSETS = dict(zip(range(17601, 17605), (700, 2700, 5100, 8100)))
SEEDS = tuple(OFFSETS)
METHODS = {20: ('iso','pin','fit','part-fit','cap-fit','cap-clock','cap-static'),
           40: ('iso','fit','part-fit','cap-fit')}
TRIALS = [(iters, shape, seed, m) for iters in METHODS for seed in SEEDS
          for shape in SHAPES for m in METHODS[iters]]


def cap_split(original, n):
    pieces = split(original, n)
    heads = [pieces[i] if f.size <= LIMIT else f for i,f in enumerate(original[:n])]
    return heads + original[n:] + [x for x in pieces[len(original):] if original[x.job-8].size <= LIMIT]


def setup(iters, shape, seed, method):
    if (iters,shape,seed,method) not in TRIALS:
        raise ValueError('outside registered cap grid')
    spec = Spec(hosts=96,per_leaf=6,spines=4,n=N,scale=64,choices=4,load=.55,
                shape=shape,offset=OFFSETS[seed],jitter=True)
    def node(h):
        return h//6*8 + h%6
    original = []
    shift = 2_000_000_000 if method=='iso' else 0
    for f in demands(spec,seed):
        original.append(replace(f,src=node(f.src),dst=node(f.dst),start_ns=f.start_ns+shift,
                                offers=tuple(replace(x,dst=node(x.dst)) for x in f.offers)))
    # Keep the training QP identifiers for steps 0..159 unchanged.
    jobs = [allreduce([i*8+6+j for i in range(16)],2**20,'rab',job=j,iters=iters,compute=150000)
            for j in range(2)]
    for begin in range(0, iters*8, 160):
        for job in jobs:
            original.extend(x for x in job if begin <= x.step < begin+160)
    guard = 'pin' if method=='iso' else method.split('-')[-1]
    flows = original
    if method=='part-fit':
        flows = split(original,N)
    elif method.startswith('cap-'):
        flows = cap_split(original,N)
    return RAW/f'{iters}-{shape}-{seed}-{method}',spec,original,flows,f'prio-{guard}-joint+social'


def trial(iters,shape,seed,method):
    w,_,_,flows,policy = setup(iters,shape,seed,method)
    result = execute(w,FAB,flows,policy,seed,binary=EXE,audit=True,timeout=600)
    return dict(iters=iters,shape=shape,seed=seed,method=method,qps=result['n'],
                input_sha=result['input_sha'],elapsed_s=result['elapsed_s'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,choices=range(1,5),default=4)
    parallel(TRIALS,trial,parser.parse_args().workers,RAW/'completed.csv')
