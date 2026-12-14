"""Packet simulation for the registered training gap experiment."""
import argparse
from dataclasses import replace
from .lab import ROOT
from .mixed import Mix,shared_inputs
from .protect import FAB
from .shared_next_build import EXE
from .study import execute,parallel

RAW = ROOT/'runs/shared_next'
OUT = ROOT/'followup/shared'
CAP = 512*1024
N = 192
ITERS = 20
SEEDS = tuple(range(17301,17307))
RATES = (55,35,75)
METHODS = ('static','pin','idle','fit','part-fit','part-static','part-idle')
TRIALS = [(rate,seed,m) for rate in RATES for seed in SEEDS
          for m in (('iso',) if rate==55 else ())+METHODS]


def split(flows,n,cap=CAP):
    """Keep the initial KV and training QP IDs stable; append continuations."""
    if cap<=0 or not 0<n<=len(flows):
        raise ValueError('bad chunking')
    first,tail = [],[]
    for i,f in enumerate(flows[:n]):
        if f.job!=-1 or not f.offers or any(a.size!=f.size for a in f.offers):
            raise ValueError('requires equal-byte candidate set')
        for step,pos in enumerate(range(0,f.size,cap)):
            b = min(cap,f.size-pos)
            part = replace(f,size=b,job=8+i,step=step,offers=tuple(
                replace(a,size=b) for a in f.offers))
            (tail if step else first).append(part)
    return first+flows[n:]+tail


def setup(rate,seed,method):
    if (rate,seed,method) not in TRIALS:
        raise ValueError('outside the registered cell set')
    mix = Mix(jobs=2,n=N,scale=512,load=rate/100,train_bytes=2**20,iters=ITERS,
              shift_ns=2_000_000_000 if method=='iso' else 0)
    original = shared_inputs(mix,seed)
    flows = split(original,N) if method.startswith('part-') else original
    guard = 'pin' if method=='iso' else method.removeprefix('part-')
    return RAW/f'{rate}-{seed}-{method}',mix,original,flows,f'prio-{guard}-joint+social'


def trial(rate,seed,method):
    w,m,_,flows,policy = setup(rate,seed,method)
    result = execute(w,FAB,flows,policy,seed,binary=EXE,audit=True,timeout=600)
    return dict(rate=rate,seed=seed,method=method,qps=result['n'],
                input_sha=result['input_sha'],elapsed_s=result['elapsed_s'])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,choices=range(1,5),default=4)
    args = p.parse_args()
    parallel(TRIALS,trial,args.workers,RAW/'completed.csv')
