"""Exploratory decomposition of saved time without identifying a causal bottleneck."""
import argparse
from statistics import mean
import numpy as np
from .ready_moe_audit import OUT,CASES,SEEDS,WIDTH,read,encode,check
from .ready_moe import BATCHES,pack,unpack,allocate,place,demand,signature


def extremal(info):
    """Construct a compatible integer count matrix minimizing the baseline peak."""
    n = len(info.racks)
    x = np.zeros((n,n),dtype=np.int64)
    for i,col in info.columns.items():
        x[:,i] = col
    for leaf in range(n//8):
        group = range(leaf*8,leaf*8+8)
        hidden = [i for i in group if i not in info.columns]
        z = info.racks[:,leaf]-x[:,group].sum(axis=1)
        check((z>=0).all() and (z<=len(hidden)*64).all(),'impossible leaf multiplicity')
        if not hidden:
            continue
        # Concatenate source residuals and cycle through the hidden column labels.
        offset = z.cumsum()-z
        k = len(hidden)
        x[:,hidden] = (z//k)[:,None]+((np.arange(k)-offset[:,None])%k < (z%k)[:,None])
    check(x.min()>=0 and x.max()<=64 and (x.sum(axis=1)==512).all(),'token multiplicity')
    check(np.array_equal(x.reshape(n,-1,8).sum(axis=2),info.racks),'changed leaf totals')
    # Assign each expert a consecutive block of token IDs modulo 64 in its source row.
    expert = np.repeat(np.tile(np.arange(n),n),x.ravel()).reshape(n,8,64)
    check((np.diff(np.sort(expert,axis=1),axis=1)>0).all(),'repeated expert for token')
    return x


def certify(rows):
    decisions = {(int(r['n']),r['case'],int(r['seed']),r['method']):r for r in rows}
    proofs = []
    for n,c,s in BATCHES:
        d = demand(n,c,s)
        pairs = place(d.history,'hot',3*n//32)
        for m,index in (('thin',7),('probe',9)):
            info = unpack(d.history,pairs,index,pack(d,pairs,index))
            bound,q = allocate(info,pairs,False)
            x = extremal(info)
            physical = x.sum(axis=0)
            for e,g in pairs:
                physical[e] -= q[e]
                physical[g] += q[e]
            r = decisions[n,c,s,m]
            check(bound==physical.max()==int(r['witness'])<=int(r['cpu_cap']),'not tight')
            proofs.append(dict(n=n,case=c,seed=s,method=m,lower_limit=bound,
                               realized_peak=int(physical.max()),actual_peak=int(r['cpu_cap']),
                               proof_sha=signature(x)))
    return proofs


def derive(rows):
    pairs = {(int(r['n']),r['case'],int(r['seed']),r['method']):r for r in rows}
    check(len(rows)==len(pairs)==len(CASES)*len(SEEDS)*5,'unpaired records')
    out = []
    for n,c in CASES:
        agg = {}
        for m in ('cpu','probe','thin','full','always'):
            g = [pairs[n,c,s,m] for s in SEEDS]
            bounds = [2*int(r['incoming'])*WIDTH*8/400/1000 for r in g]
            residual = [float(r['service_us'])-b for b,r in zip(bounds,g,strict=True)]
            check(min(residual)>=0,'below ingress lower bound')
            agg[m] = dict(control=mean(float(r['control_us']) for r in g),
                          bound=mean(bounds),rest=mean(residual),
                          total=mean(float(r['total_us']) for r in g))
        for a,b in (('cpu','probe'),('cpu','thin'),('thin','probe'),('full','probe'),('cpu','always')):
            delta = {k:agg[a][k]-agg[b][k] for k in agg[a]}
            check(abs(delta['control']+delta['bound']+delta['rest']-delta['total'])<1e-8,
                  'invalid decomposition')
            out.append(dict(n=n,case=c,base=a,target=b,
                            **{k+'_saving_us':round(z,6) for k,z in delta.items()}))
    return out


def main(write=False):
    rows = read('decisions.csv')
    for name,body in (('limits',derive(rows)),('certificates',certify(rows))):
        text = encode(body)
        target = OUT/(name+'.csv')
        if write:
            target.write_text(text)
        check(target.read_text()==text,'different '+name)
    print('Verified 128 extremal completions and paired communication time decomposition.')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    main(**vars(p.parse_args()))
