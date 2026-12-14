"""Qwen3 expert-ID external test. Only aggregate counts leave the input directory."""
import argparse
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from itertools import product
import json
import numpy as np
from .moe_next import Demand,assign,place,signature
from .moe_next_audit import check
from .ready_moe import INDEX,pack,unpack,allocate,remote,activate
from .ready_moe_control import fabric,measure
from .moebudget import route
from .study import parallel,ROOT,rng,digest
from .ingress import solve,incoming
from tools.expert_input import BASE,checkfile,EXPECTED

OUT = ROOT/'evidence/qwen'
LAYERS = (0,9,19,28,38,47)
SEEDS = tuple(range(20301,20307))
LAYOUTS = ('identity','spread')
ITEMS = list(product(LAYOUTS,LAYERS,SEEDS))
WIDTH = 4096


def extract():
    check(all(map(checkfile,EXPECTED)),'wrong or incomplete Qwen source')
    meta = json.loads((BASE/'raw.json').read_text())
    check(meta['moe_layers']==list(range(48)) and meta['top_k']==8 and
          meta['num_experts']==128 and meta['rows_check_failures']==0,'wrong MoE trace')
    rows = meta['requests']
    check(len(rows)==1200 and [r['req'] for r in rows]==list(range(len(rows))),'bad trace ids')
    by_split = {s:[r['req'] for r in rows if r['split']==s] for s in ('calib','holdout')}
    check([len(v) for v in by_split.values()]==[905,295],'bad split')
    history = np.zeros((6,128),dtype=np.int64)
    current = np.zeros((6,6,128,128),dtype=np.int64)
    shuffled = np.random.default_rng(20601).permutation(by_split['holdout'])
    memberships = {int(r):i%6 for i,r in enumerate(shuffled)}
    sizes = Counter()
    hist_rows,used = 0,[0]*6
    with np.load(BASE/'raw.npz',allow_pickle=False) as archive:
        for r in rows:
            key = f"ids_{r['req']}_decode"
            if key not in archive:
                check(r['completion_tokens']<=1,'unexpected missing decode trace')
                continue
            a = archive[key]
            check(a.ndim==3 and a.shape[1:]==(48,8) and a.dtype==np.uint16 and
                  np.all(a<128),'bad expert ids')
            a = a[:,LAYERS,:]
            check(np.all(np.diff(np.sort(a,axis=2),axis=2)>0),'repeated expert')
            if r['split']=='calib':
                hist_rows += len(a)
                for idx in range(6):
                    history[idx] += np.bincount(a[:,idx,:].ravel(),minlength=128)
    with np.load(BASE/'raw.npz',allow_pickle=False) as archive:
        for i in shuffled:
            b = memberships[int(i)]
            key = f'ids_{i}_decode'
            if key not in archive:
                continue
            a = archive[key]
            sizes[b] += len(a)
            a = a[:8192-used[b],LAYERS,:]
            src = (np.arange(len(a))+used[b])%128
            for j in range(6):
                np.add.at(current[b,j],(src[:,None],a[:,j,:]),1)
            used[b] += len(a)
    check(used==[8192]*6 and np.all(current.sum(axis=-1)==512),'underfilled batch')
    print('calibration rows',hist_rows,'available holdout per group',list(sizes.values()))
    return dict(history=history.astype('<i8'),current=current.astype('uint8'),
                sizes=np.array([sizes[b] for b in range(6)],dtype='<i8'))


def build():
    data = extract()
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/'counts.npz',**data)


@lru_cache(None)
def tables():
    with np.load(OUT/'counts.npz',allow_pickle=False) as f:
        return {k:f[k].astype('int64') for k in f.files}


def placement(history,name):
    check(name in LAYOUTS,'bad layout')
    if name=='identity':
        return list(range(128))
    racks = [[] for _ in range(16)]
    load = [0]*16
    for e in sorted(range(128),key=lambda j:(-history[j],j)):
        r = min((k for k in range(16) if len(racks[k])<8),key=lambda j:(load[j],j))
        racks[r].append(e)
        load[r] += int(history[e])
    order = sum(racks,[])
    check(sorted(order)==list(range(128)),'bad static order')
    return order


def demand(name,layer,seed):
    idx = LAYERS.index(layer)
    h = tables()['history'][idx]
    m = tables()['current'][SEEDS.index(seed),idx]
    order = placement(h,name)
    return Demand(h[order],np.ascontiguousarray(m[:,order]),rng(seed,65104).permutation(128),64)


def schedule(seed,x):
    matrix = [(int(s),int(8*r+s%8),int(x[s,r])*WIDTH) for s,r in zip(*np.nonzero(x))]
    rng(seed,65105).shuffle(matrix)
    back = [(v,u,b) for u,v,b in matrix]
    rng(seed,65308).shuffle(back)
    return [replace(f,job=0,step=i) for i,m in enumerate((matrix,back))
            for f in route(m,fabric(128),{},'greedy')]


@lru_cache(None)
def choices(name,layer,seed):
    d = demand(name,layer,seed)
    pairs = place(d.history,'hot',12)
    opts,unique = {},{}
    for method,index in INDEX.items():
        info = unpack(d.history,pairs,index,pack(d,pairs,index))
        bound,q = allocate(info,pairs,method!='cpu')
        x = remote(info,pairs,q,d.sources)
        if method=='cpu':
            cpu_q,cpu_x = q,x
        active = method=='always' or (method!='cpu' and activate(cpu_x,x))
        if not active:
            q,x = cpu_q,cpu_x
        actual,peak = incoming(d,pairs,q)
        check(np.array_equal(actual,x),'summary lost activations')
        if method=='cpu':
            cap = peak
            exact,cut = solve(d,pairs,cap)
            best = int(incoming(d,pairs,exact)[0].sum(axis=0).max())
        count = int(x.sum(axis=0).max())
        check(peak<=cap and bound<=cap and best<=count,'invalid task or ingress cap')
        owner = unique.setdefault(x.tobytes(),method)
        ref = f'qwen-{name}-{layer}-{seed}-{owner}'
        opts[method] = (owner,x,dict(layout=name,layer=layer,seed=seed,method=method,index=index,
            reference=ref,active=int(active),peak=peak,cap=cap,witness=bound,arrival=count,
            optimum=best,cut=cut,bytes_total=2*int(x.sum())*WIDTH,logical_sha=signature(d.current),
            pair_sha=signature(pairs),plan_sha=signature(x)))
    return opts


def grid():
    return [(*key,m) for key in ITEMS for m,(owner,x,meta) in choices(*key).items() if m==owner]


def trial(name,layer,seed,method):
    owner,x,meta = choices(name,layer,seed)[method]
    check(owner==method,'duplicate')
    return measure(meta['reference'],128,seed,schedule(seed,x))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--extract',action='store_true')
    cli.add_argument('--run',action='store_true')
    args = cli.parse_args()
    if args.extract:
        build()
    if args.run:
        jobs = grid()
        print(len(jobs),'distinct plans',flush=True)
        parallel(jobs,trial,3,OUT/'runs.csv')
