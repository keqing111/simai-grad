"""Fresh matched trials separating concurrent-flow weights from rack ordering."""
import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from .collective_next import OUT, RAW, START, NET, prepare, snapshots, measure, parallel, digest, render
from .diagnostics import read
from .study import write_csv
from .recheck import require, effects

SEEDS = range(18801,18809)
METHODS = ('equal','plain80','order80','count','reorder')


def inputs(count,seed):
    if count not in (1,2,4):
        raise ValueError('bad multiplicity')
    _,recent,bg = snapshots('steady',seed)
    flows = [replace(f,src=f.src+i,dst=f.dst+i,size=f.size//count)
             for f in bg for i in range(count)]
    return recent,flows


def grid():
    events,jobs = [],[]
    for b,seed in product((1,2,4),SEEDS):
        _,flows = inputs(b,seed)
        for method in METHODS:
            action = {'count':'plain80','reorder':'order80'}.get(method,method) if b==1 else method
            events.append(dict(scene=b,seed=seed,method=method,reference=f'b{b}-{seed}-{action}',
                               bg_sha=digest(render(NET,flows))))
            if action==method:
                jobs.append((b,seed,action))
    return events,jobs


def trial(b,seed,method,extended=False):
    obs,bg = inputs(b,seed)
    if extended:
        require(b==4,'only the four-flow condition needs separate coverage')
        bg = [replace(f,size=f.size*4) for f in bg]
    mapping = 'best' if method in ('order80','reorder') else 'plain'
    rule = 'equal' if method=='equal' else 'dense'
    rate = round(400/(4+b)) if method in ('reorder','count') else 80
    label = 'extended' if extended else f'b{b}'
    rec = measure(f'{label}-{seed}-{method}',seed,*prepare(bg,obs,seed,mapping,rule,rate),
                  drain=(b==4 and not extended))
    if not extended:
        last = START + round(1000*rec['span_us'])
        rec['early_bg'] = sum(x['finish_ns']<=last for x in read(RAW/rec['reference'])[:len(bg)])
    return rec


def verify(write=False,raw=False):
    items,jobs = grid()
    d = pd.read_csv(OUT/'holdout.csv',float_precision='round_trip')
    require(d.reference.tolist()==[f'b{b}-{s}-{m}' for b,s,m in jobs],'incomplete holdout')
    ext = pd.read_csv(OUT/'extended.csv',float_precision='round_trip')
    keys = list(product(SEEDS,METHODS))
    require(ext.reference.tolist()==[f'extended-{s}-{m}' for s,m in keys],'incomplete extension')
    for table in (d,ext):
        for k in ('bg_sha','input_sha','qp_sha','binary'):
            require(table[k].str.fullmatch('[a-f0-9]{64}').all(),'bad digest')
        require(table.notna().all().all(),'missing measurement')
    if raw:
        for entry,job in zip(d.to_dict('records'),jobs,strict=True):
            require(trial(*job)==entry,'changed raw run')
        for entry,(s,m) in zip(ext.to_dict('records'),keys,strict=True):
            require(trial(4,s,m,True)==entry,'changed extended run')
    f = pd.DataFrame(items).merge(d,on=['bg_sha','reference'],how='left',validate='many_to_one')
    require(len(f)==120 and f.notna().all().all() and d.binary.nunique()==1,'unmatched background')
    require((f.qps==5632).all() and (f.checked==f.qps-512+16*f.scene).all(),'QP mismatch')
    require((f.early_bg.between(0,16*f.scene)).all() and
            ((f.early_bg==0)==(f.bg_min_us>f.span_us+START/1000)).all(),'bad coverage count')
    require((f.loc[f.scene<4,'early_bg']==0).all(),'uncovered one/two-flow group')
    require((ext.qps==5632).all() and (ext.checked==ext.qps-512+64).all(),'extended QP mismatch')
    require((ext.bg_min_us>ext.span_us+START/1000).all(),'uncovered extended group')
    ext['seed'],ext['method'] = zip(*keys)
    ext['scene'],ext['early_bg'] = '4_long',0
    for s,g in ext.groupby('seed'):
        flows = [replace(x,size=x.size*4) for x in inputs(4,s)[1]]
        require((g.bg_sha==digest(render(NET,flows))).all(),'changed extended background')
    f = pd.concat([f,ext],ignore_index=True)
    require(f.binary.nunique()==1 and f.groupby(['seed','input_sha']).qp_sha.nunique().max()==1,
            'binary or execution mismatch')
    pairs = [('count','reorder'),('equal','reorder'),('order80','reorder'),
             ('plain80','order80'),('equal','order80'),('plain80','count')]
    stats = []
    for b,g in f.groupby('scene',sort=False):
        stats.extend(effects(g,b,pairs,['span_us','bg_max_us','bg_mean_us'],['bg_sha']))
    target = OUT/'holdout_effects.csv'
    if write:
        write_csv(target,stats)
    else:
        with TemporaryDirectory() as tmp:
            copy = Path(tmp)/target.name
            write_csv(copy,stats)
            require(target.read_bytes()==copy.read_bytes(),'holdout contrast mismatch')
    print(len(d)+len(ext),'trials',len(f),'policies',len(stats),'comparisons')
    print(f.groupby(['scene','method']).span_us.mean().unstack().round(3))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true')
    p.add_argument('--extend',action='store_true')
    p.add_argument('--write',action='store_true')
    p.add_argument('--raw',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    a = p.parse_args()
    if a.extend:
        parallel([(4,s,m,True) for s,m in product(SEEDS,METHODS)],trial,a.workers,OUT/'extended.csv')
        raise SystemExit
    if a.run:
        parallel(grid()[1],trial,a.workers,OUT/'holdout.csv')
        raise SystemExit
    verify(a.write,a.raw)
