"""Recompute the evidence tables without an installed simulator or trace archive."""
from argparse import ArgumentParser
from functools import lru_cache
from tempfile import TemporaryDirectory
from pathlib import Path
import math
import numpy as np
import pandas as pd

from . import pressure, prefix, live
from .lab import ROOT
from .study import write_csv


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


@lru_cache(None)
def draws(n):
    return np.random.default_rng(47791+n).integers(0,n,(20000,n))


def compare(a,b,scene,old,new,metric):
    a,b = (np.asarray(x,dtype=float) for x in (a,b))
    require(len(a)==len(b) and len(a)>=4 and (a>0).all() and (b>0).all(),'invalid paired values')
    ids = draws(len(a))
    lo,hi = np.percentile(100*(1-b[ids].mean(axis=1)/a[ids].mean(axis=1)),[2.5,97.5])
    return dict(scene=scene,base=old,new=new,metric=metric,pairs=len(a),
                base_avg=round(a.mean(),6),new_avg=round(b.mean(),6),
                reduction=round(100*(1-b.mean()/a.mean()),5),low=round(lo,5),high=round(hi,5),
                wins=int((a>b).sum()),ties=int((a==b).sum()),losses=int((a<b).sum()),
                worst=round(min(100*(1-b/a)),5),avg_pair_pct=round((100*(1-b/a)).mean(),5))


def effects(f,scene,pairs,metrics,shared):
    for x,y in pairs:
        a,b = [f[f.method==m].set_index('seed').sort_index() for m in (x,y)]
        require(a.index.is_unique and a.index.equals(b.index) and a[shared].equals(b[shared]),
                f'unpaired inputs {scene} {x} {y}')
        for k in metrics:
            yield compare(a[k],b[k],scene,x,y,k)


def prior():
    p = ROOT/'results'
    d = pd.read_csv(p/'diversity/portfolio_limits.csv')
    for rule in ('dense','fast_dense'):
        for payload in [1<<16,1<<20]:
            f = d[(d['count']==32)&(d.rate==25)&(d.service_ns==0)&(d.payload==payload)&(d.rule==rule)]
            yield from effects(f.rename(columns={'mapping':'method'}),f'{rule}-{payload}',
                               [('best','auto')],['span_us','bound_us'],['topology_sha','bytes'])
    d = pd.read_csv(p/'mixed.csv')
    for count in (1,2):
        f = d[(d.jobs==count)&((d.shift_ns==2000000000)|
              ((d.visibility=='known')&(d.policy=='joint+social')&(d.shift_ns==0)))].copy()
        f['method'] = np.where(f.shift_ns==0,'overlap','alone')
        yield from effects(f,f'train-{count}',[('alone','overlap')],['train_jct_us'],
                           ['training_bytes','training_ports','training_flows','compute_ns','iters'])
    d = pd.read_csv(p/'diversity/exchange_large.csv')
    for rate in (25,50):
        f = d[(d['shape']=='hot')&(d.low==rate)]
        yield from effects(f.rename(columns={'policy':'method'}),f'moe-{rate}',[('count','quota')],
                           ['cct_us','p95_message_us','qp_count'],['logical_sha','bytes'])


def grid(mod,fields,extra=False):
    f = pd.read_csv(mod.ALT if extra else mod.OUT)
    view = f if mod is pressure else f.assign(seed=f.seed-(14001 if mod is live else 13001))
    expected = mod.ADDITIONAL if extra else mod.ITEMS
    require(list(view[fields].itertuples(index=False,name=None))==expected,'incomplete or misordered grid')
    for k in ['binary',*[x for x in f if x.endswith('_sha')]]:
        require(f[k].str.fullmatch('[0-9a-f]{64}').all(),'malformed receipt')
    require(f.binary.nunique()==1 and f.notna().all().all() and (f.checked>0).all(),'mixed binary or missing observations')
    grouped = f.groupby(['input_sha','seed']+(['policy'] if 'policy' in f else []))
    require(grouped.qp_sha.nunique().max()==1,'identical replay diverged')
    return f


def ar():
    d = grid(pressure,['scene','seed','method'])
    pairs = [('equal','avoid'),('equal','weight'),('equal','shift'),('equal','rotate'),
             ('avoid','order'),('avoid','shift'),('near','order'),('near','shift'),
             ('order','shift'),('weight','reorder'),('weight','rotate'),('reorder','rotate'),
             ('weight','shift'),('shift','rotate'),('avoid','weight')]
    require((d.bytes==2*127*d['size']).all() and (d.checked==d.qps-512+d.affected).all(),
            'invalid collective accounting')
    require((d[d.affected>0].bg_min_us>d[d.affected>0].span_us+50).all(),'uncovered collective')
    require((d[d.scene.isin(['clean','pair','aligned'])].conflicts==0).all(),'unexpected direction mismatch')
    for _,u in d[d.scene.isin(['stale','full','small'])].groupby('seed'):
        require(u.bg_sha.nunique()==1,'change in background')
    for name,f in d.groupby('scene'):
        metrics = ['span_us','qps']+([] if name=='clean' else ['bg_mean_us','bg_max_us'])
        yield from effects(f,name,pairs,metrics,['bg_sha','affected','size','bytes'])


def kv(active):
    module = live if active else prefix
    cols = (['scene','shape'] if active else ['shape','blocks'])+['seed','method']
    d = grid(module,cols)
    require((d.n==d.checked).all() and (d.n==256).all() and (d.min_bytes<=d.bytes).all()
            and (d.bytes<=d.uncached_bytes).all(),'invalid KV accounting')
    policies = live.METHODS if active else prefix.POLICIES
    require((d.method.map(policies)==d.policy).all(),'wrong policies')
    exact = d.loc[~d.method.isin(['cap','free'])]
    require((exact.excess==0).all() and (exact.bytes==exact.min_bytes).all(),'non-minimal selection')
    cap = d[d.method=='cap']
    require(((cap.bytes-cap.min_bytes)<=cap.excess*prefix.BLOCK).all()
            and (cap.bytes*10<=cap.min_bytes*11).all(),'over budget')
    common = ['parent_sha','n','offset','uncached_bytes']
    if active:
        require((d.changed>0).all() and d.reference.nunique()==1,'unchanged cache or inconsistent reference')
    else:
        common += ['tied','min_bytes','no_hit','differing','relaxed']
    pairs = [('first','rack'),('first','tied'),('rack','tied'),('first','free'),
             ('self' if active else 'count','tied'),('tied','cap'),('tied','free'),
             ('cap','free'),('rack','free')]
    for (shape,kind),g in d.groupby(['shape','scene' if active else 'blocks']):
        require(g.offset.nunique()==6,'wrong windows')
        if not active:
            require(g[g.method.isin(['rack','count','tied'])].groupby('seed').input_sha.nunique().max()==1,
                    'unequal candidate filters')
        yield from effects(g,f'{shape}-{kind}',pairs,['mean_us','p95_us','bytes'],common)
    if active:
        addon = grid(live,cols,True)
        require((addon.method.map(live.EXTRA)==addon.policy).all() and
                (addon.n==addon.checked).all() and (addon.n==256).all() and
                (addon.min_bytes<=addon.bytes).all() and (addon.bytes<=addon.uncached_bytes).all() and
                (addon.binary==d.binary.iloc[0]).all() and (addon.reference==d.reference.iloc[0]).all(),
                'additional controls mismatch')
        both = pd.concat([d,addon])
        for (shape,kind),g in both[both.scene!='large'].groupby(['shape','scene']):
            tests = [(m,'free') for m in live.EXTRA]+[('rack','split')]
            yield from effects(g,f'{shape}-{kind}',tests,['mean_us','p95_us','bytes'],common)


def sparse_probability(leaves,spines=4):
    if leaves<2 or leaves&(leaves-1) or spines<1:
        raise ValueError('expected a nontrivial power-of-two hypercube')
    return math.log2(leaves)/(leaves-1)*(1-1/spines)


SOURCES = {'prior':prior,'pressure':ar,'prefix':lambda:kv(False),'live':lambda:kv(True)}


def run(name,check):
    p = ROOT/'studies'/name/'effects.csv'
    rows = list(SOURCES[name]())
    if check:
        with TemporaryDirectory() as tmp:
            q = Path(tmp)/'regen.csv'
            write_csv(q,rows)
            require(q.read_bytes()==p.read_bytes(),f'stale comparison {p}')
    else:
        write_csv(p,rows)
    print(name,len(rows),'comparisons')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--only',choices=list(SOURCES),nargs='+',default=list(SOURCES))
    args = cli.parse_args()
    for name in args.only:
        run(name,args.check)
