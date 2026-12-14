"""Paired counterfactuals for a new KV transfer sharing several network legs."""
from itertools import product
import argparse
import pandas as pd
from .lab import Flow,Fabric,ROOT,render
from .study import execute,digest,parallel,write_csv
from .evaluate import check_run
from .diagnostics import read
from .recheck import require

NET = Fabric(2,8,4,edge=100,trunk=100)
SEED = 23001
ROW = dict(disjoint=(1,9,1),tx=(0,9,1),rx=(1,8,1),pair=(1,9,0),triple=(0,9,0),all=(0,8,0))
OUT = ROOT/'evidence/interference'
CACHE = ROOT/'runs/interference'
OLD = (2,8,16)
ITEMS = [(a,0,0,'solo') for a in OLD]+list(product(OLD,(10,100),(64,512,2048),ROW))


def plan(a,t,b,mode):
    flows = [Flow(0,0,8,a<<20,0)]
    if mode!='solo':
        src,dst,p = ROW[mode]
        flows.append(Flow(t*1000,src,dst,b<<10,p))
    return flows


def trial(a,t,b,mode):
    f = plan(a,t,b,mode)
    w = CACHE/f'{a}-{t}-{b}-{mode}'
    m = execute(w,NET,f,'fixed',SEED,audit=True)
    c = check_run(w,dict(m,policy='fixed',seed=SEED),paths=True)
    rows = read(w)
    require(c['observed']==len(f) and m['input_sha']==digest(render(NET,f)),'wrong packet input')
    for r,x in zip(rows,f,strict=True):
        require(r['launch_ns']==x.start_ns==r['ready_ns'] and x.path==r['observed']==r['path']
                and r['bytes']==x.size and r['src']==x.src and r['dst']==x.dst,'wrong flow')
    shared = sum(rows[-1][k+'_n'] for k in ('tx','up','down','rx'))
    return dict(mib=a,start=t,kib=b,mode=mode,shared=shared,finish_ns=rows[0]['finish_ns'],
                probe_ns=rows[-1]['finish_ns']-t*1000 if b else 0,pfc=m['pfc_pause'],
                input_sha=m['input_sha'],binary=c['executable'])


def verify(write=False,raw=False):
    f = pd.read_csv(OUT/'runs.csv')
    require(list(f.iloc[:,:4].itertuples(index=False,name=None))==ITEMS,'wrong grid')
    require(f.binary.nunique()==1 and f.notna().all().all(),'missing data')
    for row,key in zip(f.to_dict('records'),ITEMS,strict=True):
        flows = plan(*key)
        require(row['input_sha']==digest(render(NET,flows)),'input mismatch')
        expected = dict(solo=0,disjoint=0,tx=1,rx=1,pair=2,triple=3,all=4)
        require(row['shared']==expected[key[-1]] and row['finish_ns']>row['start']*1000,
                'wrong overlap')
        if raw:
            require(row==trial(*key),'changed measurement')
    base = f[f.kib==0].set_index('mib').finish_ns
    f = f[f.kib>0].copy()
    require((f.mib.map(base)>f.start*1000).all() and (f.probe_ns>0).all(),'no counterfactual')
    f['actual'] = (f.finish_ns-f.mib.map(base))/1000
    remaining = f.mib*2**20-f.start*12500
    f['once'] = pd.concat([remaining,f.kib*1024],axis=1).min(axis=1)*(f.shared>0)/12500
    f['repeat'] = f.once*f.shared
    results = []
    for name,g in f.groupby('mode',sort=False):
        row = dict(mode=name,shared=int(g.shared.iloc[0]),n=len(g),actual_us=round(g.actual.mean(),5))
        for key in ('once','repeat'):
            err = g[key]-g.actual
            for col,val in [('predict',g[key].mean()),('mae',err.abs().mean()),('bias',err.mean()),
                            ('worst',err.abs().max())]:
                row[f'{key}_{col}'] = round(float(val),5)
        results.append(row)
    from .moe_next_audit import encode
    out = OUT/'summary.csv'
    if write:
        write_csv(out,results)
    require(out.read_text()==encode(results),'stale estimates')
    print(pd.DataFrame(results).to_string(index=False))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true')
    p.add_argument('--raw',action='store_true')
    a = p.parse_args()
    if a.run:
        parallel(ITEMS,trial,2,OUT/'runs.csv')
    verify(a.run,a.raw)
