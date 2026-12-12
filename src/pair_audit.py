"""Summarize pair synchronization separately from the original global-barrier study."""
from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from .pair import TABLE,OUT,GROUPS,KEYS,design,references,sample
from .pair_example import example
from .study import write_csv

COMPARISONS=OUT/'pair_contrasts.csv'
TIMES=OUT/'pair_clocks.csv'
SIGNATURE=['topology_sha','seed','input_sha','binary','scope']
CONTRASTS=(('plain','best'),('kitor','best'),('best','auto'),('eight','auto'))


def validate(data,raw=False):
    records=design()
    if list(data[KEYS].itertuples(index=False,name=None))!=records or data.isna().any().any():
        raise ValueError('corrupt or incomplete case list')
    for name in ['input_sha','topology_sha','clock_sha','ports_sha','global_fct_sha','fct_sha','binary']:
        if not data[name].str.fullmatch('[0-9a-f]{64}').all():raise ValueError('bad hash')
    if data.binary.nunique()!=1:raise ValueError('different paired simulator binaries')
    if (data.groupby(SIGNATURE).nunique().drop(columns=['mapping'])>1).any().any():
        raise ValueError('identical input, different observation')
    original=references()
    if raw:
        rebuilt=pd.DataFrame(sample(*key,raw=True) for key in records)
        pd.testing.assert_frame_equal(data,rebuilt,check_exact=True)
    for key,r in zip(records,data.itertuples()):
        ref=original[key[:4]]
        leaves,width=GROUPS[r.suite][:2]
        if (r.ranks!=leaves*width or r.width!=width or
            any(getattr(r,k)!=getattr(ref,k) for k in ['qps','checked','bytes','input_sha','topology_sha'])
            or round(ref.span_us*1000)!=r.global_ns or r.global_fct_sha!=ref.fct_sha
            or not 0<r.fixed_ns<=r.global_ns or not 0<r.critical_ns<=r.span_ns or r.pfc<0
            or not 0<=r.early<r.ranks*(r.ranks.bit_length()-1) or not 0<=r.early_bytes<r.bytes
            or bool(r.early)!=bool(r.early_bytes) or not 0<=r.prefix<=r.qps):
            raise ValueError('bad pair timing or reference')
        if r.scope=='global' and (r.early or r.critical_ns!=r.fixed_ns or ref.pfc!=r.pfc):
            raise ValueError('global mode differs')
        if r.scope=='pair' and r.span_ns!=r.critical_ns:
            raise ValueError('local critical path does not recover measured time')
        if not r.early and (r.span_ns!=r.global_ns or r.fct_sha!=r.global_fct_sha or r.prefix!=r.qps):
            raise ValueError('unchanged releases, changed outcome')
    return data[data.scope=='pair'].copy()


def summary(x):
    x=np.asarray(x)
    resampled=np.random.default_rng(8911).choice(x,size=(10000,len(x)),replace=True)
    return (float(x.mean()),*map(float,np.quantile(resampled.mean(axis=1),[.025,.975])))


def compare(g,base,new):
    a,b=[g[g.mapping==m].set_index('seed',verify_integrity=True).sort_index() for m in (base,new)]
    if (not a.index.equals(b.index) or a.empty or
        not a[['topology_sha','bytes']].equals(b[['topology_sha','bytes']])):
        raise ValueError('not paired')
    global_gain=100*(1-b.global_ns/a.global_ns)
    pair_gain=100*(1-b.span_ns/a.span_ns)
    result=dict(base=base,target=new,n=len(a),changed=int((a.input_sha!=b.input_sha).sum()))
    for name,x in [('global',global_gain),('pair',pair_gain),('delta',pair_gain-global_gain)]:
        for k,v in zip(('mean','low','high'),summary(x)):result[name+'_'+k]=v
        for key,v in [('wins',x>0),('ties',x==0),('losses',x<0)]:result[name+'_'+key]=int(v.sum())
    return result


def tables(local):
    contrasts=[]
    times=[]
    for (tag,c),g in local.groupby(['suite','count']):
        for method,target in CONTRASTS:
            if method not in set(g.mapping):continue
            contrasts.append(dict(suite=tag,count=c,**compare(g,method,target)))
        for mode,m in g.groupby('mapping'):
            times.append(dict(suite=tag,count=c,mapping=mode,n=len(m),
                global_us=m.global_ns.mean()/1000,fixed_us=m.fixed_ns.mean()/1000,
                pair_us=m.span_ns.mean()/1000,
                saved_wait_us=(m.global_ns-m.fixed_ns).mean()/1000,
                duration_change_us=(m.span_ns-m.fixed_ns).mean()/1000,
                early_volume_pct=100*(m.early_bytes/m.bytes).mean(),
                early_pairs_pct=100*(m.early/(m.ranks*m.ranks.map(lambda n:int(n).bit_length()-1))).mean(),
                pair_over_global=100*(1-m.span_ns/m.global_ns).mean()))
    return pd.DataFrame(contrasts),pd.DataFrame(times)


def checked(write=False,raw=False):
    d=pd.read_csv(TABLE)
    local=validate(d,raw)
    example(local,write=write,raw=raw)
    print('local',len(local),'distinct',len(local.drop_duplicates(SIGNATURE)),
          'early exchanges',local.early.sum(),'prefix QPs',local.prefix.sum(),
          'QPs',local.qps.sum(),'observed',local.checked.sum(),'bytes',local.bytes.sum())
    print('matched global controls',len(d)-len(local))
    results=tables(local)
    for file,frame in zip((COMPARISONS,TIMES),results):
        if write:write_csv(file,frame.to_dict('records'))
        pd.testing.assert_frame_equal(frame,pd.read_csv(file),atol=1e-12,rtol=1e-12)
    return local,*results


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--write',action='store_true')
    cli.add_argument('--raw',action='store_true')
    args=cli.parse_args()
    raw,contrasts,times=checked(write=args.write,raw=args.raw)
    print(contrasts[['suite','count','base','target','n','global_mean','pair_mean','pair_low','pair_high',
                     'pair_wins','pair_ties','delta_mean']].round(3).to_string(index=False))
