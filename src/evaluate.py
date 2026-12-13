"""Paired uncertainty, full-factorial coverage, and optional audit of SimAI QP logs."""
from __future__ import annotations
import argparse,csv,json,math
from dataclasses import asdict
from functools import lru_cache
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from .study import sha, digest, metrics, verify_fct, write_csv, ROOT
from .design import plan,neighbors,fair,releases
from .real import traces

groups={**plan,**traces,'neighbors':neighbors,'fair':fair,**releases}


def validate(frame,group,allow_heterogeneous=False):
    expected=set(product(range(len(group.specs)),group.seeds,group.policies))
    keys=['case','seed','policy']
    got=set(frame[keys].itertuples(index=False,name=None))
    if got!=expected or len(frame)!=len(got):
        raise ValueError(f'bad factorial coverage. Missing {len(expected-got)}, extra {len(got-expected)}')
    for i,s in enumerate(group.specs):
        block=frame.loc[frame['case']==i]
        for k,x in asdict(s).items():
            if k not in block or not (block[k]==x).all():raise ValueError(f'wrong {i} {k}')
    same=['input_sha','n']+([] if allow_heterogeneous else ['bytes'])
    if frame[same].isna().any().any() or (frame.groupby(['case','seed'])[same].nunique()!=1).any().any():
        raise ValueError('not paired')
    sample=frame[['mean_us','p95_us','p99_us','max_us','bytes','n']].to_numpy()
    if not np.isfinite(sample).all() or (sample<=0).any():raise ValueError('bad measurements')
    if (frame['p95_us']>frame['p99_us']).any() or (frame['p99_us']>frame['max_us']).any():
        raise ValueError('unordered quantiles')
    return frame


@lru_cache(maxsize=12)
def resampling(n):
    # Same index matrix for comparisons with the same ordered seeds.
    return np.random.default_rng(67500+n).integers(0,n,(20000,n))


def contrast(frame,baseline,new,metric='mean_us',allow_heterogeneous=False):
    if frame['case'].nunique()!=1:raise ValueError('select one scenario')
    a,b=[frame[frame.policy==name].set_index('seed').sort_index() for name in (baseline,new)]
    if not a.index.is_unique or not a.index.equals(b.index) or a.empty:
        raise ValueError('missing, duplicate or unmatched seed')
    keys=['input_sha','n']+([] if allow_heterogeneous else ['bytes'])
    if not a[keys].equals(b[keys]):raise ValueError('input mismatch')
    x,y=a[metric].to_numpy(float),b[metric].to_numpy(float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()) or min(x)<=0 or min(y)<0:
        raise ValueError('invalid cost')
    n=len(x)
    interval=np.full(4,np.nan)
    if n>=2:
        ids=resampling(n)
        rates=100*(1-y[ids].sum(axis=1)/x[ids].sum(axis=1))
        interval=np.quantile(rates,[.025,.975,.0125,.9875])
    return dict(case=int(a['case'].iloc[0]),baseline=baseline,new=new,metric=metric,pairs=n,
                baseline_value=float(x.mean()),new_value=float(y.mean()),
                gain_pct=float(100*(1-y.sum()/x.sum())),wins=int((y<x).sum()),ties=int((y==x).sum()),
                ci95_low=float(interval[0]),ci95_high=float(interval[1]),
                ci975_low=float(interval[2]),ci975_high=float(interval[3]))


def check_launches(flows,control_ns,service_ns):
    """Replay the admission queue in arrival order, breaking ties by input id."""
    free=0
    for f in sorted(flows,key=lambda r:r['ready_ns']):
        free=max(free,f['ready_ns'])+service_ns
        if f['launch_ns']!=free+control_ns:
            raise ValueError('incorrect controller launch time')


def check_decisions(path,row,flows,first_choices):
    """Cross-check reported costs against the local run, including pre-send waits."""
    schedule=np.loadtxt(path/'schedule_ns.txt',ndmin=1)
    if schedule.shape!=(len(flows),) or not np.isfinite(schedule).all() or (schedule<0).any():
        raise ValueError(f'invalid schedule_ns.txt in {path}')
    delay=[r['finish_ns']-r['ready_ns']+r['penalty_ns'] for r in flows]
    span=flows[-1]['ready_ns']-flows[0]['ready_ns']
    capacity=row['hosts']//(2*row['per_leaf'])*row['spines']*row['trunk']
    # Offered load uses the first advertised candidate, before the scheduler
    # can select a different prefix length and change the bytes on the wire.
    offered=8*sum(size for _,size in first_choices)/span/capacity if span else 0.
    checks=dict(link_load=offered,
                moved=sum(r['dst']!=first for r,(first,_) in zip(flows,first_choices)),
                collision=sum(r['up_n']>0 or r['down_n']>0 for r in flows)/len(flows),
                active_sources=len({r['src'] for r in flows}),
                active_decoders=len({r['dst'] for r in flows}),
                mean_control_ns=sum(r['launch_ns']-r['ready_ns'] for r in flows)/len(flows),
                mean_total_us=sum(delay)/len(delay)/1000,p95_total_us=np.quantile(delay,.95)/1000,
                schedule_p50_ns=np.quantile(schedule,.50),schedule_p95_ns=np.quantile(schedule,.95),
                schedule_mean_ns=schedule.mean())
    for key,value in checks.items():
        if key not in row or not math.isclose(row[key],value,rel_tol=1e-12,abs_tol=1e-14):
            raise ValueError(f'inconsistent {key} for {path}')


def check_cache_sources(flows):
    """Reconstruct the source counters from QP completion times under immediate feedback."""
    previous=-1
    pending={}
    for f in flows:
        t=f['ready_ns']
        if t<previous or f['launch_ns']!=t:
            raise ValueError('expected ordered cache requests with immediate launch')
        previous=t
        # Admissions are scheduled before completion events at the same timestamp.
        ends=pending.setdefault(f['src'],[])
        ends[:]=[end for end in ends if end>=t]
        if len(ends)!=f['tx_n']:
            raise ValueError('incorrect source count in cache window')
        ends.append(f['finish_ns'])


def check_netkv(row,flows,traffic):
    """Integer score in units of bit/s times time for a single equal-speed tier."""
    peak=exceeded=changed=0
    if row['policy'].startswith('netkv+'):
        for f,line in zip(flows,traffic,strict=True):
            raw=list(map(int,line.split()[8:]))
            opts=list(zip(raw[::3],raw[1::3],raw[2::3],strict=True))
            if len(opts)!=row['choices']:
                raise ValueError('wrong NetKV candidates')
            active=f['tx_n']
            def select(n):
                return min(opts,key=lambda a:8*a[1]*(1+n)+row['edge']*a[2])[0]
            if f['dst']!=select(min(active,16)):
                raise ValueError('incorrect NetKV destination')
            peak=max(peak,active)
            exceeded+=int(active>16)
            changed+=int(active>16 and select(active)!=f['dst'])
    for name,actual in [('netkv_active_max',peak),('cap_hits',exceeded),('cap_changes',changed)]:
        if row[name]!=actual:
            raise ValueError('inconsistent NetKV '+name)


def check_run(path,row,paths=False):
    p=Path(path)
    obj=json.loads((p/'manifest.json').read_text())
    conf=obj['parameters']
    if digest(json.dumps(conf,sort_keys=True))!=obj['input_signature']:
        raise ValueError(f'bad input signature {p}')
    for k in ['flows.csv','traffic.txt','topo.txt','SimAI.conf','fct.txt','pfc.txt']:
        if obj['hashes'][k]!=sha(p/k): raise ValueError(f'{k} changed in {p}')
    if row['input_sha']!=obj['hashes']['traffic.txt'] or conf['stream']!=row['input_sha']:
        raise ValueError('different traffic input')
    if conf['topology']!=obj['hashes']['topo.txt'] or conf['policy']!=row['policy'] or conf['seed']!=row['seed']:
        raise ValueError('different topology, policy or seed')
    with (p/'flows.csv').open() as f:
        rows=sorted([{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)],key=lambda r:r['id'])
    mtu=conf['options'].get('mtu',9000)
    cross=0
    with (p/'traffic.txt').open() as f:
        traffic=f.readlines()
    if len(rows)!=len(traffic):raise ValueError('missing flows')
    choices=[] if 'mean_total_us' in row or 'schedule_mean_ns' in row else None
    for i,(r,line) in enumerate(zip(rows,traffic)):
        t,src,dst,b,_,job,step,_,*opt=map(int,line.split())
        if choices is not None:choices.append((dst,b))
        offers=list(zip(opt[::3],opt[1::3],opt[2::3])) or [(dst,b,0)]
        if '+' not in row['policy']:offers=offers[:1]
        if (r['id'],r['src'],r['job'],r['step'])!=(i,src,job,step) or (
            r['dst'],r['bytes'],r.get('penalty_ns',0)) not in offers:
            raise ValueError(f'bad choice for {i} in {p}')
        if not t<=r['ready_ns']<=r['launch_ns']<r['finish_ns'] or (not step and t!=r['ready_ns']):
            raise ValueError('timestamp or causality error')
        if r['path']>=0:
            cross+=1
            if paths and (r['path']!=r['observed'] or r['packets']<(r['bytes']+mtu-1)//mtu):
                raise ValueError('incorrect forwarding')
    verify_fct(p,rows)
    if choices is not None:
        opts=conf['options']
        if opts.get('extra')!=[row['control_ns'],row['lag_ns'],row['service_ns']]:
            raise ValueError(f'inconsistent control parameters for {p}')
        if opts['audit']!=paths or opts['cc']!=row['cc'] or opts['mtu']!=row['mtu']:
            raise ValueError(f'inconsistent network settings for {p}')
        check_launches(rows,row['control_ns'],row['service_ns'])
        check_decisions(p,row,rows,choices)
        if 'cache_blocks' in row:
            if row['lag_ns']!=0:
                raise ValueError('cache checks require immediate feedback')
            check_cache_sources(rows)
            check_netkv(row,rows,traffic)
    m=metrics(rows)
    with (p/'pfc.txt').open() as f:m['pfc_pause']=sum(int(s.split()[-1])==1 for s in f)
    for k,v in m.items():
        if not math.isclose(row[k],v,rel_tol=1e-12) or obj['summary'][k]!=v:
            raise ValueError(f'inconsistent {k} for {p}')
    return dict(requests=m['n'],network_bytes=m['bytes'],observed=cross if paths else 0,
                executable=obj['executable_sha'])


def load(tag):
    return validate(pd.read_csv(ROOT/'results'/f'{tag}.csv'),groups[tag],tag=='mixedcache')


def audit_group(tag):
    frame=load(tag)
    acc=dict(trials=len(frame),requests=0,network_bytes=0,observed=0)
    exe=set()
    for r in frame.to_dict('records'):
        work=ROOT/'runs'/tag/f"v{r['case']}-s{r['seed']}-{r['policy']}"
        entry=check_run(work,r,paths=groups[tag].audit)
        exe.add(entry.pop('executable'))
        for k,v in entry.items():acc[k]+=v
    if len(exe)!=1:raise ValueError(f'mixed-build {tag}')
    return dict(group=tag,**acc,executable_sha=exe.pop(),table_sha=sha(ROOT/'results'/f'{tag}.csv'))


def effect_table(frame,allow_heterogeneous=False):
    policies=set(frame['policy'])
    pairs=[('ark_rand','rescap'),('count','rescap'),('rack+social','joint+social')]
    pairs+=[(b,p) for b in ('ecmp','ark','count','rack+rescap','joint+count','jsq+social',
                              'joint+rescap','joint+self','joint+repeat','joint+socialcap','rescap')
            for p in ('rescap','joint+social') if b!=p]
    fields=['mean_us','p95_us','p99_us']
    pairs+=[(a,'fair') for a in ('count','rescap','social')]
    pairs+=[('rack+social','rack+fair'),('joint+social','joint+fair'),('rack+fair','joint+fair')]
    pairs+=[(b,p) for b in ('ecmp','ark','ark_literal') for p in ('ark_literal','ark_live') if b!=p]
    for pref,target in [('', 'rescap'),('joint+', 'joint+social')]:
        pairs+=[(pref+p+s,target) for p in ('bwrh','bwrhf') for s in ('','_ack')]
        pairs+=[(target+'_ack',target)]
    if allow_heterogeneous:
        pairs.extend((q,'joint+social') for q in ('netkv+ecmp','netkv+ark','netkv+rescap','netkv+social'))
        fields+=['mean_total_us','p95_total_us','bytes']
    return [contrast(f,b,p,k,allow_heterogeneous) for _,f in frame.groupby('case')
            for b,p in dict.fromkeys(pairs) if {b,p}<=policies
            for k in fields]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+',choices=sorted(groups))
    p.add_argument('--raw',action='store_true')
    args=p.parse_args()
    for tag in args.tags:
        d=load(tag)
        print(tag,len(d),'trials',d.n.sum(),'flows',d.bytes.sum(),'bytes',flush=True)
        if args.raw:
            audit=audit_group(tag)
            print(audit,flush=True)
            write_csv(ROOT/'results/audit'/f'{tag}.csv',[audit])
        table=effect_table(d,tag=='mixedcache')
        if table:
            write_csv(ROOT/'results/effects'/f'{tag}.csv',table)
