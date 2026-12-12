"""Audit and isolate ambiguity in the ARK release pseudocode on exactly two leaves."""
import argparse,heapq,subprocess
import pandas as pd
from .study import ROOT,sha,write_csv
from .diagnostics import read
from .fabric import run_suite
from .design import releases,check_limits
from .evaluate import load

MASK=(1<<64)-1


def mix(x):
    x=(x+0x9e3779b97f4a7c15)&MASK
    x=((x^(x>>30))*0xbf58476d1ce4e5b9)&MASK
    x=((x^(x>>27))*0x94d049bb133111eb)&MASK
    return x^(x>>31)


def explain(rows,policy,seed,spines):
    if policy not in ('ecmp','ark','ark_live','ark_literal') or not rows:raise ValueError('bad policy')
    active=[0]*spines
    book=[None]*spines
    done=[]
    result=dict(n=len(rows),fallback=0,busy=0,assigned_busy=0,avoidable=0,unowned_release=0,all_busy=0)
    for i,r in enumerate(rows):
        t,k=r['ready_ns'],r['path']
        if i!=r['id'] or (i and t<rows[i-1]['ready_ns']) or not 0<=k<spines:raise ValueError('arrival order')
        # All arrival callbacks were registered at time zero. An ACK occurring
        # at a tied timestamp is processed after the known arrival.
        while done and done[0][0]<t:
            _,old,j=heapq.heappop(done)
            active[j]-=1
            if policy=='ark_literal' and book[j] is not None and book[j]!=old:
                result['unowned_release']+=1
            if book[j]==old or policy=='ark_literal':book[j]=None
        free=[a==0 if policy=='ark_live' else b is None for a,b in zip(active,book)]
        occupied=active[k]>0
        result['all_busy']+=int(all(active))
        result['busy']+=int(occupied)
        result['avoidable']+=int(occupied and not all(active))
        if policy!='ecmp':
            expected=free.index(True) if any(free) else mix(seed^mix((i<<32)|1))%spines
            if expected!=k or bool(r['fallback'])!=bool(not any(free)):
                raise ValueError(f'wrong release interpretation at flow {i}')
            if any(free):
                if policy!='ark_live':book[k]=i
                result['assigned_busy']+=int(occupied)
            else:result['fallback']+=1
        active[k]+=1
        heapq.heappush(done,(r['finish_ns'],i,k))
    return result


def combined():
    a=load('unscaled16')
    b=load('releasefull')
    f=pd.concat([a[a.seed.isin(b.seed)&a.policy.isin(['ecmp','ark'])],b],ignore_index=True)
    if len(f)!=4 or any(f[k].nunique()!=1 for k in ['seed','input_sha','bytes','n','hosts','scale','qps']):
        raise ValueError('unpaired release controls')
    return f


def full_decisions(full):
    """Use the original two-leaf diagnostics for the borrowed ECMP and ARK controls."""
    folder=ROOT/'results/decisions'
    controls=full.loc[full.policy.isin(['ecmp','ark']),['case','seed','policy','fallback_count']]
    d=controls.merge(pd.read_csv(folder/'unscaled16.csv'),on=['seed','policy'],validate='one_to_one')
    if len(d)!=2 or set(d.policy)!={'ecmp','ark'}:raise ValueError('missing release controls')
    # On two leaves a busy trunk means the selected spine is occupied.
    # Owner-only release guarantees that every fallback sees all spines busy.
    # Thus occupied assignments without fallback are precisely busy reservations.
    d=d.assign(fallback=d.fallback_count,busy=d.busy_chosen,all_busy=d.unavoidable_fixed,
               avoidable=d.avoidable_fixed,unowned_release=0,
               assigned_busy=(d.busy_chosen-d.fallback_count).where(d.policy=='ark',0))
    state=pd.read_csv(folder/'releasefull.csv')
    return pd.concat([d[state.columns],state],ignore_index=True)


def timeline(tag,row):
    w=ROOT/'runs'/tag/f'v{row.case}-s{row.seed}-{row.policy}'
    return explain(read(w),row.policy,row.seed,row.spines)


def verify_decisions(tag,src,state,raw=False):
    keys=['case','seed','policy']
    cols=['n','fallback','busy','assigned_busy','avoidable','unowned_release','all_busy']
    counts=state[cols]
    valid_counts=(counts>=0)&counts.le(state.n,axis=0)&(counts%1==0)
    chk=state.merge(src,on=keys,validate='one_to_one')
    assigned=(chk.busy-chk.fallback).where(chk.policy!='ecmp',0)
    if (len(chk)!=len(src) or len(chk)!=len(state) or not (chk.n_x==chk.n_y).all()
        or not valid_counts.all().all()
        or not (chk.fallback==chk.fallback_count).all() or (chk.fallback>chk.all_busy).any()
        or not (chk.busy==chk.avoidable+chk.all_busy).all()
        or not ((chk.n_y*chk.collision-chk.busy).abs()<1e-8).all()
        or not (chk.assigned_busy==assigned).all()
        or chk.loc[chk.policy=='ecmp','fallback'].any()
        or chk.loc[chk.policy=='ark_live','assigned_busy'].any()
        or chk.loc[chk.policy!='ark_literal','unowned_release'].any()):
        raise ValueError(f'{tag} incorrect assignment totals')
    if raw:
        published=state.set_index(keys)
        for row in src.itertuples():
            original='unscaled16' if tag=='releasefull' and row.policy in ('ark','ecmp') else tag
            actual=timeline(original,row)
            key=(row.case,row.seed,row.policy)
            recorded=published.loc[key,cols]
            if any(actual[k]!=recorded[k] for k in cols):
                raise ValueError(f'{original} release timeline mismatch at {key}')


def verify(raw=False):
    a,b=[load(t) for t in ['release16','match16']]
    for k in ['ark','ecmp']:
        def subset(f):return f[f.policy==k].set_index('seed').sort_index()
        common=[key for key in a.columns if not key.startswith('schedule_') and key not in ('seed','elapsed_s')]
        pd.testing.assert_frame_equal(subset(a)[common],subset(b)[common],check_exact=True)
        if raw:
            for seed in releases['release16'].seeds:
                for name in ['fct.txt','pfc.txt','flows.csv']:
                    path=f'v0-s{seed}-{k}'
                    if sha(ROOT/'runs/release16'/path/name)!=sha(ROOT/'runs/match16'/path/name):
                        raise ValueError('changed repeated control')
    verify_decisions('release16',a,pd.read_csv(ROOT/'results/decisions/release16.csv'),raw)
    full=combined()
    verify_decisions('releasefull',full,full_decisions(full),raw)


def run(tag,workers):
    g=releases[tag]
    used=int(subprocess.check_output(['du','-s','-B1',str(ROOT.parent)]).split()[0])
    check_limits(g,workers,used)
    run_suite(tag,g.specs,g.seeds,g.policies,workers,ROOT/'bin/SimAIRelease',g.audit)
    stats=[]
    for row in load(tag).itertuples():
        info=timeline(tag,row)
        if info['fallback']!=row.fallback_count:raise ValueError('fallback count mismatch')
        stats.append(dict(case=row.case,seed=row.seed,policy=row.policy,**info))
    write_csv(ROOT/'results/decisions'/f'{tag}.csv',stats)
    print(tag,len(stats),'verified release timelines',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--tag',choices=list(releases))
    opt=p.parse_args()
    if opt.tag:run(opt.tag,opt.workers)
    else:verify(raw=True)
