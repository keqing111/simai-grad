"""Post hoc control for network-aware tie breaking among minimum-payload receivers."""
from __future__ import annotations
import argparse
from dataclasses import asdict,replace
import re
import pandas as pd
from .design import group,check_limits,project_usage
from .evaluate import check_run,contrast,load
from .fabric import run_one
from .lab import ROOT,render
from .real import traces,replay,records,CACHE_BINARY
from .study import digest,parallel,sha
from .receipts import receipt,match

T=traces['mixedcache']
CASES=tuple(i for i,s in enumerate(T.specs) if not s.penalty)
CELLS=[(case,seed) for case in CASES for seed in T.seeds]
DATA=ROOT/'results/cache_ties.csv'
FIRST='netkv+social'
FREE='joint+social'
TIED='minbytes+social'


def restrict(f):
    """Keep every minimum in its original order, without rescaling interarrivals."""
    if not f.offers or any(a.penalty_ns for a in f.offers):
        raise ValueError('expected candidates without compute charges')
    minimum=min(a.size for a in f.offers)
    keep=tuple(a for a in f.offers if a.size==minimum)
    return replace(f,offers=keep,dst=keep[0].dst,size=minimum)


def trial_id(case,seed):
    return f'cache_ties/v{case}-s{seed}'


def simulate(case,seed):
    spec=T.specs[case]
    original,meta=replay(spec,seed,records(spec.shape))
    subset=[restrict(f) for f in original]
    trial=trial_id(case,seed)
    folder=ROOT/'runs'/trial
    rec=run_one(folder,spec,seed,FREE,CACHE_BINARY,True,subset)
    if rec['bytes']!=meta['min_bytes']:
        raise ValueError('did not use minimum bytes')
    log=receipt(folder)
    return dict(trial=trial,case=case,**rec,**meta,
                min_tied=sum(len(f.offers)>1 for f in subset),
                parent_sha=digest(render(spec.fabric(),original)),run_sha=log['input_sha'],
                qp_sha=log['qp_sha'],pfc_sha=log['pfc_sha'])


def run(workers):
    check_limits(group([T.specs[i] for i in CASES],T.seeds,[FREE]),workers,project_usage())
    parallel(CELLS,simulate,workers,DATA)


def check_subset(before,after):
    """Parse both traffic files independently of the filter used to launch SimAI."""
    ties=0
    for a,b in zip(before,after,strict=True):
        src,dst=[list(map(int,line.split())) for line in (a,b)]
        options=list(zip(src[8::3],src[9::3],src[10::3],strict=True))
        if len(options)!=4 or any(x[2] for x in options):
            raise ValueError('expected four unpenalized receivers')
        minimum=min(src[9::3])
        valid=[opt for opt in options if opt[1]==minimum]
        ties+=int(len(valid)>1)
        expected=src[:2]+list(valid[0][:2])+src[4:8]+[v for opt in valid for v in opt]
        if dst!=expected:
            raise ValueError('timing, sender, order or eligible set changed')
    return ties


def raw_check(row):
    from .diagnostics import replay as decisions,read
    where=ROOT/'runs'/row['trial']
    parent=ROOT/'runs/mixedcache'/f"v{row['case']}-s{row['seed']}-{FREE}"
    if sha(parent/'traffic.txt')!=row['parent_sha']:
        raise ValueError('original candidate stream mismatch')
    with (parent/'traffic.txt').open() as a,(where/'traffic.txt').open() as b:
        if check_subset(a,b)!=row['min_tied']:
            raise ValueError('minimum tie count mismatch')
    info=check_run(where,dict(row,netkv_active_max=0,cap_hits=0,cap_changes=0),paths=True)
    match(dict(row,input_sha=row['run_sha']),receipt(where))
    topology=T.specs[row['case']].fabric()
    if info['observed']!=row['n'] or decisions(where,read(where),topology,FREE)['checked']!=row['n']:
        raise ValueError('incomplete tie-break audit')


def paired(parent,control,raw=False):
    """Match on all four initial offers. The input sent to the simulator is a subset."""
    idx=['case','seed']
    if sorted(zip(control['case'],control.seed))!=sorted(CELLS):
        raise ValueError('incomplete tie-break control')
    frame=parent[parent['case'].isin(CASES)&parent.policy.isin([FIRST,FREE])].copy()
    if sorted(zip(frame['case'],frame.seed,frame.policy))!=sorted(
            (i,s,p) for i,s in CELLS for p in (FIRST,FREE)):
        raise ValueError('missing original comparison')
    refs=frame[frame.policy==FIRST].set_index(idx,verify_integrity=True)
    for row in control.to_dict('records'):
        i,s=row['case'],row['seed']
        ref=refs.loc[(i,s)]
        if any(row[k]!=v for k,v in asdict(T.specs[i]).items()) or row['policy']!=FREE:
            raise ValueError('wrong restricted run settings')
        if row['trial']!=trial_id(i,s) or row['parent_sha']!=ref.input_sha:
            raise ValueError('parent mismatch')
        if not all(re.fullmatch('[a-f0-9]{64}',row[k]) for k in ('input_sha','qp_sha','pfc_sha','run_sha')):
            raise ValueError('invalid simulation digest')
        if (ref['bytes']!=ref.min_bytes or row['bytes']!=ref.min_bytes or
            any(row[k]!=ref[k] for k in ('n','min_bytes','uncached_bytes','differing')) or
            not 0<=row['moved']<=row['min_tied']<=row['n'] or
            row['n']-row['min_tied']>row['differing']):
            raise ValueError('not a minimum-byte comparison')
        if raw:raw_check(row)
    # For inference the paired input is the common, unfiltered request, not the
    # stream sent to the solver. Keep both hashes in the published control table.
    view=control.assign(policy=TIED,input_sha=control.parent_sha)
    return pd.concat([frame,view],ignore_index=True)


def effects(raw=False):
    data=paired(load('mixedcache'),pd.read_csv(DATA),raw)
    return pd.DataFrame([contrast(frame,b,a,metric,allow_heterogeneous=(a==FREE))
              for _,frame in data.groupby('case') for b,a in [(FIRST,TIED),(TIED,FREE),(FIRST,FREE)]
              for metric in ('mean_us','p95_us','p99_us','bytes')])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true')
    p.add_argument('--raw',action='store_true')
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if a.run:
        run(a.workers)
    if not a.run or a.raw:
        print(effects(raw=a.raw).to_string(index=False))
