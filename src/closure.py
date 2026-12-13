"""Inspect progress, re-simulate one complete contrast set, or verify a finished study."""
from __future__ import annotations
import argparse
import tempfile
from pathlib import Path
import pandas as pd
from . import receipts,evidence
from .evaluate import load,contrast,check_run
from .design import plan
from .fabric import run_one

POLICIES=('ark_rand','count','rescap','rack+social','joint+social')
PAIRS=(('ark_rand','rescap'),('count','rescap'),('rack+social','joint+social'))


def progress(tag,planned,folder=evidence.BASE):
    path=folder/('shift.csv' if tag=='solo' else tag+'.csv')
    audit=folder/'audit'/(('pilots' if tag in evidence.PILOTS else tag)+'.csv')
    n=len(pd.read_csv(path)) if path.exists() else 0
    if n>planned:raise ValueError(f'{tag} overfull table')
    if not audit.exists():return n,0
    df=pd.read_csv(audit)
    record,=df[df.group==tag].to_dict('records')
    if n!=planned:raise ValueError(f'{tag} inconsistent audit')
    evidence.verify(record,folder)
    return n,n


def status():
    counts=evidence.expected()
    print(f'{"Group":<23} {"Planned":>8} {"Recorded":>9} {"Audited":>8}')
    a=b=0
    for tag,n in counts.items():
        r,c=progress(tag,n)
        print(f'{tag:<23} {n:8} {r:9} {c:8}')
        a+=r
        b+=c
    print(f'{"Total":<23} {sum(counts.values()):8} {a:9} {b:8}')


def sample(seed):
    """Use fresh directories, identical demands and real packet logs. Never revise a baseline."""
    g=plan['primary']
    if seed not in g.seeds:raise ValueError('choose a primary seed')
    df=load('primary')
    refs=receipts.read('primary')
    receipts.ROOT_RUN.mkdir(exist_ok=True)
    rows=[]
    with tempfile.TemporaryDirectory(prefix='closure-',dir=receipts.ROOT_RUN) as td:
        for policy in POLICIES:
            trial=f'primary/v0-s{seed}-{policy}'
            original=receipts.select(refs,trial)
            row,=df[(df.seed==seed)&(df.policy==policy)].to_dict('records')
            work=Path(td)/policy
            result=dict(run_one(work,g.specs[0],seed,policy,audit=g.audit),case=0)
            receipts.match(original,receipts.receipt(work))
            # The new host timings belong to this replay. Packet-derived
            # metrics, including simulated control delays, must still match.
            local_times={k:v for k,v in result.items() if k.startswith('schedule_')}
            audit=check_run(work,{**row,**local_times},paths=g.audit)
            if audit['observed']!=row['n']:raise ValueError(f'{trial} path verification')
            for key in ('seed','policy','n','bytes','input_sha','mean_us','p95_us','p99_us'):
                if result[key]!=row[key] and not (key.endswith('_us') and
                                      abs(result[key]-row[key])<=1e-10*abs(row[key])):
                    raise ValueError(f'{trial} published {key} mismatch')
            rows.append(result)
            print(trial,'matched input, QPs, PFC, paths and metrics, mean',
                  f"{result['mean_us']:.3f} us",flush=True)
    print('Paired single seed. For confidence intervals use the full study.')
    effects=[contrast(pd.DataFrame(rows),a,b) for a,b in PAIRS]
    for item in effects:
        print(f"{item['baseline']} -> {item['new']}: {item['gain_pct']:+.3f}%")
    return effects


def verify_raw_groups(index):
    from .evaluate import groups,audit_group
    from .extras import verify_probe,verify_mixed
    # Keep the group column so the identity returned by every audit is checked too.
    by_tag=index.set_index('group',drop=False,verify_integrity=True)
    extra={'probe':verify_probe,'mixed':verify_mixed}
    for tag in [*groups,*extra]:
        if tag in extra:
            info=extra[tag](pd.read_csv(evidence.BASE/f'{tag}.csv'),receipts.ROOT_RUN/tag)
        else:
            info=audit_group(tag)
        for key,value in info.items():
            if by_tag.loc[tag,key]!=value:raise ValueError(f'{tag} raw audit mismatch for {key}')


def check(raw=False):
    """Verify the immutable digest list before recomputing effects from published tables."""
    csv_count=evidence.check_manifest()
    index=evidence.registry()
    pd.testing.assert_frame_equal(index,pd.read_csv(evidence.BASE/'index.csv'))
    n=sum(receipts.verify(t,raw=raw) for t in evidence.expected())
    evidence.duplicate_comparison(raw=raw)
    evidence.statistics(raw=raw)
    from .cache_ties import CELLS,effects
    extra=effects(raw=raw)
    print('Additional minimum-byte controls',len(CELLS),'contrasts',len(extra))
    if raw:
        verify_raw_groups(index)
        print('Recomputed flow, schedule and delay metrics from local KV logs')
    print('Verified',n,'receipt sets and',csv_count,'CSV files')
    print(index[['trials','requests','network_bytes','observed']].sum().to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    cmd=p.add_mutually_exclusive_group(required=True)
    cmd.add_argument('--status',action='store_true')
    cmd.add_argument('--sample',nargs='?',type=int,const=3101,metavar='SEED')
    cmd.add_argument('--check',action='store_true',help='Verify the published results without SimAI.')
    cmd.add_argument('--raw',action='store_true',help='Also check locally retained input, QP and PFC files.')
    args=p.parse_args()
    if args.status:status()
    elif args.sample is not None:sample(args.sample)
    else:check(raw=args.raw)
