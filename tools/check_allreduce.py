"""Recompute the AllReduce evidence offline, or replay one layout in a temporary folder."""
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import product
import argparse
import pandas as pd

from src import layout_audit as la,layout_swap as swap,layout_controls as controls
from src import shards_audit as sa
from src.lab import ROOT
from src.portfolios import OUT,topology,evaluate
from src.study import sha


def table(name):
    return pd.read_csv(OUT/f'{name}.csv',float_precision='round_trip')


def compare_rows(actual,recomputed):
    pd.testing.assert_frame_equal(actual,pd.DataFrame(recomputed),rtol=1e-11,atol=1e-11,check_dtype=False)


def cases_for(d,seed):
    keys=['plain','kitor','best','auto']
    part=d[(d.seed==seed)&(d.rule=='fast_dense')&d.mapping.isin(keys)&d['count'].isin([16,32])]
    if len(part)!=8 or set(zip(part['count'],part.mapping))!=set(product([16,32],keys)):
        raise ValueError('pick one complete held-out seed in 8301...8312')
    return part


def compare_sample(row,measured):
    # Compiler/toolchain binary hashes are deliberately not asserted across hosts.
    for k in ('input_sha','fct_sha','span_us'):
        if k not in measured:raise ValueError('incomplete measured output')
    la.compare_raw(row,{k:v for k,v in measured.items() if k!='binary'})


def sample(seed):
    d=table('portfolio_confirm')
    la.verify(d,la.cases('confirm'))
    part=cases_for(d,seed)
    results={}
    with TemporaryDirectory(prefix='check-racks-',dir=ROOT) as temp:
        for row in part.to_dict('records'):
            key=(row['topology_sha'],row['input_sha'])
            n,count,rate,size,mode,rule=[row[k] for k in ('ranks','count','rate','payload','mapping','rule')]
            if key not in results:
                net=topology(n,count,rate,seed)
                path=Path(temp)/f'leaves{count}-{mode}'
                results[key]=evaluate(path,net,size,seed,mode,rule,{})
            measured=results[key]
            compare_sample(row,measured)
            print(seed,count,mode,measured['span_us'],'us',measured['qps'],'QP',measured['fct_sha'][:12],flush=True)
    print(len(part),'policy records;',len(results),'fresh SimAI trials;',
          sum(x['qps'] for x in results.values()),'QP completions matched')


def portfolio():
    records=[la.check_calibration(False)]
    effects=[]
    counts=[]
    for name in la.SUITES:
        d=table('portfolio_'+name)
        records.append(la.audit(name,d,False))
        effects.extend(la.effects(name,d))
        counts.extend(la.choices(name,d))
        if name=='confirm':
            diag=controls.diagnose(d)
            if (controls.TABLE.read_text()!=controls.csv_text(diag)
                    or controls.DOC.read_text()!=controls.markdown(diag,sha(controls.SOURCE))):
                raise ValueError('outdated permutation analysis')
    compare_rows(table('portfolio_audit'),records)
    compare_rows(table('portfolio_pairs'),effects)
    compare_rows(table('portfolio_choices'),counts)
    print(sum(r['rows'] for r in records),'portfolio records,',len(effects),'comparisons verified',flush=True)


def swaps():
    frozen=swap.validate_plan(swap.read_csv(swap.PLAN))
    data=table('swap_runs')
    expected=pd.DataFrame(frozen).drop(columns=['trace','orders'])
    compare_rows(data[expected.columns],expected)
    base=table('shards_control')
    ctrl={(r['seed'],r['mapping']):r for r in base.to_dict('records') if r['mapping'] in ('best','auto')}
    pairs,fx,total=swap.compare(data.to_dict('records'),ctrl)
    compare_rows(table('swap_pairs'),pairs)
    compare_rows(table('swap_contrasts'),fx)
    r=table('swap_receipts').iloc[0]
    steps=table('swap_rounds')
    if (r.control_sha!=sha(swap.CONTROL) or r.plan_sha!=sha(swap.PLAN) or r.run_sha!=sha(swap.RESULT)
        or r.unique_with_controls!=total or len(steps)!=14*len(data)):
        raise ValueError('invalid swap audit')
    key=['seed','mapping']
    columns=['qps','bytes','cross_bytes']
    by=steps.groupby(key)
    pd.testing.assert_frame_equal(by[columns].sum(),data.set_index(key)[columns].sort_index())
    if (not by.step.apply(lambda x: sorted(x)==list(range(14))).all()
            or not by.span_ns.sum().eq((data.set_index(key).sort_index().span_us*1000).round()).all()):
        raise ValueError('changed swap timing or round')
    print(len(data),'swap records,',len(steps),'rounds verified',flush=True)


def shards():
    from src.layout_supplement import shard_data
    d=shard_data()
    compare_rows(table('shards_contrasts'),list(sa.comparisons(d)))
    print(len(d),'supplemental records,',len(d.drop_duplicates(sa.SIGNATURE)),'different inputs verified')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sample',type=int,help='Replay one layout with SimAI. Requires bin/SimAIReplay.')
    a=p.parse_args()
    if a.sample is not None:sample(a.sample)
    else:
        portfolio()
        swaps()
        shards()
        from src import shards_rounds
        runs, effects, stages = shards_rounds.load()
        print(len(runs),'holdout records,',len(effects),'comparisons and',len(stages),'round pairs verified')
        from src.pair_audit import checked
        checked()
