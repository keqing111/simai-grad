"""Verify separate diagnostic and coexistence studies, outside the main hypotheses."""
import argparse,json,math
from itertools import product
import numpy as np
import pandas as pd
from . import mixed,probe
from .study import ROOT,sha,write_csv,metrics
from .evaluate import contrast,check_run


def totals(tag,rows):
    exe={r['executable'] for r in rows}
    if len(exe)!=1:raise ValueError('mixed builds')
    return dict(group=tag,trials=len(rows),**{k:sum(r[k] for r in rows)
                for k in ['requests','network_bytes','observed']},executable_sha=exe.pop())


def check_keys(frame,items):
    if len(frame)!=len(items) or set(frame[['case','seed','policy']].itertuples(index=False,name=None))!=set(items):
        raise ValueError('unexpected experiment set')


def verify_probe(frame,folder):
    check_keys(frame,list(product(range(len(probe.scenarios)),probe.seeds,probe.policies)))
    audits=[]
    for r in frame.to_dict('records'):
        work=folder/f"v{r['case']}-s{r['seed']}-{r['policy']}"
        audits.append(check_run(work,r,True))
        if sha(work/'samples.csv')!=r['sample_sha']:raise ValueError('sample file changed')
        for k,v in probe.summary(work).items():
            if not math.isclose(r[k],v,abs_tol=1e-9,rel_tol=1e-10):
                raise ValueError(f'wrong {k} in probe')
    return totals('probe',audits)


def verify_mixed(frame,folder,require_all=True):
    if require_all:check_keys(frame,mixed.items())
    def constant(part,keys,value):
        temp=part.groupby(keys)[value].nunique()
        if not (temp==1).all():raise ValueError(f'unmatched {value}')
    constant(frame,['jobs','seed'],'training_ports')
    ordinary=frame[frame.shift_ns==0]
    constant(ordinary,['jobs','seed'],'input_sha')
    constant(ordinary,['seed'],'kv_sha')
    constant(ordinary[ordinary.policy=='ecmp'],['seed','jobs'],'qp_sha')
    audits=[]
    for r in frame.to_dict('records'):
        work=folder/f"v{r['case']}-s{r['seed']}-{r['policy']}"
        agg=json.loads((work/'manifest.json').read_text())['summary']
        row=dict(**agg,seed=r['seed'],policy=r['visibility']+'-'+r['policy'])
        audits.append(check_run(work,row,True))
        if r['qp_sha']!=sha(work/'fct.txt'):raise ValueError('wrong QP hash')
        data=pd.read_csv(work/'flows.csv')
        kv=data[data.job<0]
        train=data[data.job>=0]
        if len(train)!=r['training_flows'] or train.bytes.sum()!=r['training_bytes']:
            raise ValueError('training totals')
        if len(train):
            expected=train.groupby('job').finish_ns.max().mean()/1e3
            if not math.isclose(expected,r['train_jct_us']):raise ValueError('training mean')
        for k,v in metrics(kv.to_dict('records')).items():
            if not math.isclose(r[k],v,abs_tol=1e-8):raise ValueError(f'foreground {k}')
    return totals('mixed',audits)


def mixed_effects(df):
    effects=[]
    for i,f in df[df.shift_ns==0].groupby('case'):
        fields=['mean_us','p95_us']
        if i:fields+=['train_jct_us','train_max_us']
        for a,b in [('ecmp','joint+social'),('ark_rand','rescap'),('count','rescap'),
                    ('rack+social','joint+social'),('rescap','joint+social')]:
            for k in fields:effects.append(contrast(f,a,b,k))
    # Feedback value within each policy. All other inputs must be identical.
    for j in (1,2):
        for k in mixed.methods:
            part=df[(df.jobs==j)&(df.policy==k)&(df.shift_ns==0)].copy()
            part['case']=j*2
            part['policy']=part.visibility+'-'+k
            for metric in ('mean_us','p95_us','train_jct_us'):
                effects.append(contrast(part,'blind-'+k,'known-'+k,metric))
    return effects


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+',choices=['probe','mixed'])
    for tag in p.parse_args().tags:
        table=ROOT/'results'/f'{tag}.csv'
        frame=pd.read_csv(table,keep_default_na=False)
        fn=verify_mixed if tag=='mixed' else verify_probe
        totals_row=fn(frame,ROOT/'runs'/tag)
        totals_row.update(table_sha=sha(table))
        write_csv(ROOT/'results/audit'/f'{tag}.csv',[totals_row])
        if tag=='mixed':
            write_csv(ROOT/'results/effects/mixed.csv',mixed_effects(frame))
        print(totals_row)
