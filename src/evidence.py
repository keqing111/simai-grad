"""Validate published tables without building SimAI or downloading request logs."""
from __future__ import annotations
import argparse,re
from itertools import product
import pandas as pd
from .study import ROOT,write_csv,sha
from .evaluate import groups,load,effect_table
from .extras import mixed_effects,check_keys
from . import mixed,probe,step
from .neighbors import parity

BASE=ROOT/'results'
PILOTS={'pilot_collectives':24,'pilot_incast':24,'pilot_stagger':18,'pilot_topology':36,'solo':1}


def expected():
    sizes={name:len(g.specs)*len(g.seeds)*len(g.policies) for name,g in groups.items()}
    return {**PILOTS,'pilot_ark':30,'paper':14,**sizes,'probe':len(probe.scenarios)*len(probe.policies)*len(probe.seeds),
            'mixed':len(mixed.items()),'step':len(step.items())}


def verify(row,folder=BASE):
    tag=row['group']
    path=folder/('shift.csv' if tag=='solo' else tag+'.csv')
    if not path.is_file() or sha(path)!=row['table_sha']:raise ValueError(f'{tag} table hash')
    if not re.fullmatch('[0-9a-f]{64}',row['executable_sha']):raise ValueError(f'{tag} executable hash')
    df=pd.read_csv(path)
    checks={'trials':len(df)}
    if tag=='solo':
        checks.update(requests=48,network_bytes=14680064)
    else:
        checks.update(requests=int(df.n.sum()),network_bytes=int(df.bytes.sum()))
        if tag=='mixed':
            checks['requests']+=int(df.training_flows.sum())
            checks['network_bytes']+=int(df.training_bytes.sum())
    if any(row[k]!=x for k,x in checks.items()) or not 0<=row['observed']<=row['requests']:
        raise ValueError(f'{tag} trial or log totals')
    return row


def registry(folder=BASE):
    data=[]
    valid=expected()
    for tag,count in valid.items():
        name='pilots' if tag in PILOTS else tag
        path=folder/'audit'/f'{name}.csv'
        table=pd.read_csv(path)
        if set(table.group)!=(set(PILOTS) if tag in PILOTS else {tag}):raise ValueError(f'{tag} audit groups')
        record,=table[table.group==tag].to_dict('records')
        if count!=record['trials']:raise ValueError(f'{tag} incomplete')
        if tag in groups and record['observed']!=(record['requests'] if groups[tag].audit else 0):
            raise ValueError(f'{tag} path coverage')
        data.append(verify(record,folder))
    return pd.DataFrame(data)


def manifest(folder):
    return ''.join(f'{sha(path)}  {path.relative_to(folder).as_posix()}\n'
                   for path in sorted(folder.rglob('*.csv')))


def build_manifest(folder=BASE):
    (folder/'SHA256SUMS').write_text(manifest(folder))


def check_manifest(folder=BASE):
    computed=manifest(folder)
    if not computed or computed!=(folder/'SHA256SUMS').read_text():
        raise ValueError('missing, altered or extra result table')
    return computed.count('\n')


def compare_effects(tag,records):
    ref=BASE/'effects'/f'{tag}.csv'
    check=pd.DataFrame(records)
    if not records:
        if ref.exists():raise ValueError(f'{tag} unexpected effect table')
        return 0
    keys=['case','metric','baseline','new']
    def indexed(x):
        return x.set_index(keys,verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(indexed(check),indexed(pd.read_csv(ref)),rtol=1e-10,atol=1e-10)
    return len(check)


def statistics():
    from .fidelity import verify_published
    from .fair import validate as check_fair_bands
    from .cases import assemble
    from .release import verify as verify_release
    from .interaction import verify as verify_interactions
    verify_published()
    check_fair_bands()
    verify_release()
    verify_interactions()
    if len(assemble())!=96:raise ValueError('decision matrix coverage')
    n=0
    for tag in groups:
        f=load(tag)
        n+=compare_effects(tag,effect_table(f,tag=='mixedcache'))
    df=pd.read_csv(BASE/'probe.csv')
    check_keys(df,list(product(range(len(probe.scenarios)),probe.seeds,probe.policies)))
    mix=pd.read_csv(BASE/'mixed.csv')
    check_keys(mix,mixed.items())
    n+=compare_effects('mixed',mixed_effects(mix))
    single=pd.read_csv(BASE/'step.csv')
    check_keys(single,step.items())
    pd.testing.assert_frame_equal(pd.DataFrame(step.deltas(single)),pd.read_csv(BASE/'step_deltas.csv'),
                                  rtol=1e-10,atol=1e-10)
    if parity(raw=False)!=24:raise ValueError('expected 24 repeated control cells')
    print('Matched effects',n,'| identical repeated controls 24')
    return n


def duplicate_comparison(raw=False):
    a=pd.read_csv(BASE/'paper.csv').query('qps==25').set_index('policy')
    b=load('unscaled16').query("seed==20261212 and policy in ['ecmp','ark']").set_index('policy')
    cols=['n','bytes','mean_us','median_us','p95_us','p99_us','max_us','span_us','fallback_count','pfc_pause']
    pd.testing.assert_frame_equal(a[cols].sort_index(),b[cols].sort_index(),check_exact=True)
    if raw:
        for policy in ('ecmp','ark'):
            x=ROOT/'runs/paper'/f's20261212-r25-{policy}'
            y=ROOT/'runs/unscaled16'/f'v0-s20261212-{policy}'
            for name in ('fct.txt','pfc.txt'):
                if sha(x/name)!=sha(y/name):raise ValueError(f'{policy} {name} mismatch')
    print('Equivalent QPS=25, seed 20261212 across two independent drivers')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--make-manifest',action='store_true')
    p.add_argument('--raw-repeat',action='store_true')
    p.add_argument('--summary-only',action='store_true')
    a=p.parse_args()
    index=registry()
    if not a.summary_only:statistics()
    duplicate_comparison(raw=a.raw_repeat)
    if a.make_manifest:
        write_csv(BASE/'index.csv',index.to_dict('records'))
        build_manifest()
    else:
        pd.testing.assert_frame_equal(index,pd.read_csv(BASE/'index.csv'))
    print('Verified result CSVs',check_manifest())
    print(index[['trials','requests','network_bytes','observed']].sum().to_string())
