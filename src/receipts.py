"""Portable packet-simulation receipts and non-destructive single-cell replay."""
from __future__ import annotations
import argparse,csv,json,re,tempfile
from itertools import product
from pathlib import Path
from .study import ROOT,sha,digest,write_csv
from .fabric import run_one
from .design import plan
from .evaluate import groups
from .evidence import expected,SOLO_FLOWS,SOLO_BYTES
from . import mixed,probe,step

ROOT_RUN=ROOT/'runs'
PUBLISHED=ROOT/'results/receipts'
PILOTS=dict(pilot_collectives='ar-{ranks}-{algorithm}-{payload}-{reduced}',
            pilot_incast='incast-{fan}-{cc}-{distinct}',
            pilot_stagger='shift-{seed}-{policy}-{delay_ns}',
            pilot_topology='topo-{spines}-{placement}-{policy}-{seed}')
FIELDS=('input_sha','qp_sha','pfc_sha','n','bytes')


def table_trial(tag,row):
    if tag in PILOTS:
        path=PILOTS[tag].format_map(row)
        if not re.fullmatch('[a-z0-9_-]+',path):raise ValueError('unexpected pilot id')
        return 'pilots/'+path
    if tag in ('paper','pilot_ark'):
        return tag+'/s{seed}-r{qps}-{policy}'.format_map(row)
    return tag+'/v{case}-s{seed}-{policy}'.format_map(row)


def locations(tag):
    if tag=='solo':
        yield 'pilots/solo'
        return
    if tag in PILOTS:
        with (ROOT/'results'/f'{tag}.csv').open() as f:
            for row in csv.DictReader(f):yield table_trial(tag,row)
        return
    if tag in ('paper','pilot_ark'):
        seeds,rates=([20261212],[1,5,10,15,20,25,30]) if tag=='paper' else ([71,72,73],[1,5,15,25,30])
        for s,q,k in product(seeds,rates,['ecmp','ark']):
            yield f'{tag}/s{s}-r{q}-{k}'
        return
    if tag in groups:
        g=groups[tag]
        cells=product(range(len(g.specs)),g.seeds,g.policies)
    elif tag=='probe':
        cells=product(range(len(probe.scenarios)),probe.seeds,probe.policies)
    elif tag=='step':cells=step.items()
    elif tag=='mixed':cells=mixed.items()
    else:raise ValueError('unknown group')
    for i,s,k in cells:yield f'{tag}/v{i}-s{s}-{k}'


def receipt(work):
    doc=json.loads((work/'manifest.json').read_text())
    meta=doc['summary']
    hashed={}
    for name in ('traffic.txt','topo.txt','SimAI.conf','fct.txt','pfc.txt','flows.csv'):
        hashed[name]=sha(work/name)
        if hashed[name]!=doc['hashes'][name]:raise ValueError(f'changed {work/name}')
    inputs=digest(''.join(hashed[k] for k in ('traffic.txt','topo.txt','SimAI.conf')))
    return dict(n=meta['n'],bytes=meta['bytes'],input_sha=inputs,qp_sha=hashed['fct.txt'],pfc_sha=hashed['pfc.txt'])


def match(ref,local,fields=FIELDS):
    wrong=[k for k in fields if str(ref[k])!=str(local[k])]
    if wrong:raise ValueError(f"mismatch at {ref.get('trial','single cell')} in {wrong}")


def select(rows,trial):
    data=[r for r in rows if r['trial']==trial]
    if len(data)!=1:raise ValueError(f'expected exactly one trial {trial}')
    return data[0]


def read(tag):
    with (PUBLISHED/f'{tag}.csv').open() as f:return list(csv.DictReader(f))


def table_counts(tag):
    if tag=='solo':
        yield 'pilots/solo',dict(n=SOLO_FLOWS,bytes=SOLO_BYTES),None
        return
    scenario='qps' if tag in ('paper','pilot_ark') else 'case'
    with (ROOT/'results'/f'{tag}.csv').open() as f:
        for row in csv.DictReader(f):
            counts=dict(n=int(row['n']),bytes=int(row['bytes']))
            if tag=='mixed':
                # The published KV metrics omit training, the packet logs include both.
                counts['n']+=int(row['training_flows'])
                counts['bytes']+=int(row['training_bytes'])
                counts['qp_sha']=row['qp_sha']
            pair=None if tag in PILOTS else (row[scenario],row['seed'])
            yield table_trial(tag,row),counts,pair


def checked(tag,rows):
    targets=set(locations(tag))
    by_trial={r['trial']:r for r in rows}
    if len(targets)!=expected()[tag] or len(rows)!=len(targets) or by_trial.keys()!=targets:
        raise ValueError(f'{tag} coverage')
    for r in rows:
        if any(not re.fullmatch('[0-9a-f]{64}',r[k]) for k in FIELDS[:3]):
            raise ValueError('not SHA-256')
    paired_inputs={}
    for trial,counts,pair in table_counts(tag):
        if trial not in by_trial:raise ValueError(f'duplicate or unexpected table row {trial}')
        record=by_trial.pop(trial)
        # Compare packet-input digests to one another. Table input_sha covers traffic alone.
        if pair is not None:counts['input_sha']=paired_inputs.setdefault(pair,record['input_sha'])
        match(record,counts,fields=counts)
    if by_trial:raise ValueError(f'missing table row {next(iter(by_trial))}')
    audit='pilots' if tag in PILOTS or tag=='solo' else tag
    with (ROOT/'results/audit'/f'{audit}.csv').open() as f:
        a,=[r for r in csv.DictReader(f) if r['group']==tag]
    for field,total in [('n','requests'),('bytes','network_bytes')]:
        if sum(int(r[field]) for r in rows)!=int(a[total]):
            raise ValueError(f'{tag} total {total}')
    return rows


def verify(tag,raw=False,write=False):
    if write:
        rows=checked(tag,[dict(trial=t,**receipt(ROOT_RUN/t)) for t in sorted(locations(tag))])
        write_csv(PUBLISHED/f'{tag}.csv',rows)
    rows=checked(tag,read(tag))
    if raw:
        for r in rows:match(r,receipt(ROOT_RUN/r['trial']))
    return len(rows)


def spot(tag,case,seed,policy):
    if tag not in plan:raise ValueError('choose a src.design study')
    g=plan[tag]
    case,seed=int(case),int(seed)
    trial=f'{tag}/v{case}-s{seed}-{policy}'
    if trial not in set(locations(tag)):raise ValueError('unknown simulation')
    ref=select(read(tag),trial)
    ROOT_RUN.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='spot-',dir=ROOT_RUN) as dirname:
        w=Path(dirname)
        r=run_one(w,g.specs[case],seed,policy,audit=g.audit)
        match(ref,receipt(w))
        print(trial,'verified input, QP and PFC logs',r['n'],'flows',r['bytes'],'bytes',
              'mean FCT',round(r['mean_us'],4),'us')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    option=parser.add_mutually_exclusive_group()
    option.add_argument('--spot',nargs=4,metavar=('TAG','CASE','SEED','POLICY'))
    option.add_argument('--write',action='store_true',help='(Re)build published receipts from local raw files.')
    option.add_argument('--raw',action='store_true',help='Compare local raw files with published receipts.')
    parser.add_argument('--tags',nargs='+',choices=sorted(expected()))
    a=parser.parse_args()
    if a.spot:spot(*a.spot)
    else:
        n=sum(verify(t,raw=a.raw,write=a.write) for t in (a.tags or expected()))
        print(n,'checked receipts')
