"""Offline reconstruction of AllGather and serialized dispatch budgets."""
import argparse
import csv
from statistics import mean
import re

from .moe_counts import ITEMS,CACHE,OUT,METHODS,SEEDS,certify,plan,trial
from .moe_fixed import CASES,OUT as FIXED
from .moe_fixed_audit import main as fixed_verify
from .moe_next import demand
from .moe_next_audit import encode,check
from .study import sha


def verify(runs,raw):
    check([(r['method'],int(r['seed'])) for r in runs]==ITEMS,'unregistered table')
    for r,key in zip(runs,ITEMS):
        method,seed = key
        stats = certify(plan(*key),128 if method=='direct8' else 256)
        check(all(str(v)==r[k] for k,v in stats.items()),'bad collective')
        ends = list(map(int,r['steps_ns'].split()))
        check(len(ends)==(7 if method=='doubling' else 1)
              and all(t>p for t,p in zip(ends,[0]+ends))
              and ends[-1]/1000==float(r['span_us']),'bad timing')
        check(int(r['pfc'])==0 and re.fullmatch('[0-9a-f]{64}',r['fct_sha']),'invalid receipt')
        if raw:
            check((CACHE/f'{method}-{seed}'/'manifest.json').exists(),'missing raw logs')
            check({k:str(v) for k,v in trial(*key).items()}==r,'changed record')


def derive(runs,dispatch):
    check(len({r['binary'] for r in runs+dispatch})==1,'inconsistent backend')
    sync = {(r['method'],int(r['seed'])):float(r['span_us']) for r in runs}
    business = {(r['case'],int(r['seed']),r['policy']):r for r in dispatch}
    rows,summary = [],[]
    for case in CASES:
        for method,charge in [('cached','ready')]+[(m,c) for m in METHODS for c in ('gate','both')]:
            data = []
            for seed in SEEDS:
                d = demand(case,seed)
                check(d.current.shape==(128,128) and d.current.min()>=0 and d.current.max()<=255,
                      'non-lossless count')
                cpu = business[case,seed,'hot-cpu']
                gate = business[case,seed,cpu['chosen']]
                cost = sync.get((method,seed),0)
                a = float(cpu['cct_us'])+(cost if charge=='both' else 0)
                b = float(gate['cct_us'])+cost
                target = dict(mixed=.97,uniform=1.01).get(case,1)
                data.append(dict(case=case,method=method,charge=charge,seed=seed,
                                 chosen=cpu['chosen'],sync_us=cost,cpu_us=round(a,6),
                                 gate_us=round(b,6),saved_us=round(a-b,6),
                                 margin_us=round(target*a-b,6)))
            rows.extend(data)
            avg = lambda k:mean(r[k] for r in data)
            wins = sum(r['saved_us']>0 for r in data)
            passing = avg('margin_us')>=0 and (case!='mixed' or wins>=6)
            summary.append(dict(case=case,method=method,charge=charge,
                                sync_us=round(avg('sync_us'),6),
                                cpu_us=round(avg('cpu_us'),6),gate_us=round(avg('gate_us'),6),
                                gain_pct=round(100*avg('saved_us')/avg('cpu_us'),5),
                                wins=wins,margin_us=round(avg('margin_us'),6),
                                pass_target=int(passing) if case in ('mixed','uniform') else ''))
    return {'paired.csv':rows,'summary.csv':summary}


def main(raw=False,write=False):
    check(raw or not write,'must verify raw first')
    fixed_verify()
    with (FIXED/'runs.csv').open() as stream:
        dispatch = list(csv.DictReader(stream))
    with (OUT/'runs.csv').open() as stream:
        runs = list(csv.DictReader(stream))
    verify(runs,raw)
    tables = {file:encode(records) for file,records in derive(runs,dispatch).items()}
    for file,content in tables.items():
        if write:
            (OUT/file).write_text(content)
        check((OUT/file).read_text()==content,'stale '+file)
    sums = ''.join(f'{sha(OUT/k)}  {k}\n' for k in ('runs.csv',*tables,'../moe_fixed/runs.csv'))
    if write:
        (OUT/'SHA256SUMS').write_text(sums)
    check((OUT/'SHA256SUMS').read_text()==sums,'checksum mismatch')
    print(f"verified {len(runs)} control runs, {sum(int(r['qps']) for r in runs)} QPs, "
          f"{sum(int(r['observed']) for r in runs)} observed cross-leaf paths")


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',action='store_true')
    parser.add_argument('--write',action='store_true')
    main(**vars(parser.parse_args()))
