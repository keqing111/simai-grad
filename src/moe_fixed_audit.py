"""Rebuild predeclared gate decisions and audit the fixed-replica trial table."""
from __future__ import annotations

import argparse
import csv
from .moe_fixed import CACHE,OUT,SEEDS,CASES,POLICIES,ITEMS,plan,trial
from .moe_next_audit import check,validate_plan,timing_check,compare,encode,vals
from .study import sha


def verify(rows,raw):
    keys = [(r['case'],int(r['seed']),r['policy']) for r in rows]
    check(keys==ITEMS and len({r['binary'] for r in rows})==1,'incomplete or mixed trials')
    same = {}
    for key,r in zip(keys,rows):
        case,seed,policy = key
        meta,_,flows = plan(*key)
        validate_plan(dict(**r,total_tasks=128*8*(128 if case=='volume' else 64)),meta,flows)
        timing_check(r,r,flows)
        identity = (seed,r['input_sha'])
        stamp = tuple(r[k] for k in ('cct_us','p95_us','fct_sha','times_sha','pfc','packets'))
        check(same.setdefault(identity,stamp)==stamp,'contradictory repeats')
        if raw:
            check((CACHE/f'{case}-{seed}-{policy}'/'manifest.json').exists(),'missing raw run')
            check({k:str(v) for k,v in trial(*key).items()}==r,'raw timing mismatch')
    return len(same)


def primary(effect):
    return bool(effect['cct_us_gain']>=3 and effect['cct_us_wins']>=6
                and effect['p95_us_gain']>=-2)


def derive(rows):
    means,effects,verdicts = [],[],[]
    for case in CASES:
        groups = {p:[r for r in rows if r['case']==case and r['policy']==p] for p in POLICIES}
        cpu,net = (groups[p] for p in POLICIES)
        gate = groups['gate'] = []
        for a,b in zip(cpu,net,strict=True):
            check(all(a[k]==b[k] for k in ('logical_sha','pair_sha','history_sha','chosen','seed'))
                  and a['copies']==b['copies']=='12','different placement or demand')
            check(int(b['peak_tasks'])<=int(a['peak_tasks']),'higher peak')
            gate.append(a if a['chosen']=='hot-cpu' else b)
        for policy,group in groups.items():
            means.append(dict(case=case,policy=policy,n=len(SEEDS),**{
                k:round(vals(group,k).mean(),6)
                for k in ('cct_us','p95_us','peak_tasks','bytes','peak_in','moved')}))
        fixed = compare(case,'hot-cpu','hot-net',cpu,net)
        gc = compare(case,'hot-cpu','gate',cpu,gate)
        gn = compare(case,'hot-net','gate',net,gate)
        effects.extend((fixed,gc,gn))
        floor = min(gc['cct_us_gain'],gn['cct_us_gain'])
        safe = bool(floor>=-3 and gc['p95_us_gain']>=-2 and
                    (case!='uniform' or gc['cct_us_gain']>=-1))
        flags = {k:sum(int(a[k]) for a in cpu)
                 for k in ('pressure','covered','relief','bytes_ok','tasks_ok')}
        verdicts.append(dict(case=case,enabled=sum(a['chosen']=='hot-net' for a in cpu),
                             **flags,
                             relief_only_diff=sum((a['relief']=='1')!=(a['chosen']=='hot-net')
                                                  for a in cpu),
                             fixed_main=int(primary(fixed)) if case=='mixed' else '',
                             gate_main=int(primary(gc)) if case=='mixed' else '',
                             vs_faster_gain=floor,gate_guard_pass=int(safe)))
    return {'means.csv':means,'effects.csv':effects,'verdicts.csv':verdicts}


def main(raw=False,write=False):
    check(not write or raw,'only write after raw verification')
    with (OUT/'runs.csv').open() as source:
        rows = list(csv.DictReader(source))
    unique = verify(rows,raw)
    derived = derive(rows)
    for file,records in derived.items():
        content = encode(records)
        if write:
            (OUT/file).write_text(content)
        check((OUT/file).read_text()==content,'stale '+file)
    checksums = ''.join(f'{sha(OUT/file)}  {file}\n' for file in ('runs.csv',*derived))
    if write:
        (OUT/'SHA256SUMS').write_text(checksums)
    check((OUT/'SHA256SUMS').read_text()==checksums,'checksums differ')
    v = derived['verdicts.csv']
    gate_pass = v[0]['gate_main'] and all(r['gate_guard_pass'] for r in v)
    print(f"verified {len(rows)} runs, {unique} unique inputs + seed, "
          f"{sum(int(r['qps']) for r in rows)} QPs, "
          f"{sum(int(r['packets']) for r in rows)} packets, "
          f"{sum(int(r['pfc']) for r in rows)} pauses, "
          f"fixed main={v[0]['fixed_main']}, gate overall={int(gate_pass)}")


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',action='store_true')
    parser.add_argument('--write',action='store_true')
    main(**vars(parser.parse_args()))
