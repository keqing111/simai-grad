"""Reconstruct MoE inputs and derive paired effects; --raw also checks packet records."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
from functools import lru_cache
import numpy as np

from .moe_next import (CACHE, OUT, WIDTH, EXTRA, ITEMS, CASES, POLICIES, EXTRA_POLICIES,
                       demand, eplb, plan, place)
from .diagnostics import read
from .study import sha, digest
from .evaluate import check_run


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def load(name):
    with (OUT/name).open() as inp:
        return list(csv.DictReader(inp))


def encode(records):
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue()


def validate_grid(rows):
    got = [(r['case'],int(r['seed']),r['policy']) for r in rows]
    check(got==ITEMS+EXTRA,'incomplete or reordered trials')
    check(len({r['binary'] for r in rows})==1,'mixed backends')
    same = {}
    for r in rows:
        key = (int(r['seed']),r['hosts'],r['input_sha'])
        value = (r['cct_us'],r['p95_us'],r['fct_sha'],r['times_sha'])
        check(same.setdefault(key,value)==value,'same input produced conflicting results')
    return len(same)


def validate_plan(r,meta,flows):
    for k,v in meta.items():
        check(str(v)==r[k],f'unexpected {k}')
    check(len(flows)==int(r['observed'])==int(r['qps']),'wrong QP count')
    check(0<float(r['p95_us'])<=float(r['cct_us']) and
          float(r['ingress_us'])<=float(r['cct_us']),'time below receive bound')
    check(sum(f.size for f in flows)==int(r['bytes'])<=WIDTH*int(r['total_tasks']),
          'invalid dispatch bytes')
    check(all(re.fullmatch('[a-f0-9]{64}',r[k]) for k in ('binary','fct_sha','times_sha')),
          'bad receipt')
    check(all(f.start_ns==0 and f.src%8==f.dst%8 and f.src//8!=f.dst//8 for f in flows),
          'not a synchronized cross-leaf dispatch')


def raw_extract(r,net,flows):
    w = CACHE/f"{r['case']}-{r['seed']}-{r['policy']}"
    obj = json.loads((w/'manifest.json').read_text())
    row = dict(policy='fixed',seed=int(r['seed']),**obj['summary'])
    audit = check_run(w,row,paths=True)
    check(row['input_sha']==r['input_sha'] and audit['executable']==r['binary'] and
          sha(w/'topo.txt')==digest(net.topology()) and sha(w/'fct.txt')==r['fct_sha'],
          'changed raw trial')
    check(obj['parameters']['options']==dict(audit=True,buffer_mib=128),'wrong network options')
    check(float(r['cct_us'])==row['span_us'] and float(r['p95_us'])==row['p95_us']
          and row['pfc_pause']==int(r['pfc']) and 'Drop: queue:' not in (w/'console.log').read_text(),
          'unexpected timing, pause or drop')
    rows = read(w)
    for f,x in zip(flows,rows,strict=True):
        check(f.path==x['path']==x['observed'] and x['ready_ns']==x['launch_ns']==0,
              'bad path or release')
    ends = np.array([x['finish_ns'] for x in rows],dtype='<u4')
    check(ends.tobytes()==(w/'durations.bin').read_bytes() and
          sha(w/'durations.bin')==r['times_sha'],'different completion record')
    order = np.sort(ends)
    idx = (len(ends)-1)*95//100
    return dict(case=r['case'],seed=r['seed'],policy=r['policy'],packets=sum(x['packets'] for x in rows),
                lower_ns=int(order[idx]),upper_ns=int(order[idx+1]),last_ns=int(order[-1]),
                last_id=int(ends.argmax()),last_dst=int(flows[int(ends.argmax())].dst))


def timing_check(record,r,flows):
    for k in ('case','seed','policy'):
        check(str(record[k])==r[k],'mispaired timing')
    a,b,t = [int(record[k]) for k in ('lower_ns','upper_ns','last_ns')]
    fraction = ((len(flows)-1)*95%100)/100
    check(0<a<=b<=t and math.isclose(((1-fraction)*a+fraction*b)/1000,float(r['p95_us']),abs_tol=1e-8)
          and t/1000==float(r['cct_us']),'wrong timing order statistics')
    check(int(record['packets'])>=sum((f.size+8999)//9000 for f in flows),'not enough packets')
    i = int(record['last_id'])
    check(0<=i<len(flows) and flows[i].dst==int(record['last_dst']),'bad last transfer')


def mandatory(case,seed,by_method):
    """Necessary condition for a peak cap. It is never used by the scheduler."""
    d = demand(case,seed)
    limit = 12 if case=='budget' else d.hosts//16
    actual = d.current.sum(axis=0)
    peak = int(by_method['hot-cpu']['peak_tasks'])
    must = set(map(int,np.flatnonzero(actual*100>105*peak)))
    chosen = {i for i,_ in place(d.history,'hot',limit)}
    check(must<=chosen,'unreplicated expert exceeds the claimed cpu peak')
    original = d.current.reshape(d.hosts,d.hosts//8,8).sum(axis=2)
    original[np.arange(d.hosts),np.arange(d.hosts)//8] = 0
    incoming = original.sum(axis=0)
    first,second = sorted(range(len(incoming)),key=lambda l:(-incoming[l],l))[:2]
    lower = max(0,int(incoming[first])-sum(sorted(
        (int(actual[i]) for i in range(first*8,first*8+8) if i not in must),
        reverse=True)[:limit-len(must)])-sum(int(actual[i]) for i in must if i//8==first))
    return dict(case=case,seed=seed,budget=limit,hot_peak=peak,allowed=105*peak//100,
                mandatory=len(must),free_slots=limit-len(must),busiest=first,second=second,
                mandatory_first=sum(i//8==first for i in must),
                mandatory_second=sum(i//8==second for i in must),
                first_original=int(incoming[first]),first_mandatory_bound=lower,
                repeated_before_cap=limit-len(set(eplb(d.history,limit))))


def vals(rr,key):
    return np.array([float(r[key]) for r in rr])


@lru_cache(None)
def bootstrap():
    return np.random.default_rng(711093).integers(0,8,(20000,8))


def reduction(a,b):
    return 100*(1-b.mean()/a.mean())


def compare(case,base,candidate,old,new):
    check([r['logical_sha'] for r in old]==[r['logical_sha'] for r in new] and len(old)==8,
          'unpaired gate demands')
    result = dict(case=case,base=base,candidate=candidate,n=8)
    for axis in ('cct_us','p95_us','peak_tasks','peak_in','bytes'):
        a,b = vals(old,axis),vals(new,axis)
        sample = bootstrap()
        gains = 100*(1-b[sample].mean(axis=1)/a[sample].mean(axis=1))
        lo,hi = np.quantile(gains,[.025,.975])
        result.update({axis+'_gain':round(reduction(a,b),5),axis+'_lo':round(lo,5),
                       axis+'_hi':round(hi,5),axis+'_wins':int((a>b).sum()),
                       axis+'_ties':int((a==b).sum())})
    # Exploratory sensitivity, without introducing simulated compute timings.
    saved = vals(old,'cct_us').mean()-vals(new,'cct_us').mean()
    extra = vals(new,'peak_tasks').mean()-vals(old,'peak_tasks').mean()
    result.update(saved_us=round(saved,6),extra_peak=round(extra,6),
                  crossover_ns=round(1000*saved/extra,4) if saved>0 and extra>0 else '')
    return result


def assess(case,rows):
    candidate,extra = ('guard-net','guard-cpu') if case=='budget' else ('leaf-net','leaf-cpu')
    targets = {k:compare(case,k,candidate,rr,rows[candidate]) for k,rr in rows.items() if k!=candidate}
    principal = ('hot-even','hot-cpu','hot-net')
    faster = all(targets[k]['cct_us_gain']>=3 and targets[k]['cct_us_wins']>=6 for k in principal)
    tails = all(targets[k]['p95_us_gain']>=-2 for k in principal)
    peak = targets['hot-cpu']['peak_tasks_gain']>=-5
    split = targets[extra]['cct_us_gain']>1 and targets[extra]['cct_us_wins']>=6
    risk = ((targets['none']['cct_us_gain']<-3 or targets['none']['peak_tasks_gain']<-5)
            if 'none' in targets else '')
    result = dict(case=case,candidate=candidate,network=faster,p95=tails,compute=peak,
                  joint=faster and tails and peak,separate_share=split,risk_against_none=risk)
    comparisons = list(targets.values())
    if case=='budget':
        comparisons.append(compare(case,'base-cpu','hot-cpu',rows['base-cpu'],rows['hot-cpu']))
    else:
        comparisons.append(compare(case,'none','hot-cpu',rows['none'],rows['hot-cpu']))
    return comparisons,result


def aggregate(rows):
    means,effects,bounds,verdicts = [],[],[],[]
    for case in (*CASES,'budget'):
        policies = EXTRA_POLICIES if case=='budget' else POLICIES
        buckets = {pol:[r for r in rows if r['case']==case and r['policy']==pol] for pol in policies}
        for j,ref in enumerate(buckets['hot-cpu']):
            group = {k:rr[j] for k,rr in buckets.items()}
            bounds.append(mandatory(case,int(ref['seed']),group))
            for k in ('logical_sha','hist_sha','total_tasks','tokens','hosts'):
                check(len({r[k] for r in group.values()})==1,'unequal workload')
            for prefix in ('hot', 'guard' if case=='budget' else 'leaf'):
                check(len({r['pair_sha'] for p,r in group.items() if p.startswith(prefix)})==1,
                      'replicas differ across assignment variants')
                check(int(group[prefix+'-net']['peak_tasks'])<=int(group[prefix+'-cpu']['peak_tasks']),
                      'net policy exceeds its own reference')
        for k,g in buckets.items():
            metrics = ('copies','total_tasks','moves','peak_tasks','peak_in','ingress_us',
                       'bytes','qps','cct_us','p95_us')
            averages = {metric:round(float(vals(g,metric).mean()),6) for metric in metrics}
            means.append(dict(case=case,policy=k,n=len(g),**averages))
        comparisons,decision = assess(case,buckets)
        effects.extend(comparisons)
        verdicts.append(decision)
    return {'means.csv':means,'effects.csv':effects,'bounds.csv':bounds,'verdicts.csv':verdicts}


def main(raw=False,write=False):
    if write and not raw:
        raise ValueError('building the evidence requires raw packets')
    rows = load('runs.csv')+load('budget.csv')
    unique = validate_grid(rows)
    timing = [] if write else load('timing.csv')
    if not write:
        check(len(timing)==len(rows),'missing timings')
    for i,r in enumerate(rows):
        meta,net,flows = plan(r['case'],int(r['seed']),r['policy'])
        validate_plan(r,meta,flows)
        if raw:
            evidence = raw_extract(r,net,flows)
            if write:
                timing.append(evidence)
            else:
                check(evidence=={k:(v if k in ('case','seed','policy') else int(v))
                                 for k,v in timing[i].items()},'raw timing mismatch')
        timing_check(timing[i],r,flows)
    tables = {'timing.csv':timing,**aggregate(rows)}
    for name,records in tables.items():
        if write:
            (OUT/name).write_text(encode(records))
        else:
            check(encode(records)==(OUT/name).read_text(),f'stale {name}')
    manifest = ''.join(f"{sha(OUT/f)}  {f}\n" for f in ('runs.csv','budget.csv',*tables))
    if write:
        (OUT/'SHA256SUMS').write_text(manifest)
    else:
        check((OUT/'SHA256SUMS').read_text()==manifest,'receipt changed')
    print(len(rows),'trials',unique,'unique inputs',sum(int(r['qps']) for r in rows),'QPs',
          sum(int(t['packets']) for t in timing),'observed packets')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',action='store_true')
    p.add_argument('--write',action='store_true')
    a = p.parse_args()
    main(a.raw,a.write)
