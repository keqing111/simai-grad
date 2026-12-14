"""Verify the two-stage MoE experiment and its compressed control receipts."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import re
import time
import numpy as np

from .lab import render
from .moe_next_audit import check,encode
from .ready_moe_control import (OUT,CONTROLS,CACHE,control,check_control,trial as ctl_trial,
                                 fabric,SEEDS,HOSTS,WIDTHS)
from .ready_moe import INDEX,BATCHES,CASES,policies,schedule,trial,grid,WIDTH
from .study import digest,sha
from .recheck import compare


def read(name):
    with (OUT/name).open() as source:
        return list(csv.DictReader(source))


def receipt(n,row,flows,raw_call):
    check(row['input_sha']==digest(render(fabric(n),flows)),'wrong traffic file')
    check(len(flows)==int(row['qps']) and sum(f.size for f in flows)==int(row['bytes']),'bad volume')
    cross = [f for f in flows if f.src//8!=f.dst//8]
    check(len(cross)==int(row['observed']) and
          sum((f.size+8999)//9000 for f in cross)<=int(row['packets']),'bad path count')
    check(int(row['pfc'])>=0 and int(row['first_ns'])>0,'invalid receipt')
    check(all(re.fullmatch('[0-9a-f]{64}',row[k]) for k in ('binary','fct_sha')),'invalid digest')
    check(flows[int(row['last0'])].step==0 and int(row['last0'])>=0,'wrong dispatch completion')
    if raw_call:
        check((CACHE/row['reference']/'manifest.json').exists(),'missing simulation')
        check({k:str(v) for k,v in raw_call().items()}==row,'raw result changed')


def verify_counts(rows,raw=False):
    check([(int(r['n']),int(r['seed']),int(r['index'])) for r in rows]==CONTROLS,'control grid')
    for r,(n,s,i) in zip(rows,CONTROLS,strict=True):
        flows = control(n,s,i)
        check_control(n,i,flows)
        check(r['reference']==f'control-{n}-{s}-{i}' and int(r['second_ns'])==int(r['last1'])==0,
              'wrong control record')
        receipt(n,r,flows,(lambda:ctl_trial(n,s,i)) if raw else None)


def verify_data(rows,raw=False,follow=False):
    jobs = grid()
    unique = {}
    live = {}
    for n,c,s,m in jobs:
        _,meta,x = policies(n,c,s)[m]
        key = meta['reference']
        if follow:
            deadline = time.monotonic()+600
            while not any(r['reference']==key for r in rows):
                check(time.monotonic()<deadline,'no new result for ten minutes')
                time.sleep(1)
                rows[:] = read('runs.csv')
        items = [r for r in rows if r['reference']==key]
        check(len(items)==1,'unregistered reference')
        r = live[key] = items[0]
        flows = schedule(n,s,x)
        receipt(n,r,flows,(lambda:trial(n,c,s,m)) if raw else None)
        half = len(flows)//2
        fwd = Counter((f.src,f.dst,f.size) for f in flows if f.step==0)
        rev = Counter((f.dst,f.src,f.size) for f in flows if f.step==1)
        expect = Counter((int(u),int(v*8+u%8),int(x[u,v])*WIDTH) for u,v in zip(*np.nonzero(x)))
        check(fwd==rev==expect and half<=int(r['last1'])<len(flows),'wrong return matrix')
        check(all(f.src%8==f.dst%8 and f.job==0 and f.path in range(4) for f in flows),
              'unexpected relay')
        for t,key in enumerate(('first_ns','second_ns')):
            part = flows[t*half:(t+1)*half]
            for fn,cap in ((lambda f:f.src,100),(lambda f:f.dst,100),
                           (lambda f:(f.src//8,f.path),100),(lambda f:(f.dst//8,f.path),100)):
                load = Counter()
                for f in part:
                    load[fn(f)] += f.size
                check(int(r[key])*cap>=8*max(load.values()),'below physical serialization bound')
        key = n,s,r['input_sha']
        v = r['first_ns'],r['second_ns'],r['fct_sha']
        check(unique.setdefault(key,v)==v,'inconsistent repeated input')
    check([(int(r['n']),r['case'],int(r['seed']),r['owner']) for r in rows]==jobs,'data grid')
    check(list(live.values())==rows==read('runs.csv'),'changed observations')


def compose(counts,data):
    cost = {(int(r['n']),int(r['seed']),int(r['index'])):int(r['first_ns']) for r in counts}
    actual = {r['reference']:r for r in data}
    results = []
    for n,c,s in BATCHES:
        opts = policies(n,c,s)
        bounds = [opts[m][1]['witness'] for m in ('thin','probe','full')]
        check(bounds==sorted(bounds) and bounds[2]==opts['cpu'][1]['peak'],'invalid nested certificate')
        for m,(_,meta,_) in opts.items():
            r = actual[meta['reference']]
            ctl = cost[n,s,INDEX[m]]
            fwd = int(r['first_ns'])
            back = int(r['second_ns'])
            check(meta['one_way_bytes']*2==int(r['bytes']) and meta['n']==int(r['n'])
                  and meta['case']==r['case'] and meta['seed']==int(r['seed']),'unmatched input')
            results.append(dict(**meta,control_us=ctl/1000,dispatch_us=fwd/1000,return_us=back/1000,
                                service_us=(fwd+back)/1000,total_us=(ctl+fwd+back)/1000))
    return results


def contrasts(n,c,groups,base,target,metric,mode='fair'):
    def values(m):
        v = 'service_us' if mode=='free-cpu' and m=='cpu' else metric
        return [r[v] for r in groups[m]]
    return dict(n=n,mode=mode,**compare(values(base),values(target),c,base,target,metric))


def derive(rows):
    means,effects,verdicts = [],[],[]
    avg = lambda a,k:round(float(np.mean([r[k] for r in a])),6)
    for n,c in CASES:
        groups = {m:[r for r in rows if r['n']==n and r['case']==c and r['method']==m] for m in INDEX}
        for m,g in groups.items():
            check([x['seed'] for x in g]==list(SEEDS),'bad pairing')
            check(all(all(a[k]==b[k] for k in ('pair_sha','logical_sha','history_sha','cpu_cap'))
                      and a['peak']<=b['peak'] for a,b in zip(g,groups['cpu'],strict=True)),
                  'unpaired or unsafe allocation')
            means.append(dict(n=n,case=c,method=m,active=sum(x['active'] for x in g),
                exact_cap=sum(x['witness']==x['cpu_cap'] for x in g),
                same_as_full=sum(a['reference']==b['reference']
                                 for a,b in zip(g,groups['full'],strict=True)),
                **{k:avg(g,k) for k in ('witness','cpu_cap','peak','incoming','one_way_bytes',
                                        'control_us','dispatch_us','return_us','service_us','total_us')}))
        for a,b in (('cpu','always'),('cpu','full'),('cpu','thin'),('cpu','probe'),
                    ('always','full'),('full','thin'),('full','probe'),('thin','probe')):
            for metric in ('control_us','dispatch_us','return_us','service_us','total_us',
                           'one_way_bytes','incoming','peak'):
                effects.append(contrasts(n,c,groups,a,b,metric))
            if a=='cpu':
                effects.append(contrasts(n,c,groups,a,b,'total_us','free-cpu'))
        for m in ('probe','thin'):
            v = contrasts(n,c,groups,'cpu',m,'total_us')
            w = contrasts(n,c,groups,'full',m,'total_us')
            ratio = .97 if c=='mixed' else (1.01 if c=='uniform' else 1.)
            margin = ratio*v['base_avg']-v['new_avg']
            verdicts.append(dict(n=n,case=c,method=m,gain=v['reduction'],vs_full=w['reduction'],
                wins=v['wins'],margin_us=round(margin,6),within_full=int(w['reduction']>=-1),
                cpu_target=(int(margin>=0 and (c!='mixed' or v['wins']>=6))
                            if c in ('mixed','uniform') else '')))
    return {'decisions.csv':rows,'means.csv':means,'effects.csv':effects,'verdicts.csv':verdicts}


def main(raw=False,write=False,follow=False):
    check(not write or raw,'verify before writing')
    counts,data = read('control.csv'),read('runs.csv')
    verify_counts(counts,raw)
    verify_data(data,raw,follow)
    check(len({x['binary'] for x in counts+data})==1 and counts==read('control.csv'),'mixed build')
    derived = derive(compose(counts,data))
    for name,records in derived.items():
        text = encode(records)
        if write:
            (OUT/name).write_text(text)
        check((OUT/name).read_text()==text,'changed table '+name)
    sums = ''.join(f'{sha(OUT/k)}  {k}\n' for k in ('control.csv','runs.csv',*derived))
    if write:
        (OUT/'SHA256SUMS').write_text(sums)
    check((OUT/'SHA256SUMS').read_text()==sums,'changed hashes')
    for label,batch in (('control',counts),('data',data)):
        print(label,len(batch),'records',*(f'{k}={sum(int(r[k]) for r in batch)}'
              for k in ('qps','observed','packets','pfc')))
    for m in ('probe','thin'):
        good = all(r['within_full'] and r['cpu_target']!=0 for r in derived['verdicts.csv']
                   if r['method']==m)
        print(m,'overall',good)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',action='store_true')
    p.add_argument('--write',action='store_true')
    p.add_argument('--follow',action='store_true',help='consume each atomic run receipt as it appears')
    main(**vars(p.parse_args()))
