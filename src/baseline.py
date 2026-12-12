"""Independent byte, coverage and path checks for the stock sample and pilot groups."""
from __future__ import annotations
import argparse,csv,json,math
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import pandas as pd
from .study import ROOT,sha,write_csv,ark_traffic,digest,render,Fabric
from .evaluate import check_run


def native_bytes(fct):
    sent=Counter()
    received=Counter()
    n=0
    for line in Path(fct).read_text().splitlines():
        a,b,_,_,v,*_=line.split()
        sent[(int(a,16)>>8)&65535]+=int(v)
        received[(int(b,16)>>8)&65535]+=int(v)
        n+=1
    expected={h:146800640 for h in range(8)}
    if sent!=expected or received!=expected:raise ValueError('native endpoint volume')
    return n,sum(sent.values())


def verify_pair(pair):
    if len(pair)!=2 or {r['policy'] for r in pair}!={'ark','ecmp'}:
        raise ValueError('missing policy')
    for k in ('seed','qps','scale','input_sha','bytes','n'):
        if len({r[k] for r in pair})!=1:raise ValueError(f'unpaired {k}')
    a=pair[0]
    data=ark_traffic(a['seed'],a['qps'],a['n'],a['scale'])
    if digest(render(Fabric(),data))!=a['input_sha'] or sum(f.size for f in data)!=a['bytes']:
        raise ValueError('different paper workload')


def occupancy(rows,spines):
    """Event sweep [ready, finish). Collision with an idle alternative in the two-leaf case."""
    events=defaultdict(list)
    for f in rows:
        k=int(f['path'])
        if not 0<=k<spines:raise ValueError('bad spine ID')
        events[int(f['ready_ns'])].append((k,1))
        events[int(f['finish_ns'])].append((k,-1))
    prev=lo=min(events)
    empty=occupied=peak=total=0
    count=[0]*spines
    for t in sorted(events):
        if min(count)==0 and max(count)>1:empty+=t-prev
        if min(count)>0:occupied+=t-prev
        for k,d in events[t]:count[k]+=d
        if min(count)<0:raise ValueError('unbalanced reservation')
        peak=max(peak,max(count))
        total=max(total,sum(count))
        prev=t
    if any(count):raise ValueError('incomplete flows')
    return dict(peak_single=peak,peak_total=total,underused_fraction=empty/(prev-lo),
                all_busy_fraction=occupied/(prev-lo))


def audit(tag,entries,paths,table):
    exe=set()
    acc=dict(trials=len(entries),requests=0,network_bytes=0,observed=0)
    for path,row in entries:
        info=check_run(path,row,paths=paths)
        exe.add(info.pop('executable'))
        for k,x in info.items():acc[k]+=x
    if len(exe)!=1:raise ValueError('mixed executable')
    return dict(group=tag,**acc,executable_sha=exe.pop(),table_sha=sha(table))


def study(tag):
    pilot=tag=='pilot_ark'
    table=ROOT/'results'/f'{tag}.csv'
    data=pd.read_csv(table)
    expected=set(product([71,72,73] if pilot else [20261212],
                         [1,5,15,25,30] if pilot else [1,5,10,15,20,25,30]))
    if set(zip(data.seed,data.qps))!=expected:raise ValueError('wrong load sweep')
    entries=[]
    busy=[]
    for (seed,r),p in data.groupby(['seed','qps']):
        pair=p.to_dict('records')
        verify_pair(pair)
        if pair[0]['scale']!=(256 if pilot else 1) or pair[0]['n']!=(384 if pilot else 1000):
            raise ValueError('wrong scale')
        for a in pair:
            alg=a['policy']
            path=ROOT/'runs'/tag/f's{seed}-r{r}-{alg}'
            entries.append((path,a))
            with (path/'flows.csv').open() as f:
                busy.append(dict(seed=int(seed),qps=int(r),policy=alg,**occupancy(csv.DictReader(f),4)))
    info=audit(tag,entries,pilot,table)
    write_csv(ROOT/'results/audit'/f'{tag}.csv',[info])
    write_csv(ROOT/'results'/f'{tag}_occupancy.csv',busy)
    return info


def alternatives():
    root=ROOT/'runs/pilots'
    entries=[]
    for code,n in [('collectives',24),('incast',24),('stagger',18),('topology',36)]:
        tag='pilot_'+code
        table=ROOT/'results'/f'{tag}.csv'
        data=pd.read_csv(table)
        inputs=[]
        for row in data.to_dict('records'):
            if code=='collectives':
                run='ar-{ranks}-{algorithm}-{payload}-{reduced}'.format_map(row)
                row.update(seed=73,policy='fixed')
            elif code=='incast':
                run='incast-{fan}-{cc}-{distinct}'.format_map(row)
                row.update(seed=74,policy='ark')
            elif code=='stagger':run='shift-{seed}-{policy}-{delay_ns}'.format_map(row)
            else:run='topo-{spines}-{placement}-{policy}-{seed}'.format_map(row)
            inputs.append((root/run,row))
        if len(inputs)!=n or len({p for p,_ in inputs})!=n:raise ValueError('incomplete pilot')
        entries.append(audit(tag,inputs,True,table))
    path=root/'solo'
    m=json.loads((path/'manifest.json').read_text())
    entries.append(audit('solo',[(path,dict(seed=55,policy='fixed',**m['summary']))],
                         True,ROOT/'results/shift.csv'))
    n,volume=native_bytes(ROOT/'runs/native/llama_hpn7_fct.txt')
    if n!=896:raise ValueError('native QP count')
    write_csv(ROOT/'results/audit/pilots.csv',entries)
    return dict(native_qps=n,native_bytes=volume,**{k:sum(e[k] for e in entries)
                for k in ['trials','requests','network_bytes','observed']})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+',choices=['pilot_ark','paper','pilots'])
    for name in p.parse_args().tags:
        print(name,alternatives() if name=='pilots' else study(name))
