"""Verify detector, QP and barrier logs; reduce one observation per original request."""
import argparse
import csv
import gzip
import io
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from . import shared_next as first
from . import shared_next_holdout as held
from . import shared_next_scale as scale
from .diagnostics import read
from .evaluate import check_run
from .lab import render
from .study import digest,sha,write_csv

SUITES = {'synthetic':first,'trace':held,'larger':scale}
OUT = first.OUT
CAP = first.CAP


def require(ok,why):
    if not ok:
        raise ValueError(why)


def inspect(suite,case,seed,method,wait=False):
    mod = SUITES[suite]
    w,spec,original,flows,policy = mod.setup(case,seed,method)
    path = w/'manifest.json'
    if wait:
        deadline = time.monotonic()+600
        while not path.is_file() and time.monotonic()<deadline:
            time.sleep(2)
    obj = json.loads(path.read_text())
    params = dict(policy=policy,seed=seed,topology=digest(mod.FAB.topology()),
                  stream=digest(render(mod.FAB,flows)),options=dict(audit=True,timeout=600))
    require(obj['parameters']==params, f'changed input {w.name}')
    audit = check_run(w,dict(obj['summary'],policy=policy,seed=seed),paths=True)
    require(audit['observed']==len(flows) and audit['executable']==sha(mod.EXE),'unexpected path or build')
    rows = read(w)
    require(all(x['acks']>0 and 0<=x['ack_seen']==x['ack_path']<4 and x['ack_q']==0
                and x['path']==x['observed'] and x['launch_ns']==x['ready_ns'] for x in rows),
            'bad ACK or path observation')
    train = rows[mod.N:len(original)]
    width = mod.FAB.leaves
    per = 2*(width.bit_length()-1)
    require(len(train)==2*per*width*first.ITERS and all(x['path']==x['job'] for x in train),
            'training path mismatch')
    require(sum(x['bytes'] for x in train)==4*(width-1)*(1<<20)*first.ITERS,'training volume')
    ends,gaps = [],[]
    for j in range(2):
        ts = [x for x in train if x['job']==j]
        prev = 0
        idle = []
        for step in range(per*first.ITERS):
            s = ts[width*step:width*(step+1)]
            start = prev
            if step and step%per==0:
                start += 150000
                idle.append((prev,start))
            require(len(s)==width and all(x['step']==step and x['ready_ns']==start for x in s),'broken barrier')
            prev = max(x['finish_ns'] for x in s)
        ends.append(prev)
        gaps.append(idle)
    if method=='iso':
        require(max(ends)<min(x['ready_ns'] for x in rows[:mod.N]),'overlap in reference')
    chunks = [[x] for x in rows[:mod.N]]
    for x in rows[len(original):]:
        require(8<=x['job']<8+mod.N,'unidentified continuation')
        chunks[x['job']-8].append(x)
    guards = policy.split('-')[1]
    loans = late = borrowed = late_bytes = wait_ns = 0
    e2e = []
    for i,(req,pieces) in enumerate(zip(original[:mod.N],chunks,strict=True)):
        check_chain(req,pieces,method)
        for x in pieces:
            if x['step'] and method.endswith('5'):
                wait_ns += 5000
            k,t = x['path'],x['ready_ns']
            if k>=2 or t>=ends[k] or guards=='pin':
                continue
            stop = check_loan(x,gaps[k],guards)
            loans += 1
            borrowed += x['bytes']
            if x['finish_ns']>stop:
                late += 1
                late_bytes += x['bytes']
        e2e.append(pieces[-1]['finish_ns']-req.start_ns)
    return dict(suite=suite,case=str(case),seed=seed,method=method,
                starts=[x.start_ns for x in original[:mod.N]],sizes=[x.size for x in original[:mod.N]],
                e2e=e2e,ends=ends,kv_qps=sum(map(len,chunks)),train_qps=len(train),
                loans=loans,loan_bytes=borrowed,late=late,late_bytes=late_bytes,wait_ns=wait_ns,
                ack_count=sum(x['acks'] for x in rows),nacks=sum(x['nacks'] for x in rows),
                pfc=obj['summary']['pfc_pause'],train_conflicts=sum(x['up_n']+x['down_n'] for x in train),
                port_sha=digest(json.dumps([(x['src'],x['dst'],x['port'],x['path'],x['ack_path']) for x in train])),
                parent_sha=digest(render(mod.FAB,original)),stream_sha=params['stream'],
                qp_sha=sha(w/'fct.txt'),binary=audit['executable'])


def check_chain(req,pieces,method):
    require(pieces and sum(x['bytes'] for x in pieces)==req.size,'lost logical bytes')
    require(pieces[0]['dst'] in [d.dst for d in req.offers],'unavailable decoder')
    t = req.start_ns
    for i,x in enumerate(pieces):
        if i and method.endswith('5'):
            t += 5000
        require(x['src']==req.src and x['dst']==pieces[0]['dst'] and x['step']==i and
                x['ready_ns']==t and x['finish_ns']>t,'bad decoder, gap or chunk order')
        t = x['finish_ns']


def check_loan(x,gaps,guard):
    t = x['ready_ns']
    window = [end for start,end in gaps if start<=t<end]
    require(guard in ('fit','idle','clock') and len(window)==1,'invalid loan outside permitted gap')
    if guard=='fit':
        require(0<x['estimate_ns']<=window[0]-t-5000,'missed fit estimate')
    elif guard=='clock':
        require(x['bytes']*8<=100*(window[0]-t-5000),'raw time over budget')
    return window[0]


def export(suite,wait=False):
    mod = SUITES[suite]
    archive = OUT/f'{suite}.csv.gz'
    OUT.mkdir(parents=True,exist_ok=True)
    tmp = archive.with_suffix('.tmp')
    with tmp.open('wb') as f, gzip.GzipFile(filename='',fileobj=f,mtime=0) as z, io.TextIOWrapper(z,newline='') as t:
        for i,key in enumerate(mod.TRIALS):
            r = inspect(suite,*key,wait=wait)
            if not i:
                writer = csv.DictWriter(t,fieldnames=list(r),lineterminator='\n')
                writer.writeheader()
            writer.writerow({k:(' '.join(map(str,v)) if isinstance(v,list) else v) for k,v in r.items()})
            if i%8==0:print(suite,i+1,flush=True)
    tmp.replace(archive)
    print(suite,len(mod.TRIALS),sha(archive),flush=True)


def load(suite):
    mod = SUITES[suite]
    data = {}
    with gzip.open(OUT/f'{suite}.csv.gz','rt') as inp:
        for key,row in zip(mod.TRIALS,csv.DictReader(inp),strict=True):
            case,seed,method = key
            require((row['suite'],row['case'],int(row['seed']),row['method'])==
                    (suite,str(case),seed,method),'grid mismatch')
            for k in row:
                if k in ('e2e','sizes','starts','ends'):
                    row[k] = np.fromstring(row[k],sep=' ',dtype=np.int64)
                elif k not in ('suite','case','method','binary') and not k.endswith('_sha'):
                    row[k] = int(row[k])
            data[key] = row
    require(len({r['binary'] for r in data.values()})==1,'mixed builds')
    require(len(data)==len(mod.TRIALS),'missing or repeated cells')
    return data


def pair(c,ref):
    require(np.array_equal(c['starts'],ref['starts']) and np.array_equal(c['sizes'],ref['sizes']) and
            c['parent_sha']==ref['parent_sha'] and c['port_sha']==ref['port_sha'],'unpaired inputs')


def summary_row(mod,c,baseline,fit):
    def normalized(r):
        return {**r,**{k:np.asarray(r[k]) for k in ('e2e','sizes','starts','ends')}}
    c,baseline,fit = map(normalized,(c,baseline,fit))
    method = c['method']
    n,b,t,lat = mod.N,c['sizes'],c['starts'],c['e2e']
    require(len(b)==len(t)==len(lat)==n and len(c['ends'])==2 and min(c['ends'])>0 and
            min(lat)>0 and np.all(np.diff(t)>=0) and min(t)>=0 and min(b)>0,'invalid durations')
    if method!='iso':
        pair(c,fit)
    require(c['port_sha']==baseline['port_sha'] and baseline['starts'][0]>max(baseline['ends']),
            'missing isolated reference or changed training ports')
    cap = CAP//2 if method.endswith('256') else CAP*2 if method.endswith('1024') else CAP
    qps = ((b+cap-1)//cap) if method.startswith('part-') else np.ones(n,dtype=int)
    wait = (qps-1)*5000 if method.endswith('5') else np.zeros(n,dtype=int)
    require(c['kv_qps']==sum(qps) and c['wait_ns']==sum(wait) and (lat>=wait+b*8/100).all(),
            'chunk or latency floor mismatch')
    width = mod.FAB.leaves
    expect = 4*width*(width.bit_length()-1)*first.ITERS
    require(c['train_qps']==expect and c['ack_count']>=c['kv_qps']+expect and
            0<=c['late']<=c['loans']<=c['kv_qps'] and
            0<=c['late_bytes']<=c['loan_bytes']<=b.sum(),'wrong QP counts or loan volumes')
    if method in ('static','part-static','iso'):
        require(c['loans']==c['train_conflicts']==0,'reserved path used during training')
    end = max(c['ends'])
    solo = max(baseline['ends'])
    short = lat[b<=CAP]
    hurt = (100*lat>110*fit['e2e']).sum() if method!='iso' else 0
    eligible = b*8<=(150000-5000)*100
    ideal = b*8/100
    return dict(suite=c['suite'],case=c['case'],seed=c['seed'],method=method,requests=n,
                whole_eligible_n=int(eligible.sum()),whole_eligible_byte_pct=100*b[eligible].sum()/b.sum(),
                fixed_wait_share_pct=100*sum(wait)/sum(ideal),
                bytes=int(b.sum()),request_MiB=b.mean()/2**20,short_n=len(short),
                window_us=(t[-1]-t[0])/1000,load=8*b.sum()/(t[-1]-t[0])/(width*200),
                by_iso_pct=100*(t<solo).mean(),bytes_by_iso_pct=100*b[t<solo].sum()/b.sum(),
                by_end_pct=100*(t<end).mean(),bytes_by_end_pct=100*b[t<end].sum()/b.sum(),
                finished_by_end_pct=100*(t+lat<=end).mean(),kv_qps=c['kv_qps'],parts=qps.mean(),
                train_qps=c['train_qps'],train_max_us=end/1000,train_avg_us=c['ends'].mean()/1000,
                solo_us=solo/1000,train_penalty=100*(end/solo-1),kv_mean_us=lat.mean()/1000,
                kv_p95_us=np.quantile(lat,.95)/1000,kv_p99_us=np.quantile(lat,.99)/1000,
                short_us=short.mean()/1000 if len(short) else None,
                hurt10_fit_pct=100*hurt/n if method!='iso' else None,
                wait_us=wait.mean()/1000,loans=c['loans'],loan_bytes=c['loan_bytes'],
                loan_pct=100*c['loan_bytes']/b.sum(),late=c['late'],late_bytes=c['late_bytes'],
                train_conflicts=c['train_conflicts'],pfc=c['pfc'],acks=c['ack_count'],nacks=c['nacks'])


def pairs(a,b,metric):
    x = np.array([row[metric] for row in a],dtype=float)
    y = np.array([row[metric] for row in b],dtype=float)
    require([r['seed'] for r in a]==[r['seed'] for r in b] and len(a) in (4,6),'bad paired samples')
    n = len(x)
    draws = np.indices((n,)*n,dtype=np.int8).reshape(n,-1)
    ratio = 100*(1-y[draws].mean(axis=0)/x[draws].mean(axis=0))
    return dict(reduction=100*(1-y.mean()/x.mean()),low=np.quantile(ratio,.025),
                high=np.quantile(ratio,.975),wins=int((x>y).sum()),ties=int((x==y).sum()),
                worst=100*(1-(y/x).max()))


def avg(group,k):
    values = [r[k] for r in group if r[k] is not None]
    return float(np.mean(values)) if values else None


def gains(x,y,k):
    return 100*(1-avg(y,k)/avg(x,k))


def derive(suite):
    data = load(suite)
    mod = SUITES[suite]
    trials = []
    for (case,seed,method),c in data.items():
        base = data[55 if mod is first else case,seed,'iso']
        fit = data[case,seed,'fit']
        trials.append(summary_row(mod,c,base,fit))
    means,contrasts,gates = [],[],[]
    for case in sorted({r['case'] for r in trials}):
        groups = {}
        for row in trials:
            if row['case']==case:
                groups.setdefault(row['method'],[]).append(row)
        met = ('kv_mean_us','kv_p95_us','kv_p99_us','short_us')
        for method,g in groups.items():
            require(len(g)==len(mod.SEEDS),'missing seed')
            summary = dict(suite=suite,case=case,method=method,seeds=len(g))
            summary.update({k:avg(g,k) for k in g[0] if k not in ('suite','case','method','seed')})
            summary['train_penalty'] = 100*(avg(g,'train_max_us')/avg(g,'solo_us')-1)
            summary['budget_ok_n'] = sum(r['train_penalty']<=5 for r in g)
            means.append(summary)
            if method=='iso':
                continue
            win = sum(x['kv_p95_us']<y['kv_p95_us'] for x,y in zip(g,groups['fit'],strict=True))
            refs = ('static','fit') if mod is scale else ('static','fit','part-static')
            test = {ref:gains(groups[ref],g,'kv_p95_us') for ref in refs}
            qualified = summary['train_penalty']<=5 and min(test.values())>=5
            if mod is not scale:
                qualified &= summary['budget_ok_n']>=5 and win>=5
            available = [k for k in ('short_us','kv_mean_us','kv_p99_us') if avg(g,k) is not None]
            side = min(gains(groups['fit'],g,k) for k in available)>=-5
            gates.append(dict(suite=suite,case=case,method=method,passes=int(qualified),
                              side_ok=int(side) if mod is not scale else None,
                              train_penalty=summary['train_penalty'],n_protected=summary['budget_ok_n'],
                              seeds=len(g),p95_wins_fit=win,vs_static=test['static'],vs_fit=test['fit'],
                              vs_part_static=test.get('part-static'),vs_pin=gains(groups['pin'],g,'kv_p95_us')))
            for ref in ('static','fit','part-fit','pin','part-static'):
                if ref==method or ref not in groups:continue
                result = pairs(groups[ref],g,'kv_p95_us')
                other = {k:gains(groups[ref],g,k) if avg(g,k) is not None else None for k in met}
                contrasts.append(dict(suite=suite,case=case,baseline=ref,method=method,
                                      train_max_us=gains(groups[ref],g,'train_max_us'),**other,
                                      p95_low=result['low'],p95_high=result['high'],
                                      p95_wins=result['wins'],p95_ties=result['ties'],p95_worst=result['worst']))
    return trials,means,contrasts,gates


def clean(rows):
    return [{k:round(float(v),6) if isinstance(v,(np.floating,float)) else v for k,v in row.items()}
            for row in rows]


def audit(write=False):
    archives = [OUT/f'{s}.csv.gz' for s in SUITES]
    if not write:
        required = {f'{s}.csv.gz' for s in SUITES}|{'trials.csv','summary.csv','effects.csv','gates.csv'}
        lines = (OUT/'SHA256SUMS').read_text().splitlines()
        require({line.split('  ')[1] for line in lines}==required and len(lines)==len(required),
                'missing or duplicate checksums')
        for line in lines:
            expected,name = line.split('  ')
            require(sha(OUT/name)==expected,'changed file '+name)
    sets = [derive(s) for s in SUITES]
    tables = ('trials','summary','effects','gates')
    with tempfile.TemporaryDirectory() as tmp:
        for i,name in enumerate(tables):
            rows = clean([r for dataset in sets for r in dataset[i]])
            target = OUT/f'{name}.csv'
            path = target if write else Path(tmp)/target.name
            write_csv(path,rows)
            if not write:require(path.read_bytes()==target.read_bytes(),'stale table '+name)
            archives.append(target)
    if write:
        (OUT/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in sorted(archives)))
    rows = [r for dataset in sets for r in dataset[0]]
    print('Trials',len(rows),'QP',sum(r['kv_qps']+r['train_qps'] for r in rows),
          'ACK',sum(r['acks'] for r in rows),'PFC',sum(r['pfc'] for r in rows),
          'NACK',sum(r['nacks'] for r in rows))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',action='store_true',help='audit raw QP logs and rebuild compact receipts')
    p.add_argument('--write',action='store_true',help='publish aggregate tables and hashes')
    args = p.parse_args()
    if args.raw:
        if not args.write: p.error('use --raw --write together to replace published output')
        for suite in SUITES:
            export(suite)
    audit(args.write)
