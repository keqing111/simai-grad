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

from . import shared_cap as mod
from .shared_next_audit import check_chain,check_loan,require,pair,pairs,gains,avg,clean
from .diagnostics import read
from .evaluate import check_run
from .lab import render
from .study import digest,sha,write_csv

OUT = mod.OUT
ARCHIVE = OUT/'receipts.csv.gz'
VECTORS = ('starts','sizes','e2e','ends','after','dst','counts')
TABLES = ('trials','summary','effects','gates')


# QP and barrier audit from shared_next_audit.inspect, extended to two
# iteration counts, per-request post-training exposure and cap checks.
def inspect(iters,case,seed,method,wait=False):
    w,spec,original,flows,policy = mod.setup(iters,case,seed,method)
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
    require(len(train)==2*per*width*iters and all(x['path']==x['job'] for x in train),
            'training path mismatch')
    require(sum(x['bytes'] for x in train)==4*(width-1)*(1<<20)*iters,'training volume')
    ends,gaps = [],[]
    for j in range(2):
        ts = [x for x in train if x['job']==j]
        prev = 0
        idle = []
        for step in range(per*iters):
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
        if method=='part-fit' or (method.startswith('cap-') and req.size<=mod.LIMIT):
            require(all(x['bytes']==min(mod.CAP, req.size-j*mod.CAP)
                        for j,x in enumerate(pieces)),'wrong cut')
        else:
            require(len(pieces)==1,'unexpected split')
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
    return dict(iters=iters,case=str(case),seed=seed,method=method,
                starts=[x.start_ns for x in original[:mod.N]],sizes=[x.size for x in original[:mod.N]],
                e2e=e2e,ends=ends,counts=list(map(len,chunks)),
                after=[sum(x['ready_ns']>=max(ends) for x in group) for group in chunks],
                dst=[group[0]['dst'] for group in chunks],
                kv_sha=digest(render(mod.FAB,original[:mod.N])),
                first_port_sha=digest(json.dumps([(x['src'],x['dst'],x['port'],x['path'],x['ack_path'])
                                                  for x in train if x['step']<160])),
                kv_qps=sum(map(len,chunks)),train_qps=len(train),
                loans=loans,loan_bytes=borrowed,late=late,late_bytes=late_bytes,wait_ns=wait_ns,
                ack_count=sum(x['acks'] for x in rows),nacks=sum(x['nacks'] for x in rows),
                pfc=obj['summary']['pfc_pause'],train_conflicts=sum(x['up_n']+x['down_n'] for x in train),
                port_sha=digest(json.dumps([(x['src'],x['dst'],x['port'],x['path'],x['ack_path']) for x in train])),
                parent_sha=digest(render(mod.FAB,original)),stream_sha=params['stream'],
                qp_sha=sha(w/'fct.txt'),binary=audit['executable'])


def export(wait=False):
    OUT.mkdir(parents=True,exist_ok=True)
    tmp = ARCHIVE.with_suffix('.tmp')
    with tmp.open('wb') as f, gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as z, io.TextIOWrapper(z,newline='') as t:
        for index,key in enumerate(mod.TRIALS):
            r = inspect(*key,wait=wait)
            if not index:
                writer = csv.DictWriter(t,fieldnames=list(r),lineterminator='\n')
                writer.writeheader()
            writer.writerow({k:' '.join(map(str,v)) if k in VECTORS else v for k,v in r.items()})
            if index%4==3:
                print('audit',index+1,key,flush=True)
    tmp.replace(ARCHIVE)


def load():
    with gzip.open(ARCHIVE,'rt') as inp:
        data = {}
        for key,row in zip(mod.TRIALS,csv.DictReader(inp),strict=True):
            for k in row:
                if k in VECTORS:
                    row[k] = np.array(row[k].split(),dtype=np.int64)
                elif k not in ('case','method','binary') and not k.endswith('_sha'):
                    row[k] = int(row[k])
            require(key==(row['iters'],row['case'],row['seed'],row['method']),'grid mismatch')
            data[key] = row
    require(len(data)==len(mod.TRIALS) and len({c['binary'] for c in data.values()})==1,
            'mixed binaries or repeated observations')
    return data


def expected_counts(method,b):
    qps=(b+mod.CAP-1)//mod.CAP
    if method=='part-fit':
        return qps
    if method.startswith('cap-'):
        return np.where(b<=mod.LIMIT,qps,1)
    return np.ones_like(b)


def summarize(c,base,fit,short_run):
    iters,method = c['iters'],c['method']
    b,t,lat = c['sizes'],c['starts'],c['e2e']
    require(all(len(c[k])==(2 if k=='ends' else mod.N) for k in VECTORS)
            and min(b)>0 and min(t)>=0 and np.all(np.diff(t)>=0)
            and np.all(lat>=b*8/100) and min(c['ends'])>0,'time or vector length')
    if method!='iso':
        pair(c,fit)
    else:
        require(np.array_equal(t,fit['starts']+2_000_000_000) and np.array_equal(b,fit['sizes']),
                'incorrect isolated reference')
    require(c['port_sha']==base['port_sha'] and base['starts'][0]>max(base['ends']),
            'training changed or reference overlap')
    require(c['kv_sha']==short_run['kv_sha'] and c['first_port_sha']==short_run['first_port_sha']
            and np.array_equal(t,short_run['starts']) and np.array_equal(b,short_run['sizes']),
            '20 and 40 step inputs differ')
    qps=c['counts']
    after=c['after']
    require(np.array_equal(qps,expected_counts(method,b)) and np.all((after>=0)&(after<=qps))
            and c['kv_qps']==sum(qps) and not c['wait_ns'],'fragmentation mismatch')
    require(c['train_qps']==256*iters and c['ack_count']>=c['train_qps']+c['kv_qps']
            and 0<=c['late']<=c['loans']<=c['kv_qps']
            and 0<=c['late_bytes']<=c['loan_bytes']<=b.sum(),'wrong QP counts or loan volumes')
    if method in ('iso','cap-static'):
        require(not c['loans'] and not c['train_conflicts'],'reserved path conflict')
    end,solo=max(c['ends']),max(base['ends'])
    require(np.all((after==qps)==(t>=end)) and np.all((after==0)|(t+lat>end)),
            'wrong post-training exposure')
    tail = np.argsort(lat,kind='stable')[-4:]
    long = b>mod.LIMIT
    def mean_us(mask):
        return lat[mask].mean()/1000 if mask.any() else None
    return dict(iters=iters,case=c['case'],seed=c['seed'],method=method,
                requests=mod.N,request_MiB=b.mean()/2**20,window_us=(t[-1]-t[0])/1000,
                over_n=int(long.sum()),over_us=mean_us(long),within_us=mean_us(~long),
                over_bytes_pct=100*b[long].sum()/b.sum(),over_parts=int(qps[long].sum()),
                kv_qps=c['kv_qps'],parts=qps.mean(),after_qps=int(after.sum()),
                after_pct=100*after.sum()/qps.sum(),tail_after_pct=100*after[tail].sum()/qps[tail].sum(),
                tail_over_n=int(long[tail].sum()),by_iso_pct=100*(t<solo).mean(),
                bytes_by_iso_pct=100*b[t<solo].sum()/b.sum(),finished_pct=100*(t+lat<=end).mean(),
                changed_pct=100*(c['dst']!=fit['dst']).mean() if method!='iso' else None,
                train_qps=c['train_qps'],train_max_us=end/1000,solo_us=solo/1000,
                train_penalty=100*(end/solo-1),kv_mean_us=lat.mean()/1000,
                kv_p95_us=np.quantile(lat,.95)/1000,kv_p99_us=np.quantile(lat,.99)/1000,
                hurt10_fit_pct=100*(lat*10>fit['e2e']*11).mean() if method!='iso' else None,
                loans=c['loans'],loan_pct=100*c['loan_bytes']/b.sum(),late=c['late'],
                pfc=c['pfc'],acks=c['ack_count'],nacks=c['nacks'])


def derive(data):
    trials,means,effects,gates = [],[],[],[]
    for (n,case,seed,m),row in data.items():
        trials.append(summarize(row,data[n,case,seed,'iso'],data[n,case,seed,'fit'],data[20,case,seed,m]))
    for iters,methods in mod.METHODS.items():
        for case in mod.SHAPES:
            groups={m:[r for r in trials if (r['iters'],r['case'],r['method'])==(iters,case,m)]
                    for m in methods}
            for m,g in groups.items():
                require([r['seed'] for r in g]==list(mod.SEEDS),'missing window')
                meta=dict(iters=iters,case=case,method=m)
                summary=dict(meta,seeds=len(g))
                summary.update({k:avg(g,k) for k in g[0] if k not in (*meta,'seed')})
                summary['train_penalty']=100*(avg(g,'train_max_us')/avg(g,'solo_us')-1)
                summary['protected_n']=sum(r['train_penalty']<=5 for r in g)
                means.append(summary)
                for ref in ('pin','fit','part-fit','cap-static','cap-fit'):
                    if ref not in groups or ref==m or m=='iso':
                        continue
                    control=groups[ref]
                    p=pairs(control,g,'kv_p95_us')
                    effects.append(dict(meta,baseline=ref,p95_gain=p['reduction'],p95_low=p['low'],
                                        p95_high=p['high'],p95_wins=p['wins'],p95_ties=p['ties'],
                                        mean_gain=gains(control,g,'kv_mean_us'),
                                        p99_gain=gains(control,g,'kv_p99_us'),
                                        within_gain=gains(control,g,'within_us'),
                                        over_gain=gains(control,g,'over_us')
                                        if all(x['over_us'] is not None for x in g) else None))
                if iters!=20 or m not in ('cap-fit','cap-clock'):
                    continue
                tests={k:gains(groups[k],g,'kv_p95_us') for k in ('fit','part-fit','cap-static')}
                wins=pairs(groups['fit'],g,'kv_p95_us')['wins']
                passed=(summary['train_penalty']<=5 and summary['protected_n']>=3
                        and wins>=3 and min(tests.values())>=5)
                side=min(gains(groups['fit'],g,k) for k in ('kv_mean_us','kv_p99_us'))>=-5
                gates.append(dict(meta,passes=int(passed),side_ok=int(side),
                                  train_penalty=summary['train_penalty'],protected_n=summary['protected_n'],
                                  wins_fit=wins,vs_fit=tests['fit'],vs_part_fit=tests['part-fit'],
                                  vs_cap_static=tests['cap-static'],vs_pin=gains(groups['pin'],g,'kv_p95_us')))
    return trials,means,effects,gates


def audit(write=False):
    paths=[ARCHIVE]+[OUT/(k+'.csv') for k in TABLES]
    manifest=OUT/'SHA256SUMS'
    def hashes():
        return ''.join(f'{sha(p)}  {p.name}\n' for p in paths)
    if not write:
        require(manifest.read_text()==hashes(),'receipt or table changed')
    tables=derive(load())
    with tempfile.TemporaryDirectory() as tmp:
        for target,rows in zip(paths[1:],tables,strict=True):
            actual=target if write else Path(tmp)/target.name
            write_csv(actual,clean(rows))
            if not write:
                require(actual.read_bytes()==target.read_bytes(),'outdated '+target.name)
    if write:
        manifest.write_text(hashes())
    rows=tables[0]
    print('trials',len(rows),'QP',sum(r['kv_qps']+r['train_qps'] for r in rows),
          'ACK',sum(r['acks'] for r in rows),'PFC',sum(r['pfc'] for r in rows),
          'NACK',sum(r['nacks'] for r in rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--raw',action='store_true')
    args=parser.parse_args()
    if args.raw:
        export()
    audit(args.write)
