"""Seeded experiment driver. Python prepares inputs and reads SimAI completions only."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import csv
import hashlib
import itertools
import json
import os
import time
import numpy as np
from .lab import Fabric, Flow, ROOT, BIN, simulate, render


def rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([seed,stream]))


def ark_traffic(seed, qps, count=1000, scale=1):
    """ARK §4.1, bounded shifted rank-Zipf approximating unspecified token binning.

    Scaling divides bytes and interarrival times together. scale=1 is the
    unscaled replication. A 128 KiB unit is K,V * 32 layers * 8 KV heads *
    128 dimensions * 2 bytes.
    """
    if count<1 or min(qps,scale)<=0:
        raise ValueError('invalid traffic parameters')
    cdf=np.cumsum(np.arange(1,51430,dtype=np.float64)**(-0.7))
    tokens=1000+np.searchsorted(cdf/cdf[-1],rng(seed,0).random(count))
    times=rng(seed,1).exponential(1,count).cumsum()*1e9/(qps*scale)
    src=rng(seed,2).integers(0,8,count)
    dst=rng(seed,3).integers(8,16,count)
    return [Flow(round(t),int(a),int(b),max(1,round(int(n)*131072/scale)))
            for t,a,b,n in zip(times,src,dst,tokens)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def metrics(rows):
    t=np.asarray([r['finish_ns']-r['ready_ns'] for r in rows],dtype=np.float64)/1000
    b=np.asarray([r['bytes'] for r in rows],dtype=np.int64)
    span=(max(r['finish_ns'] for r in rows)-min(r['ready_ns'] for r in rows))/1e3
    return dict(n=len(rows),bytes=int(b.sum()),mean_us=float(t.mean()),
                median_us=float(np.median(t)),p95_us=float(np.quantile(t,0.95)),
                p99_us=float(np.quantile(t,0.99)),max_us=float(t.max()),
                span_us=float(span),goodput_gbps=float(8*b.sum()/span/1000),
                fallback_count=sum(r['fallback'] for r in rows))


def verify_fct(work,rows):
    # Independent cross-check against original SimAI QP trace. 0x0bXXXX01 encodes endpoint XXXX.
    seen=set()
    expected={(r['src'],r['dst'],r['port']):(r['bytes'],r['launch_ns'],r['finish_ns']) for r in rows}
    if len(expected)!=len(rows):
        raise ValueError('QP reuse')
    with (work/'fct.txt').open() as f:
        for line in f:
            src,dst,port,dp,b,start,duration,_=line.split()
            k=((int(src,16)>>8)&65535,(int(dst,16)>>8)&65535,int(port))
            got=(int(b),int(start),int(start)+int(duration))
            if int(dp)!=100 or k in seen or got!=expected[k]:
                raise ValueError(f'bad QP record for {k}')
            seen.add(k)
    if len(seen)!=len(rows):
        raise ValueError('missing QP record')


def execute(work, fab, flows, policy, seed, *, binary=BIN, **kwargs):
    work=Path(work)
    files=('flows.csv','traffic.txt','topo.txt','SimAI.conf','fct.txt','pfc.txt')
    conf=dict(stream=digest(render(fab,flows)),topology=digest(fab.topology()),
              seed=seed,policy=policy,options=kwargs)
    signature=digest(json.dumps(conf,sort_keys=True))
    path=work/'manifest.json'
    if path.exists():
        obj=json.loads(path.read_text())
        if obj['input_signature']!=signature or obj['executable_sha']!=sha(binary) or obj['hashes']!={k:sha(work/k) for k in files}:
            raise ValueError(f'stale or changed cache in {work}')
        return obj['summary']
    start=time.monotonic()
    exe_hash=sha(binary)
    rows=simulate(work,fab,flows,policy,seed=seed,binary=binary,**kwargs)
    verify_fct(work,rows)
    record=metrics(rows)
    with (work/'pfc.txt').open() as f:
        record['pfc_pause']=sum(int(s.split()[-1])==1 for s in f)
    record.update(input_sha=conf['stream'],elapsed_s=round(time.monotonic()-start,3))
    obj=dict(input_signature=signature,parameters=conf,executable_sha=exe_hash,
             hashes={k:sha(work/k) for k in files},summary=record)
    temp=work/'manifest.tmp'
    temp.write_text(json.dumps(obj,indent=2)+'\n')
    temp.replace(path)
    return record


def write_csv(path, records):
    if not records:
        raise ValueError('empty result')
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def parallel(items, run, workers, output):
    results={}
    errors=[]
    with ThreadPoolExecutor(workers) as pool:
        futures={pool.submit(run,*item):i for i,item in enumerate(items)}
        for f in as_completed(futures):
            i=futures[f]
            try:
                results[i]=f.result()
                record=results[i]
                timing=''
                for field,scale in [('mean_us',1),('span_us',1),('span_ns',.001)]:
                    if field in record:
                        timing=f'{field.split("_")[0]} {record[field]*scale:.3f} us'
                        break
                print(f'{len(results)}/{len(items)}',items[i],timing,flush=True)
                write_csv(output,[results[k] for k in sorted(results)])
            except Exception as e:
                errors.append((items[i],str(e)))
                print('FAILED',items[i],repr(e),flush=True)
    if errors:
        raise RuntimeError(errors)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='paper')
    p.add_argument('--seeds',type=int,nargs='+',default=[20261212])
    p.add_argument('--rates',type=int,nargs='+',default=[25,5,30,1,10,15,20])
    p.add_argument('--policies',nargs='+',default=['ecmp','ark'])
    p.add_argument('--count',type=int,default=1000)
    p.add_argument('--scale',type=int,default=1)
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--binary',type=Path,default=BIN)
    p.add_argument('--audit',action='store_true')
    args=p.parse_args()
    items=list(itertools.product(args.seeds,args.rates,args.policies))
    def run(seed,qps,policy):
        work=ROOT/'runs'/args.tag/f's{seed}-r{qps}-{policy}'
        result=execute(work,Fabric(),ark_traffic(seed,qps,args.count,args.scale),
                       policy,seed,audit=args.audit,timeout=30000,binary=args.binary.resolve())
        return dict(seed=seed,qps=qps,policy=policy,scale=args.scale,**result)
    parallel(items,run,args.workers,ROOT/'results'/f'{args.tag}.csv')


if __name__=='__main__':
    main()
