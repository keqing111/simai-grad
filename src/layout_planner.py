"""Verify a native implementation against the pre-existing SimAI inputs.

--measure builds the native planner and writes CPU timings into a specified directory.
--replay performs the same input checks without recording new timings.
Without options the program audits the published sample counts and statistics.
"""
import argparse
import csv
import json
import os
from collections import defaultdict
from itertools import product
from pathlib import Path
import random
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from .lab import ROOT,Fabric,render
from .shards import choose,compile_orders,certify,net_for,RULE,SIZE,OUT
from .study import digest,sha,write_csv

BINARY=ROOT/'bin/layout-planner'
SOURCE=ROOT/'tools/layout_planner.cpp'
RAW=OUT/'planner_times.csv'
SUMMARY=OUT/'planner_effects.csv'
GROUPS={'portfolio_confirm':48,'portfolio_extent':16,'shards_control':16,'shards_width':16,'shards_large':8}
MODES=('shared','full','mask')
REPEAT=32
BLOCKS=9
FLAGS=['-std=c++17','-O3','-Wall','-Wextra','-Werror']


def read_csv(path):
    with Path(path).open(newline='') as fp:return list(csv.DictReader(fp))


def inputs():
    """Read only the two frozen fair comparisons with identical path rules."""
    pairs={}
    seen={}
    versions=set()
    for tag,expected in GROUPS.items():
        here=defaultdict(dict)
        for row in read_csv(OUT/(tag+'.csv')):
            if row['rule']!=RULE or row['mapping'] not in ('best','auto'):continue
            n,count,seed=[int(row[k]) for k in ('ranks','count','seed')]
            width=int(row.get('width',4))
            k=(tag,n,width,count,seed)
            if (row['mapping'] in here[k] or int(row['payload'])!=SIZE
                    or int(row.get('rate',25))!=25 or int(row.get('service_ns',0))!=0):
                raise ValueError('incorrect treatment or payload')
            versions.add(row['binary'])
            sig=row['topology_sha'],seed,row['input_sha']
            obs=row['fct_sha'],int(row['qps']),round(float(row['span_us'])*1000)
            if seen.setdefault(sig,obs)!=obs:raise ValueError('different results for repeated inputs')
            here[k][row['mapping']]=row
        if len(here)!=expected:raise ValueError('incomplete group '+tag)
        for k,rows in sorted(here.items()):
            _,n,width,count,seed=k
            fab=net_for(n//width,width,count,seed)
            if set(rows)!={'best','auto'} or len({r['binary'] for r in rows.values()})!=1:
                raise ValueError('unpaired records')
            if any(digest(fab.topology())!=r['topology_sha'] for r in rows.values()):
                raise ValueError('inconsistent physical fabric')
            pairs[k]=(fab,rows)
    expected=set()
    for group,ranks,w,counts,seeds in [
            ('portfolio_confirm',128,4,(4,16,24,32),range(8301,8313)),
            ('portfolio_extent',256,4,(32,64),range(8401,8405)),
            ('portfolio_extent',512,4,(64,128),range(8401,8405)),
            ('shards_control',128,4,(32,),range(8601,8617)),
            ('shards_width',256,8,(16,32),range(8701,8709)),
            ('shards_large',1024,8,(64,128),range(8801,8805))]:
        expected.update((group,ranks,w,count,seed) for count,seed in product(counts,seeds))
    if set(pairs)!=expected or len(versions)!=1:raise ValueError('wrong input set or mixed simulators')
    return pairs


def request(fab,seed):
    if (not 2<=fab.leaves<=128 or fab.leaves&(fab.leaves-1) or fab.per_leaf not in (4,8)
            or fab.spines!=4 or fab.slow_hosts or not 0<fab.reduced<fab.trunk
            or len(dict(fab.slow_links))!=len(fab.slow_links)
            or any(x not in range(fab.leaves) or p not in range(4) for x,p in fab.slow_links)):
        raise ValueError('planner requires four spines and at most one slow uplink per leaf')
    order=list(range(1,fab.leaves))
    random.Random(20000+seed).shuffle(order)
    slow=dict(fab.slow_links)
    return ' '.join(map(str,[fab.leaves,fab.per_leaf,
           *(slow.get(i,4) for i in range(fab.leaves)),*order]))+'\n'


def decode(line,fab,timed):
    values=list(map(int,line.split()))
    l,w=fab.leaves,fab.per_leaf
    end=2+l*w
    if (values[:2]!=[l,w] or len(values)!=end+(BLOCKS*3 if timed else 0)
        or any(x<=0 for x in values[end:])):
        raise ValueError('incomplete result')
    rows=[values[i:i+l] for i in range(2,end,l)]
    if any(sorted(x)!=list(range(l)) for x in rows):raise ValueError('not a permutation')
    return rows,values[end:]


def native(cases,timed=False,binary=BINARY):
    exe=[str(binary)]+(['--time'] if timed else [])
    batch=''.join(request(fab,seed) for fab,seed in cases)
    lines=subprocess.run(exe,input=batch,text=True,stdout=subprocess.PIPE,check=True).stdout.splitlines()
    if len(lines)!=len(cases):raise ValueError('missing topology')
    for (fab,seed),line in zip(cases,lines):
        orders,times=decode(line,fab,timed)
        original=choose(fab,seed,'auto')[0]
        if original!=orders:raise ValueError(f'implementation disagrees on {fab}, seed={seed}')
        yield orders,times


def additional():
    for w in (4,8):
        for i,labels in enumerate(product(range(5),repeat=4)):
            yield Fabric(4,w,4,edge=200,reduced=25,
                         slow_links=tuple((k,x) for k,x in enumerate(labels) if x<4)),9000+i
        for leaves in (2,8,16,32,64,128):
            for j in range(8):
                seed=9800+j+leaves
                count=(7*j+3)%(leaves+1)
                if leaves==2:  # portfolio generator starts at four leaves
                    labels=random.Random(seed).sample(range(4),count)
                    yield Fabric(2,w,4,edge=200,reduced=25,slow_links=tuple(enumerate(labels))),seed
                else:
                    yield net_for(leaves,w,count,seed),seed


def verify_schedule(fab,orders,observed):
    trace=compile_orders(fab,SIZE,orders)
    if (len(trace)!=int(observed['qps']) or digest(render(fab,trace))!=observed['input_sha']
            or sum(f.size for f in trace)!=int(observed['bytes'])):
        raise ValueError('original QP sequence mismatch')
    certify(trace,fab,SIZE)


def metadata(k,rows):
    tag,n,w,c,seed=k
    shared,auto=[rows[x] for x in ('best','auto')]
    return dict(suite=tag,ranks=n,width=w,count=c,seed=seed,
                shared_input=shared['input_sha'],auto_input=auto['input_sha'],
                changed=int(shared['input_sha']!=auto['input_sha']),
                shared_ns=round(float(shared['span_us'])*1000),auto_ns=round(float(auto['span_us'])*1000),
                source_sha=sha(SOURCE))


def run(pairs,measure=False,binary=BINARY):
    cases=[(fab,k[-1]) for k,(fab,rows) in pairs.items()]
    checked=[]
    seen=defaultdict(int)
    for (k,(fab,rows)),(orders,samples) in zip(pairs.items(),native(cases,measure,binary),strict=True):
        verify_schedule(fab,[orders[0]]*fab.per_leaf,rows['best'])
        verify_schedule(fab,orders,rows['auto'])
        if measure:
            obs=metadata(k,rows)
            for j,mode in enumerate(MODES):
                for b in range(BLOCKS):obs[f'{mode}_{b}_ns']=samples[j*BLOCKS+b]
            checked.append(obs)
        seen[k[0]]+=1
        if seen[k[0]]!=GROUPS[k[0]]:continue
        print(k[0],GROUPS[k[0]]*2,'matched SimAI inputs and verified schedules',flush=True)
    stress=list(additional())
    n=sum(1 for _ in native(stress,binary=binary))
    if n!=1346:raise ValueError('missing auxiliary cases')
    print(n,'additional planner cases matched (no SimAI run)',flush=True)
    if measure:
        if len(checked)!=len(pairs):raise ValueError('incomplete native measurements')
        return checked


def costs(row):
    ans=[]
    for mode in MODES:
        samples=[int(row[f'{mode}_{b}_ns']) for b in range(BLOCKS)]
        if min(samples)<=0:raise ValueError('invalid CPU measurements')
        ans.append(median(samples)/REPEAT)
    return ans


def summary(pairs,measured):
    if len(measured)!=len(pairs):raise ValueError('incomplete published measurements')
    by=defaultdict(list)
    for (k,(_,rows)),row in zip(pairs.items(),measured,strict=True):
        state=metadata(k,rows)
        if any(str(x)!=row[key] for key,x in state.items()):raise ValueError('stale planner inputs')
        b,f,m=costs(row)
        savings=state['shared_ns']-state['auto_ns']
        by[k[:-1]].append((b,f,m,savings,state['changed']))
    for (tag,n,w,c),g in by.items():
        def mid(col):return median(x[col] for x in g)/1000
        yield dict(suite=tag,ranks=n,width=w,count=c,layouts=len(g),changed=sum(x[4] for x in g),
                   shared_us=mid(0),full_us=mid(1),mask_us=mid(2),
                   extra_us=median(m-b for b,f,m,s,d in g)/1000,
                   saved_cpu_us=median(f-m for b,f,m,s,d in g)/1000,
                   mask_faster=sum(m<f for b,f,m,s,d in g),
                   sim_saved_us=mid(3),communication_faster=sum(s>0 for b,f,m,s,d in g),
                   exceeds_planning=sum(s>0 and s>m-b for b,f,m,s,d in g))


def check(pairs,folder=OUT):
    info=json.loads((folder/'planner_build.json').read_text())
    if (info['source_sha']!=sha(SOURCE) or info['times_sha']!=sha(folder/RAW.name)
        or (info['repeat'],info['blocks'],info['flags'])!=(REPEAT,BLOCKS,FLAGS)
        or not info['affinity'] or len(info['binary_sha'])!=64):
        raise ValueError('inconsistent timing provenance')
    results=list(summary(pairs,read_csv(folder/RAW.name)))
    if read_csv(folder/SUMMARY.name)!=[{k:str(v) for k,v in r.items()} for r in results]:
        raise ValueError('planner summary mismatch')
    return results


def published():
    pairs=inputs()
    first=check(pairs)
    other=OUT/'planner_repeat'
    second=check(pairs,other)
    print('Timing study 1 and 2, individual cases covering extra CPU time:',
          sum(r['exceeds_planning'] for r in first),sum(r['exceeds_planning'] for r in second))
    return first,second


def rerun(pairs,folder=None):
    """Build from the current source so an old executable cannot label a new result."""
    with TemporaryDirectory(prefix='layout-') as tmp:
        exe=Path(tmp)/'planner'
        before=sha(SOURCE)
        subprocess.run(['g++',*FLAGS,str(SOURCE),'-o',str(exe)],check=True)
        binary=sha(exe)
        observed=run(pairs,folder is not None,exe)
        if (before,binary)!=(sha(SOURCE),sha(exe)):raise ValueError('source or executable changed')
        if folder is None:return
        model=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                    if line.startswith('model name')),'unknown')
        info=dict(source_sha=before,binary_sha=binary,compiler=subprocess.check_output(
            ['g++','--version'],text=True).splitlines()[0],flags=FLAGS,blocks=BLOCKS,repeat=REPEAT,
            processor=model,affinity=sorted(os.sched_getaffinity(0)))
        folder.mkdir(exist_ok=True,parents=True)
        path=folder/RAW.name
        write_csv(path,observed)
        write_csv(folder/SUMMARY.name,list(summary(pairs,read_csv(path))))
        info['times_sha']=sha(path)
        (folder/'planner_build.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--measure',type=Path,metavar='DIRECTORY')
    modes.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    data=inputs()
    if args.measure or args.replay:rerun(data,args.measure)
    for r in (check(data,args.measure) if args.measure else published()[0]):
        print(r['suite'],r['ranks'],r['count'],'extra us',round(r['extra_us'],3),
              'exceeds',r['exceeds_planning'],'/',r['layouts'])
