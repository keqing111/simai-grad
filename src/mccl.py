"""Replay the CoNEXT MCCL authors' artifact, preserve exact inputs, and check schedule transfer."""
from __future__ import annotations
from pathlib import Path
from collections import Counter
import argparse,csv,itertools,os,re,subprocess,json,hashlib
from .study import ROOT,sha,write_csv

SRC=ROOT/'build/mccl'
BASE=SRC/'astra-sim-alibabacloud'
IN=BASE/'inputs'
BINARY=SRC/'bin/SimAI_simulator'
LOGS=ROOT/'runs/mccl'
OUT=ROOT/'results/mccl'
AUTHORS={'equiv':('E1-equivalence',32),'single':('E2-single',16),
         'mccl':('E3-mccl',22),'e2e':('E4-e2e',8)}
BRANCH='3808dd2e0a2dc9d17b4e22a2cad5653061419102'


def shifted(data):
    """Relocate the 50 Gb/s fault to rail 1. Keep CRLF and link order unchanged."""
    a,b=b'0 18 50Gbps 0.0005ms 0',b'1 19 400Gbps 0.0005ms 0'
    if data.splitlines().count(a)!=1 or data.splitlines().count(b)!=1:raise ValueError('unknown failure file')
    return data.replace(a,a.replace(b'50G',b'400G')).replace(b,b.replace(b'400G',b'50G'))


def measured(folder,custom):
    if (folder/'exit_code').read_text().strip()!='0':raise ValueError('bad exit '+str(folder))
    log=(folder/'run.log').read_text(errors='replace')
    m=re.findall(r'All messages finished\. Stopping simulation at time (\d+)',log)
    if len(m)!=1 or int(m[0])<=0:raise ValueError('incomplete '+str(folder))
    if custom:
        if 'Found matching MSCCL XML algorithm' not in log or 'No matching MSCCL XML algorithm' in log:
            raise ValueError('fallback '+str(folder))
    elif 'Using MSCCL Custom Flow' in log:raise ValueError('expected native handling')
    return int(m[0])


def check_xml(log,label,algo,schedule=''):
    """Validate all observed group/plan matches, including repeats, in E1-E4."""
    expected=Counter()
    if label=='DeepSeek671B-transformer':
        for group in (1,2):
            expected[group,'EP','nccl/priority-1/NCCL_AllGather_64gpus_8nodes.xml']=1
            expected[group,'EP','nccl/priority-1/NCCL_AllToAll_P2P_64gpus.xml']=2
    elif label=='DeepSeek671B-grad':
        for op in ('AllGather','ReduceScatter'):
            expected[0,'DP',f'nccl/priority-1/NCCL_{op}_128gpus_16nodes.xml']=1
            for group in range(3,67):
                expected[group,'DP_EP',f'nccl/priority-0/NCCL_{op}_2gpus_2nodes_DPEP.xml']=1
    elif algo!='simai_native':
        name={'ag':'AllGather_16gpus_2nodes','a2a':'AllToAll_P2P_16gpus'}[label.split('-')[0]]
        expected[0,'TP',schedule or f'nccl/priority-1/NCCL_{name}.xml']=1
    seen=Counter()
    for line in log.splitlines():
        if 'Found matching MSCCL XML algorithm' not in line:continue
        m=re.fullmatch(r'Found matching MSCCL XML algorithm for Group#(\d+) \((\w+)\): '
                       r'astra-sim-alibabacloud/inputs/msccl/(\S+\.xml)',line.strip())
        if not m:raise ValueError('unparseable XML match')
        seen[int(m[1]),m[2],m[3]]+=1
    if seen!=expected:raise ValueError('missing, duplicate or wrong XML match for '+label)
    return sum(seen.values())


def expand(tag,r):
    if tag=='E1-equivalence':
        if r['status']!='PASS' or r['nccl_msccl_ns']!=r['simai_native_ns']:raise ValueError('not equivalent')
        for key,field in [('nccl','nccl_msccl_ns'),('simai_native','simai_native_ns')]:
            yield key,int(r[field])
    else:
        if r['schedule']!='msccl' or r['status']!='SUCCESS':raise ValueError('unconfirmed schedule')
        yield r['algorithm'],int(r['sim_time_ns'])


def table(path,tag):
    result={}
    with path.open() as inp:
        for row in csv.DictReader(inp):
            for alg,value in expand(tag,row):
                key=row['workload'],row['failure_type'],alg
                if key in result:raise ValueError('duplicate row')
                result[key]=(value,row.get('schedule_file',''))
    return result


def verify_source():
    for root,rev in [(SRC,BRANCH),(SRC/'SimCCL','99b2f3874ace45ca34257a941b05091f05c244e9'),
                     (SRC/'ns-3-alibabacloud','0ebcacb3f2df2040485f297a39bfb181b7f7de8e')]:
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()!=rev:
            raise ValueError('unexpected artifact revision')
        changed=set(subprocess.check_output(['git','diff','--name-only','HEAD','--ignore-submodules'],
                                             cwd=root,text=True).splitlines())
        allowed={SRC:{'scripts/build.sh','astra-sim-alibabacloud/inputs/config/SimAI.conf'},
                 SRC/'SimCCL':{'src/mock/v2.30/MockNcclLog.h'}}.get(root,set())
        if changed!=allowed:raise ValueError(f'unexpected changes {changed}')
        for path in changed:
            original=subprocess.check_output(['git','show','HEAD:'+path],cwd=root)
            if original.replace(b'/etc/astra-sim',os.fsencode(SRC/'isolated'))!=(root/path).read_bytes():
                raise ValueError('artifact edit other than log relocation')
    return sha(BINARY)


def verify(name):
    tag,n=AUTHORS[name]
    binary=verify_source()
    output=LOGS/name
    provenance=(output/'provenance.txt').read_text()
    if binary not in provenance or BRANCH not in provenance:raise ValueError('provenance mismatch')
    actual=table(output/tag/'results.csv',tag)
    ref=table(SRC/'artifact/expected'/f'{tag}.csv',tag)
    if len(ref)!=n or ref.keys()!=actual.keys():raise ValueError('incomplete paper replication')
    reviewed=[]
    for (label,ft,alg),(t,schedule) in actual.items():
        base,ex=ref[label,ft,alg]
        work=output/tag/label/ft/alg
        if schedule!=ex or t!=measured(work,alg!='simai_native'):raise ValueError('mismatched record')
        check_xml((work/'run.log').read_text(errors='replace'),label,alg,schedule)
        reviewed.append(dict(stage=tag,workload=label,failure_type=ft,algorithm=alg,
                             observed_ns=t,artifact_ns=base,delta_ns=t-base,schedule=schedule,
                             run_log_sha=sha(work/'run.log'),binary_sha=binary))
    write_csv(OUT/f'{name}.csv',reviewed)
    print(name,len(reviewed),'exact',sum(r['delta_ns']==0 for r in reviewed),
          'max delta (ns)',max(abs(r['delta_ns']) for r in reviewed),flush=True)
    return reviewed


def original(name,jobs):
    verify_source()
    output=LOGS/name
    if not output.exists():
        cmd=['bash','artifact/run.sh',name,'-j',str(jobs),'-o',str(output)]
        subprocess.run(cmd,cwd=SRC,check=True)
    return verify(name)


def variants():
    """E3 off-target control and FIFO/LIFO crossover. Keep all other inputs fixed."""
    for collective in ('ag','a2a'):
        for movement,policy in itertools.product(('rail0','rail1'),('paper','cross')):
            if movement=='rail0' and policy=='paper':continue
            for alg,conf in [('nccl','nccl'),('mccl_noreopt','mccl-no_failure'),
                             ('mccl_reopt','mccl-failure_2')]:
                yield collective,movement,policy,alg,conf


def inputs(collective,movement,policy,conf):
    wl=IN/'workloads/single_collective/16_gpus'/f'{collective}-2147483648_bytes'
    topo=(IN/'topo/single_collective/1x2x8-failure_2').read_bytes()
    if movement=='rail1':topo=shifted(topo)
    sys=(IN/'system'/f'{conf}.txt').read_bytes()
    if policy=='cross':
        a,b=(b'FIFO',b'LIFO') if conf=='nccl' else (b'LIFO',b'FIFO')
        if sys.count(b'scheduling-policy: '+a)!=1:raise ValueError('unexpected policy file')
        sys=sys.replace(b'scheduling-policy: '+a,b'scheduling-policy: '+b)
    return wl,topo,sys


def counterfactual(one,exe,allow_run):
    collective,movement,policy,alg,conf=one
    stem='_'.join((collective,movement,policy,alg))
    work=LOGS/'transfer'/stem
    wl,topo,sys=inputs(collective,movement,policy,conf)
    digest=lambda b:hashlib.sha256(b).hexdigest()
    key=dict(topo_sha=digest(topo),system_sha=digest(sys),workload_sha=sha(wl),binary_sha=exe)
    if not work.exists() and allow_run:
        (work/'csv_files').mkdir(parents=True)
        (work/'astra-sim-alibabacloud').symlink_to(BASE,target_is_directory=True)
        (work/'topo').write_bytes(topo)
        (work/'system').write_bytes(sys)
        cmd=[str(BINARY),'-t','1','-w',str(wl),'-n','topo','-c',str(IN/'config/SimAI.conf'),
             '-s','system','-r','location_'+stem]
        env=dict(os.environ,AS_LOG_LEVEL='2',AS_PXN_ENABLE='1',AS_SEND_LAT='3000',SIMAI_DUMP_DETAILED_FLOWS='0')
        env.pop('SIMAI_PROTO_AWARE',None)
        (work/'parameters.json').write_text(json.dumps(key))
        with (work/'run.log').open('wb') as f:
            rc=subprocess.run(cmd,cwd=work,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=10800)
        (work/'exit_code').write_text(str(rc.returncode))
    if (json.loads((work/'parameters.json').read_text())!=key or topo!=(work/'topo').read_bytes()
            or sys!=(work/'system').read_bytes()):raise ValueError('unverified change')
    t=measured(work,True)
    log=(work/'run.log').read_text(errors='replace')
    folder={'nccl':'nccl/','mccl_noreopt':'mccl/no_failure/','mccl_reopt':'mccl/failure_2/'}[alg]
    if not any('Found matching MSCCL XML algorithm' in l and 'inputs/msccl/'+folder in l
               for l in log.splitlines()):raise ValueError('wrong MCCL plan')
    print(stem,t,flush=True)
    return dict(collective=collective,placement=movement,variant=policy,plan=alg,
                service='FIFO' if b'scheduling-policy: FIFO' in sys else 'LIFO',
                observed_ns=t,**key,run_log_sha=sha(work/'run.log'))


def transfer(jobs,allow_run):
    from concurrent.futures import ThreadPoolExecutor
    exe=verify_source()
    verify('mccl')
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows=list(pool.map(lambda x:counterfactual(x,exe,allow_run),variants()))
    write_csv(OUT/'transfer.csv',rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('suite',nargs='+',choices=[*AUTHORS,'transfer'])
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--run',action='store_true')
    args=p.parse_args()
    for name in args.suite:
        if name=='transfer':transfer(args.jobs,args.run)
        elif args.run:original(name,args.jobs)
        else:verify(name)


if __name__=='__main__':main()
