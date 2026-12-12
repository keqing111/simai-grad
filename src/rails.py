"""Move one failure, then transform an existing MCCL plan without changing the network."""
import argparse
import os
from itertools import product
from pathlib import Path
import subprocess
import time

import pandas as pd
from .mccl import LOGS,IN,BINARY,OUT,inputs,measured,verify_source
from .study import sha,write_csv

OPS=('ag','a2a')
OLD={'mccl_noreopt':'healthy','mccl_reopt':'stale'}
XML={'healthy':('1x2x8_MCCL_AG.xml','MCCL_1x2x8.xml'),
     'stale':('1x2x8_MCCL_AG_Fail2.xml','MCCL_1x2x8_Fail2.xml')}


def replace_link(data,k):
    if not 1<=k<=7:raise ValueError('rail index')
    old=b'0 18 50Gbps 0.0005ms 0'
    new=f'{k} {18+k} 400Gbps 0.0005ms 0'.encode()
    if (data.splitlines().count(old)!=1 or data.splitlines().count(new)!=1
        or data.count(b' 50Gbps ')!=1):raise ValueError('unexpected topology')
    return data.replace(old,old.replace(b'50G',b'400G')).replace(new,new.replace(b'400G',b'50G'))


def design():
    return (list(product(OPS,[1],['remap'],['LIFO','FIFO']))+
            list(product(OPS,range(2,8),['healthy','stale','remap'],['LIFO'])))


def run(trial,binary,allow):
    from .rail_xml import remap,describe
    o,k,method,service=trial
    role='healthy' if method=='healthy' else 'stale'
    tag='no_failure' if role=='healthy' else 'failure_2'
    stem=f'{o}_rail{k}_{method}_{service}'
    work=LOGS/'rails'/stem
    wl,original,config=inputs(o,'rail0','paper' if service=='LIFO' else 'cross','mccl-'+tag)
    relative=Path('astra-sim-alibabacloud/inputs/msccl/mccl')/tag/'priority-9'
    topo=replace_link(original,k)
    files={Path('topo'):topo,Path('system'):config}
    for name in XML[role]:
        src=(IN/'msccl/mccl'/tag/'priority-9'/name).read_bytes()
        xml=remap(src,k) if method=='remap' else src
        files[relative/name]=xml
    selected=relative/XML[role][OPS.index(o)]
    blocks=-1 if role=='healthy' else describe(files[selected])[k]
    if method=='remap' and blocks!=1:raise ValueError('fault did not move in XML')
    if method=='stale' and blocks!=(8 if o=='ag' else 9):raise ValueError('unexpected stale plan')
    if not work.exists() and allow:
        (work/'csv_files').mkdir(parents=True)
        (work/relative).mkdir(parents=True)
        for path,data in files.items():(work/path).write_bytes(data)
        command=[str(BINARY),'-t','1','-w',str(wl),'-n','topo','-c',str(IN/'config/SimAI.conf'),
                 '-s','system','-r','renamed_'+stem]
        env=dict(os.environ,AS_LOG_LEVEL='2',AS_PXN_ENABLE='1',AS_SEND_LAT='3000',SIMAI_DUMP_DETAILED_FLOWS='0')
        env.pop('SIMAI_PROTO_AWARE',None)
        env.pop('AS_PROTO_AWARE',None)
        with (work/'run.log').open('wb') as f:
            res=subprocess.run(command,cwd=work,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=5400)
        (work/'exit_code').write_text(str(res.returncode))
    if any((work/key).read_bytes()!=val for key,val in files.items()):raise ValueError('isolated inputs changed')
    t=measured(work,True)
    log=(work/'run.log').read_text(errors='replace')
    matches=[line for line in log.splitlines() if 'Found matching MSCCL XML algorithm' in line]
    if not matches or any(not line.strip().endswith(str(selected)) for line in matches):
        raise ValueError('wrong XML')
    print(stem,t,flush=True)
    return dict(collective=o,rail=k,plan=method,service=service,observed_ns=t,slow_gpu_send_blocks=blocks,
                workload_sha=sha(wl),topo_sha=sha(work/'topo'),system_sha=sha(work/'system'),
                xml_sha=sha(work/selected),run_log_sha=sha(work/'run.log'),binary_sha=binary)


def analyze(more,tr,original):
    keys=['collective','rail','plan','service']
    if len(more)!=40 or set(more[keys].itertuples(index=False,name=None))!=set(design()):
        raise ValueError('incomplete renaming cases')
    old=tr[(tr.placement=='rail1')&(tr.plan.isin(OLD))].copy()
    old['rail']=1
    old['plan']=old.plan.map(OLD)
    anchored=original[(original.failure_type=='failure_2')&(original.algorithm=='mccl_reopt')].copy()
    if len(anchored)!=2 or len(old)!=8:raise ValueError('missing MCCL original')
    anchored['op']=anchored.workload.str.split('-').str[0]
    if set(anchored.op)!=set(OPS):raise ValueError('missing AG/A2A')
    anchor=anchored.set_index('op').observed_ns.to_dict()
    d=pd.concat([old,more],ignore_index=True)
    if (d.groupby('rail').topo_sha.nunique().max()!=1 or d.topo_sha.nunique()!=7
        or d.groupby('collective').workload_sha.nunique().max()!=1
        or len(set(d.binary_sha)|set(anchored.binary_sha))!=1
        or (d.observed_ns<=0).any() or d.observed_ns.isna().any()
        or d[d.plan!='healthy'].groupby('service').system_sha.nunique().max()!=1
        or d[d.plan=='healthy'].groupby('service').system_sha.nunique().max()!=1):
        raise ValueError('mismatched input or setup')
    groups=[]
    for (op,k,mode),g in d.groupby(['collective','rail','service']):
        t=g.set_index('plan').observed_ns.to_dict()
        if len(g)!=3 or set(t)!={'remap','healthy','stale'}:raise ValueError('unpaired rail')
        groups.append(dict(collective=op,rail=k,service=mode,healthy_ns=t['healthy'],stale_ns=t['stale'],
                           remapped_ns=t['remap'],gain_over_stale_pct=100*(1-t['remap']/t['stale']),
                           gain_over_healthy_pct=100*(1-t['remap']/t['healthy']),
                           ratio_to_native_location=t['remap']/anchor[op]))
    if len(groups)!=16:raise ValueError('missing pairs')
    return pd.DataFrame(groups)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true')
    p.add_argument('--raw',action='store_true')
    p.add_argument('--write',action='store_true')
    p.add_argument('--min-free-mib',type=int,default=0)
    a=p.parse_args()
    where=OUT/'rails.csv'
    if a.run or a.raw:
        binary=verify_source()
        rows=[]
        for trial in design():
            if a.run and a.min_free_mib:
                while True:
                    free=int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemAvailable:')))
                    if free>=1024*a.min_free_mib:break
                    time.sleep(40)
            rows.append(run(trial,binary,a.run))
            if a.run:write_csv(where,rows)
        pd.testing.assert_frame_equal(pd.read_csv(where),pd.DataFrame(rows))
    d=analyze(pd.read_csv(where),pd.read_csv(OUT/'transfer.csv'),pd.read_csv(OUT/'mccl.csv'))
    file=OUT/'rail_pairs.csv'
    if a.write:write_csv(file,d.to_dict('records'))
    pd.testing.assert_frame_equal(d,pd.read_csv(file),rtol=1e-12,atol=1e-12)
    print(d.round(6).to_string(index=False))


if __name__=='__main__':main()
