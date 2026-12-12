"""Check that the staged ABI and INT fixes preserve non-INT flow results."""
import os, json, subprocess, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import product

root=Path(__file__).resolve().parents[1]
def check(case):
    trial,leaves,hosts,spines=case
    old=root/'runs/pilots'/trial
    settings=json.loads((old/'manifest.json').read_text())['parameters']
    work=root/'runs/stock-check'/trial
    work.mkdir(exist_ok=True,parents=True)
    for p in ['traffic.txt','topo.txt','empty.txt','SimAI.conf']:
        shutil.copyfile(old/p,work/p)
    cmd=[root/'bin/stock-seq',settings['policy'],str(leaves),str(hosts),str(spines),str(settings['seed']),'1']
    with (work/'console.log').open('wb') as f:
        subprocess.run(cmd,cwd=work,env={**os.environ,'AS_SEND_LAT':'0','AS_NVLS_ENABLE':'0'},
                       stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
    for p in ('flows.csv','fct.txt','pfc.txt'):
        if (old/p).read_bytes()!=(work/p).read_bytes():
            raise ValueError((trial,p))
    return (old/'flows.csv').read_text().count('\n')-1

if __name__=='__main__':
    cases=[(f'incast-{f}-{c}-{s}',2,16,8) for f,c,s in product([2,8,16],[1,7,8],[0,1])]
    cases.extend((f'ar-8-{a}-{p}-{s}',2,4,4) for a,p,s in product(['ring','rd','rab'],[16384,1048576],[0,1]))
    cases.extend((f'shift-71-{a}-0',2,8,4) for a in ['ark','ecmp','fixed'])
    with ThreadPoolExecutor(2) as executor:
        n=sum(executor.map(check,cases))
    print(f'{len(cases)} paired experiments / {n} flows. Identical flows, QP and PFC logs.')
