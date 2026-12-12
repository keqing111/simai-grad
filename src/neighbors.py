"""Additional BWR and ideal progress-information controls. Independent executable."""
import argparse,subprocess
from .design import neighbors,check_limits
from .fabric import ROOT,run_suite
from .study import sha
from .evaluate import load


def weight(size,path):
    """Independent reference. Rates in Gbit/s, remaining data in B, time in ns."""
    if size<=0 or not path:raise ValueError('nonpositive size or missing path')
    prior={}
    total=0.
    largest_self=0.
    shared={}
    for rate,active in path:
        if rate<=0:raise ValueError('capacity')
        total+=8*(size+sum(active.values()))/rate
        largest_self=max(largest_self,8*size/rate)
        for flow,r in active.items():
            if r<0 or prior.setdefault(flow,r)!=r:raise ValueError('inconsistent remainder')
            shared[flow]=max(shared.get(flow,0),8*r/rate)
    return {'bwrh':largest_self+sum(shared.values()),'bwrhf':total}


def parity(raw=True):
    key=['seed','policy','case']
    a=load('primary').set_index(key).sort_index()
    b=load('neighbors').set_index(key).sort_index()
    idx=a.index.intersection(b.index)
    if len(idx)!=2*len(neighbors.seeds):raise ValueError('mismatched base comparison')
    stable=[k for k in a.columns if k!='elapsed_s' and not k.startswith('schedule_')]
    if not a.loc[idx,stable].equals(b.loc[idx,stable]):raise ValueError('new driver is inconsistent')
    if raw:
        for seed,policy,i in idx:
            for file in ('traffic.txt','flows.csv','fct.txt','pfc.txt','SimAI.conf','topo.txt'):
                x,y=[ROOT/'runs'/tag/f'v{i}-s{seed}-{policy}'/file for tag in ['primary','neighbors']]
                if sha(x)!=sha(y):raise ValueError(f'{x} and {y} differ')
    return len(idx)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--verify-only',action='store_true')
    a=cli.parse_args()
    if not a.verify_only:
        used=int(subprocess.check_output(['du','-s','-B1',str(ROOT.parent)]).split()[0])
        check_limits(neighbors,a.workers,used)
        run_suite('neighbors',neighbors.specs,neighbors.seeds,neighbors.policies,
                  a.workers,ROOT/'bin/SimAIComparison',audit=True)
    print(parity(raw=True),'unchanged base trials including raw logs')
