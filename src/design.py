"""Predefined SimAI study cells. Running one group never changes another group's data."""
from __future__ import annotations
import argparse
from dataclasses import dataclass,replace
from pathlib import Path
import subprocess
from .fabric import Spec, run_suite, ROOT, BIN

# Includes all sibling projects and their logs in the graduation design folder.
PROJECT_QUOTA_BYTES=40_000_000_000


def project_folder(root):
    """Both tools.reproduce profiles use the enclosing workspace's disk budget."""
    root=Path(root).resolve()
    if (root.parts[-3:] in {('runs','replica','full'),('runs','replica','pilots')}
        and (root/'bin').is_symlink() and (root/'bin').resolve()==root.parents[2]/'bin'):
        root=root.parents[2]
    return root.parent


def project_usage(root=ROOT):
    return int(subprocess.check_output(['du','-s','-B1',str(project_folder(root))]).split()[0])


@dataclass(frozen=True)
class Group:
    specs:tuple[Spec,...]
    seeds:tuple[int,...]
    policies:tuple[str,...]
    audit:bool=True


def group(specs,seeds,policies,audit=True):
    if isinstance(policies,str):policies=policies.split()
    return Group(tuple(specs),tuple(seeds),tuple(policies),audit)


def series(first,n):
    return tuple(range(first,first+n))


dev=[Spec(choices=4),Spec(load=.45,shape='hot',choices=4),
     Spec(load=.9,choices=4),Spec(load=.6,shape='burst',choices=4,burst=32),
     Spec(hosts=16,qps=25,choices=4)]
devseeds=(91,92,93)
dev_a='ecmp ark ark_rand ark_global ff src dst p2c count cap work jsq+ecmp jsq+ark_rand jsq+count jsq+cap joincap+cap joint+count joint+cap joint+work'
dev_b='rescap reswork social socialcap rack+count rack+cap joint+rescap joint+reswork joint+social joint+socialcap jsq+rescap rack+rescap'

core=Spec(hosts=64,n=1536,scale=128,choices=4,load=.65)
fixed='ecmp ark ark_rand ff src dst p2c count work cap reswork rescap social'
flex='jsq+ecmp jsq+ark_rand jsq+count jsq+rescap jsq+social rack+count rack+rescap rack+social joint+count joint+cap joint+rescap joint+self joint+repeat joint+socialcap joint+social'
basic='ecmp ark_rand count rescap rack+social joint+count joint+social'
compact='ecmp ark_rand count rescap rack+social joint+social'
more='jsq+rescap rack+rescap rack+social joint+count joint+rescap joint+social'
sweep=replace(core,n=1024)
strong=replace(core,n=1000,scale=1)
budget=replace(sweep,scale=256)
plan={
    'discover':group(dev,devseeds,dev_a),
    'refine':group(dev,devseeds,dev_b),
    'primary':group([core],series(3101,12),fixed+' '+flex),
    # Held-out 2x3. Every score counts the same four resources, even for one candidate.
    'factorial':group([replace(sweep,choices=k) for k in (1,4)],series(5501,12),
                      'rack+self joint+self rack+socialcap joint+socialcap rack+social joint+social'),
    'load':group([replace(sweep,load=r) for r in (.10,.35,.50,.80,.95,1.10)],
                 series(3201,8),basic),
    'shape':group([replace(sweep,shape='hot',load=r) for r in (.25,.35,.45,.65)]+
                  [replace(sweep,shape='burst',burst=b) for b in (8,32,64)],
                  series(3301,8),basic+' jsq+rescap joint+rescap'),
    'choices':group([replace(sweep,choices=k) for k in (1,2,4,8)],
                    series(3401,8),more),
    'fabric':group([replace(sweep,slow=True), replace(sweep,per_leaf=16,spines=8),
                    replace(sweep,spines=8),replace(sweep,spines=2),
                    replace(sweep,latency_ns=2000),replace(sweep,edge=400,trunk=400),
                    replace(sweep,mtu=4096),replace(sweep,cc=3),replace(sweep,cc=8)],
                   series(3501,5),compact),
    'timing':group([replace(sweep,control_ns=d,lag_ns=lag,service_ns=svc)
                    for d,lag,svc in [(0,0,0),(5000,5000,0),(20000,20000,0),
                                      (0,100000,0),(0,500000,0),(5000,5000,5000),
                                      (10000,10000,10000),(50000,50000,25000),
                                      (100000,100000,100000)]],
                   series(3601,6),'count rescap rack+social joint+social'),
    'scale':group([replace(budget,hosts=h,n=max(2048,8*h)) for h in (16,64,128,256,512,1024)],
                  series(3701,6),basic),
    'scale2k':group([replace(budget,hosts=2048,per_leaf=16,spines=8,n=16384)],
                    series(3801,5),compact),
    'unscaled16':group([replace(strong,hosts=16,qps=25,load=0)],
                       (20261212,*series(3901,5)),'ecmp ark count rescap rack+social joint+social',False),
    'unscaled64':group([strong],series(4001,6),basic,False),
    # Secondary stress test. Chosen after the primary design to independently
    # check byte scaling on the largest topology with the same leaf degree.
    'largefull':group([replace(strong,hosts=1024)],series(5301,3),
                      'ark_rand rescap rack+social joint+social',False),
}

# Pair the original-byte runs with a compressed version of exactly the same inputs.
# Keep the observer disabled on both sides, with equal policy support and order.
fidelity_pairs={'unscaled16':'match16','unscaled64':'match64','largefull':'match1024'}
for full,small in fidelity_pairs.items():
    control=plan[full]
    plan[small]=replace(control,specs=(replace(control.specs[0],scale=128),))

# Matched follow-up comparisons. Two original methods are repeated to test
# equivalence of the separate executable. These are not new random samples.
neighbors=group(plan['primary'].specs,plan['primary'].seeds,
                'rescap joint+social bwrh bwrhf joint+bwrh joint+bwrhf '
                'rescap_ack joint+social_ack bwrh_ack bwrhf_ack joint+bwrh_ack joint+bwrhf_ack')

# The primary data motivated a separate, held-out test of a relative delay cost.
fair=group([sweep,replace(sweep,load=.90)],series(5401,10),
           'count rescap social fair rack+social rack+fair joint+social joint+fair')

# ARK Algorithm 1 lines 14-29. Two interpretations and an active-set control.
# The unscaled run borrows its unchanged controls from unscaled16.
releases={
    'release16':replace(plan['match16'],policies=('ecmp','ark','ark_literal','ark_live')),
    'releasefull':replace(plan['unscaled16'],seeds=(20261212,),policies=('ark_literal','ark_live')),
}


def check_limits(g,workers,bytes_used):
    # Allow 4 KiB per request + 128 KiB metadata per cell, well above observed traces.
    reserve=sum(4096*s.n+131072 for s in g.specs)*len(g.seeds)*len(g.policies)
    if reserve+bytes_used>PROJECT_QUOTA_BYTES:
        raise ValueError('insufficient project quota for this group')
    h=max(x.hosts for x in g.specs)
    if workers<1 or workers>(2 if h>1024 else 7 if h>512 else 14 if h>256 else 16):
        raise ValueError('worker bound for the local RAM budget')


def run(tag,workers,binary=BIN):
    g=plan[tag]
    b=project_usage()
    check_limits(g,workers,b)
    print('project bytes',b,'group',tag,'trials',len(g.seeds)*len(g.specs)*len(g.policies),flush=True)
    run_suite(tag,g.specs,g.seeds,g.policies,workers,binary.resolve(),g.audit)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+',choices=sorted(plan))
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--binary',type=Path,default=BIN)
    p.add_argument('--describe',action='store_true')
    args=p.parse_args()
    for tag in args.tags:
        if args.describe:
            g=plan[tag]
            print(tag,'cells',len(g.specs)*len(g.seeds)*len(g.policies),
                  'requests',sum(x.n for x in g.specs)*len(g.seeds)*len(g.policies))
        else:run(tag,args.workers,args.binary)
