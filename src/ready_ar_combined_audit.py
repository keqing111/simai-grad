"""Offline pairing and verification for the integrated holdout."""
import pandas as pd

from .ready_ar import RAW,measure
from .ready_ar_combined import SCENES,SEEDS,METHODS,SIZE,plan,costs,accept,decision
from .lab import render
from .lanecert import certify
from .recheck import require,effects
from .study import digest


def verify_combination(runs,check,raw):
    by_ref = {r['reference']:r for r in runs}
    require(len(by_ref)==len(runs),'duplicate measurement')
    verified = set()
    policies,decisions = [],[]
    for scene,(n,rate) in SCENES.items():
        for seed in SEEDS:
            actions = {}
            for method in METHODS:
                fab,flows = plan(scene,seed,method)
                stream = digest(render(fab,flows))
                ref = actions.setdefault(stream,f'{scene}-{seed}-{method}')
                r = by_ref[ref]
                require((stream,digest(fab.topology()))==(r['input_sha'],r['topology_sha']),
                        'different holdout stream')
                if ref not in verified:
                    verified.add(ref)
                    certify(flows,128,SIZE)
                    check(r,fab,flows,14)
                    require((int(r['total_bytes']),int(r['cross_bytes']))==(254*SIZE,62*SIZE),
                            'collective byte mismatch')
                    if raw:
                        extra = measure(RAW/'combined'/ref,fab,flows,seed)
                        require(dict(reference=ref,**{k:str(v) for k,v in extra.items()})==r,
                                'different integrated result')
                ts = list(map(int,r['stage_ns'].split()))
                bounds = costs(fab,flows)
                require(all(t*100>=8*b for t,b in zip(ts[2:7],bounds,strict=True)),
                        'payload bound violated')
                if method=='guarded':
                    orders,old,new = decision(fab,seed)
                    active = accept(old,new)
                    require((bounds==new if active else bounds==old) and
                            ref.endswith('-guarded')==active,'guard mismatch')
                    decisions.append(dict(scene=scene,seed=seed,active=int(active),
                                          original=' '.join(map(str,old)),rotated=' '.join(map(str,new)),
                                          gain=round(100*(1-sum(new)/sum(old)),6)))
                policies.append(dict(scene=scene,seed=seed,method=method,reference=ref,
                                     topology_sha=r['topology_sha'],qps=int(r['qps']),
                                     span_us=int(r['span_ns'])/1000,cross_us=sum(ts[2:-2])/1000,
                                     outer_us=(ts[2]+ts[-3])/1000,bound_us=round(16*sum(bounds)/1e5,6)))
    require(set(by_ref)==verified and len(policies)==240,'incomplete combined grid')
    f = pd.DataFrame(policies)
    means,comparisons = [],[]
    for scene,g in f.groupby('scene',sort=False):
        pairs = [('original','placed'),('placed','guarded'),('weighted','placed'),
                 ('weighted','weighted_rotate'),('weighted','guarded'),('original','guarded'),
                 ('weighted_rotate','guarded'),('avoid_rotate','guarded')]
        comparisons.extend(effects(g,scene,pairs,('span_us','cross_us','qps','bound_us'),
                                   ['topology_sha']))
        for m,h in g.groupby('method',sort=False):
            means.append(dict(scene=scene,method=m,pairs=len(h),
                              **{k:round(h[k].mean(),6)
                                 for k in ('span_us','cross_us','outer_us','qps','bound_us')}))
    return {'holdout_policies.csv':policies,'holdout_decisions.csv':decisions,
            'holdout_effects.csv':comparisons,'holdout_means.csv':means}
