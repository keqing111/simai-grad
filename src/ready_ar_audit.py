"""Reconstruct static plans, verify the weighted rotation lemma and recompute paired outcomes."""
import argparse
import csv
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd

from .lab import render
from .lanecert import certify
from .portfolios import conflicts, layouts, rotate, wire_cost
from .ready_ar import (RAW,OUT,CONDITIONS,MIB,cal_grid,calibration,probe,fit,profile,conditions,
                       mapping,assemble,measure)
from .ready_ar_combined_audit import verify_combination
from .ready_ar_figure import draw
from .recheck import require,effects
from .study import digest,sha,write_csv


def records(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def identity(r,fab,flows):
    require(r['topology_sha']==digest(fab.topology()),'different topology')
    require(r['input_sha']==digest(render(fab,flows)),'different stream')


def check(r,fab,flows,nsteps):
    for field in ('binary','input_sha','topology_sha','fct_sha'):
        require(re.fullmatch('[0-9a-f]{64}',r[field]),'invalid receipt')
    n = len(flows)
    cross = [f for f in flows if f.src//4!=f.dst//4]
    require((n,len(cross),sum(f.size for f in flows),sum(f.size for f in cross))==
            tuple(int(r[k]) for k in ('qps','checked','total_bytes','cross_bytes')),'wrong counts')
    ts = list(map(int,r['stage_ns'].split()))
    require(len(ts)==nsteps and min(ts)>0 and sum(ts)==int(r['span_ns']),'wrong stage sum')
    require(int(r['pfc'])>=0,'wrong PFC count')
    # The raw checker additionally replays every original file's hashes and per-packet route audit.
    return ts


def probe_check(rows,raw):
    require(len(rows)==len(cal_grid()),'missing calibration')
    for job,r in zip(cal_grid(),rows,strict=True):
        require(tuple(str(k) for k in job)==tuple(r[k] for k in ('size','rate','kind','weight')),
                'probe order')
        fab,flows = probe(*job)
        check(r,fab,flows,1)
        identity(r,fab,flows)
        require(int(r['total_bytes'])==8*job[0],'probe bytes')
        if raw:
            require({k:str(v) for k,v in calibration(*job).items()}==r,'raw probe mismatch')
    fitted = fit(rows)
    require(fitted==profile(),'stale profile')
    return fitted


def rotation_test(fab,base):
    """A stage strictly improves iff every leaf has a non-opposite lane."""
    orders = rotate(fab,base)
    slow = dict(fab.slow_links)
    for order in orders:
        require([slow.get(x) for x in order]==[slow.get(x) for x in base],'labels changed')
    before = conflicts(fab,base)
    peak = []
    for i in range(len(before)):
        count = [0]*fab.leaves
        for order in orders:
            for j,x in enumerate(order):
                y = order[j^(1<<i)]
                count[x] += int(x in slow and y in slow and slow[x]!=slow[y])
        require(sum(count)==8*before[i],'conflicting pairs changed')
        peak.append(max(count))
    prediction = sum(int(b>0 and p<4) for b,p in zip(before,peak,strict=True))
    ref,alt = [wire_cost(fab,o,'dense') for o in ([base]*4,orders)]
    require(alt<=ref and (alt<ref)==bool(prediction),'weighted rotation lemma failed')
    return dict(bad_rounds=sum(b>0 for b in before),improved_rounds=prediction,
                peak_counts=' '.join(map(str,peak)),wire_gain=round(100*(1-alt/ref),6))


def full_check(cal,rows,raw=False):
    seen = set()
    policy,lemma = [],[]
    raw_by_ref = {r['reference']:r for r in rows}
    require(len(raw_by_ref)==len(rows),'duplicate measurement')
    for scene,seeds,methods in conditions():
        n,count,rate,size = CONDITIONS[scene]
        for seed in seeds:
            aliases = {}
            for method in methods:
                fab,b,orders,rule = mapping(scene,seed,method)
                if method=='order':
                    base = layouts(fab,seed)['best']
                    require(orders==[base]*4,'incorrect common order')
                    lemma.append(dict(scene=scene,seed=seed,**rotation_test(fab,base)))
                flows = assemble(fab,b,orders,rule,cal)
                stream = digest(render(fab,flows))
                ref = aliases.setdefault(stream,f'{scene}-{seed}-{method}')
                r = raw_by_ref[ref]
                require(r['topology_sha']==digest(fab.topology()) and r['input_sha']==stream,
                        'grid or input mismatch')
                if ref not in seen:
                    certify(flows,n,b)
                    seen.add(ref)
                    ts = check(r,fab,flows,2*(n.bit_length()-1))
                    require(int(r['total_bytes'])==2*(n-1)*size*MIB and
                            int(r['cross_bytes'])==2*(n//4-1)*size*MIB,'collective byte mismatch')
                    if raw:
                        extra = measure(RAW/'ar'/ref,fab,flows,seed)
                        require(dict(reference=ref,**{k:str(v) for k,v in extra.items()})==r,
                                'raw collective mismatch')
                ts = list(map(int,r['stage_ns'].split()))
                require(rule in ('binary_choice','avoid') or len(flows)==4*n+8*n*(n.bit_length()-3),
                        'dense path count changed')
                policy.append(dict(scene=scene,seed=seed,method=method,reference=ref,
                                   topology_sha=r['topology_sha'],span_us=int(r['span_ns'])/1000,
                                   local_us=(sum(ts[:2])+sum(ts[-2:]))/1000,
                                   cross_us=sum(ts[2:-2])/1000,outer_us=(ts[2]+ts[-3])/1000,
                                   qps=int(r['qps']),bytes=int(r['total_bytes'])))
    require(seen==set(raw_by_ref) and len(policy)==440,'unexpected run')
    f = pd.DataFrame(policy)
    require((f.groupby(['scene','seed']).local_us.nunique()==1).all(),'unequal local stages')
    evidence = pd.DataFrame(lemma)
    obs = f[f.method=='rotate'].merge(evidence,on=['scene','seed'],validate='one_to_one')
    require(((obs.improved_rounds>0)==obs.reference.str.endswith('-rotate')).all(),
            'logical and simulated actions diverged')
    return policy,lemma


def analyses(rows):
    stats,means = [],[]
    for scene,g in pd.DataFrame(rows).groupby('scene',sort=False):
        pairs = [('load','order'),('local','joint'),('load','local'),('order','joint'),('load','joint')]
        if 'rotate' in g.method.values:
            pairs += [('order','rotate'),('avoid','rotate_avoid'),('nearest','order'),
                      ('order','binary_choice'),('binary_choice','joint'),('avoid','joint'),
                      ('rotate_avoid','joint'),('rotate','joint'),('nearest','joint')]
        stats.extend(effects(g,scene,pairs,('span_us','cross_us','outer_us','qps'),['topology_sha','bytes']))
        for m,h in g.groupby('method',sort=False):
            means.append(dict(scene=scene,method=m,pairs=len(h),
                              **{k:round(h[k].mean(),6)
                                 for k in ('span_us','local_us','cross_us','outer_us','qps')}))
    return stats,means


def verify(write=False,raw=False,primary=False):
    probes,runs = [records(OUT/name) for name in ('probe.csv','runs.csv')]
    require(len({r['binary'] for r in probes+runs})==1,'inconsistent simulation backend')
    fitted = probe_check(probes,raw)
    choices = [dict(size=b,rate=r,kind=k,**v) for (b,r,k),v in fitted.items()]
    policies,lemma = full_check(fitted,runs,raw)
    stats,means = analyses(policies)
    tables = {'choices.csv':choices,'policies.csv':policies,'weighted.csv':lemma,
              'effects.csv':stats,'means.csv':means}
    if primary:
        require(not write,'only the complete series is publishable')
        print('Primary trials verified',len(runs),len(probes))
        return
    combo = records(OUT/'combined.csv')
    require({r['binary'] for r in combo}=={runs[0]['binary']},'different holdout build')
    tables.update(verify_combination(combo,check,raw))
    figure = draw(tables['holdout_effects.csv'])
    if write:
        (OUT/'holdout.svg').write_text(figure)
    require((OUT/'holdout.svg').read_text()==figure,'figure mismatch')
    with TemporaryDirectory() as tmp:
        for name,data in tables.items():
            path = OUT/name
            if write:
                write_csv(path,data)
            else:
                checkfile = Path(tmp)/name
                write_csv(checkfile,data)
                require(path.read_bytes()==checkfile.read_bytes(),'stale '+name)
        checksum = ''.join(f'{sha(OUT/name)}  {name}\n' for name in ('probe.csv','runs.csv','combined.csv','holdout.svg',*tables))
        if write:
            (OUT/'SHA256SUMS').write_text(checksum)
        require((OUT/'SHA256SUMS').read_text()==checksum,'bad hash')
    print('AllReduce',len(probes),'probes,',len(runs)+len(combo),'trials,',len(policies)+240,'decisions,',
          len(lemma),'weighted rotation checks,',sum(int(r['qps']) for r in probes+runs+combo),'QPs')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--primary',action='store_true')
    p.add_argument('--write',action='store_true')
    p.add_argument('--raw',action='store_true')
    verify(**vars(p.parse_args()))
