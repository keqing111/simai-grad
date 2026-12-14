"""Verify portable assignment receipts, static exposure caps, CPU samples and paired outcomes."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
from itertools import chain, product
import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import thread_time_ns

import numpy as np

from .lab import ROOT,render
from .place import ring_edges
from .placement_next import (OUT, ITEMS, EXTRA, REVISIT, SEEDS, EXTRA_SEEDS, REVISIT_SEEDS, METHODS,
                             PROFILES, UNEVEN, batch, decision, exposure, make, require,
                             trial)
from .study import digest, sha, write_csv

METRICS = ("avg_us","old_us","new_us","worst_us","p95_us")
SCENES = {c:SEEDS for c in PROFILES} | {c:EXTRA_SEEDS for c in UNEVEN}
SCENES['revisit'] = REVISIT_SEEDS
PAIRS = (("size_guard","size_color"),("size_guard","binary_guard"),
         ("size_color","fit_guard"),("size_guard","fit_guard"),("binary_guard","fit_guard"),
         ("size_color","safe"),("size_guard","safe"),("fit_guard","safe"),
         ("size_guard","loose"),("loose","safe"),("size_color","loose"),("fit_guard","loose"))


def read_csv(name):
    with (OUT/name).open(newline="") as f:
        return list(csv.DictReader(f))


def timing():
    rows = []
    for case in ("ordinary","scale","dense","packed"):
        for seed in SCENES[case]:
            spec = batch(case,seed)
            for method in METHODS:
                decision(spec,method)
            for repeat in range(5):
                for method in METHODS[repeat:]+METHODS[:repeat]:
                    t = thread_time_ns()
                    decision(spec,method)
                    elapsed = thread_time_ns()-t
                    rows.append(dict(case=case,seed=seed,method=method,repeat=repeat,cpu_ns=elapsed))
    write_csv(OUT/'cpu.csv',rows)


def costs():
    samples = {(c,s,m):[] for c in ("ordinary","scale","dense","packed")
               for s in SCENES[c] for m in METHODS}
    for row in read_csv("cpu.csv"):
        t = int(row["cpu_ns"])
        key = row["case"],int(row["seed"]),row["method"]
        require(t>0 and len(samples[key])==int(row["repeat"]),"invalid cost")
        samples[key].append(t)
    require(all(len(v)==5 for v in samples.values()),"incomplete timing")
    for case in dict.fromkeys(c for c,s,m in samples):
        for method in METHODS:
            yield dict(case=case,method=method,
                       median_us=median(median(samples[case,s,method]) for s in SCENES[case])/1000)


@lru_cache(None)
def protected(spec):
    return decision(spec,"size_guard")[1]


def layout(spec,method):
    groups,paths,flows = make(spec,method)
    nold = len(spec.residents)
    require(groups[:nold]==spec.residents and len(groups)==len(spec.sizes),"wrong old endpoints")
    require(all(len(g)==8 for g in groups) and
            len(set(chain.from_iterable(groups)))==8*len(groups),"bad rack assignment")
    available = set(chain.from_iterable(spec.idle))
    touched = set()
    for g in groups[nold:]:
        racks = {h//8 for h in g}
        require(len(racks)==2 and not (racks & touched) and set(g)<=available,
                "must use disjoint available pairs")
        require(sum(len(spec.idle[r]) for r in racks)==8,"must fill both racks")
        touched.update(racks)
    edges = ring_edges(groups)
    require(set(paths)==set(edges) and all(0<=k<spec.fabric.spines for k in paths.values()),
            "missing path")
    degree = Counter(a for _,a,_ in edges)
    shared = sum(x>1 for x in Counter((a,paths[j,a,b]) for j,a,b in edges).values())
    shared += sum(x>1 for x in Counter((b,paths[j,a,b]) for j,a,b in edges).values())
    if method=="size_color" and max(degree.values())<=spec.fabric.spines:
        require(shared==0,"colorable but not isolated")
    violations = -1
    if method!="size_color":
        ref = protected(spec)
        require(all(paths[e]==ref[e] for e in ring_edges(spec.residents)),"rerouted incumbent")
        limit = exposure(spec,ref)
        new = exposure(spec,paths)
        violations = sum(x>limit.get(p,0) for p,x in new.items())
        require(len(new)==shared,"incomplete exposure accounting")
        if method=="safe":
            require(not violations,"increased a protected port charge")
        if method in ("safe","loose"):
            require(sum(new.values())<=sum(limit.values()),"greedy objective worsened")
    return dict(input_sha=digest(render(spec.fabric,flows)),
                topo_sha=digest(spec.fabric.topology()),n=112*len(groups),
                bytes=14*sum(spec.sizes),cross=14*len(edges),
                cross_bytes=14*sum(spec.sizes[j] for j,a,b in edges)//8,
                peak_degree=max(degree.values()),overloaded=sum(v>spec.fabric.spines for v in degree.values()),
                shared_ports_step0=shared),violations


def parse(row,raw):
    case,seed,method = row['case'],int(row['seed']),row['method']
    spec = batch(case,seed)
    counts,violations = layout(spec,method)
    ns = tuple(map(int,row['finish_ns'].split()))
    require(len(ns)==len(spec.sizes) and min(ns)>0,"incomplete job times")
    boundary = len(spec.residents)
    counts.update(avg_us=mean(ns)/1000,old_us=mean(ns[:boundary])/1000,
                  new_us=mean(ns[boundary:])/1000,worst_us=max(ns)/1000)
    for k,v in counts.items():
        require(str(v)==row[k],f"wrong {k}")
    require(len(row['qp_sha'])==len(row['binary'])==64,"invalid receipt")
    if case in UNEVEN:
        require(int(row['control'])>=counts['cross'] if case.startswith('fast_') else
                int(row['control'])==0,"unexpected ACK count")
    if raw:
        # execute() opens its signed input manifest and verifies every output hash.
        measured = trial(case,seed,method)
        require(row=={k:str(v) for k,v in measured.items()},"raw output changed")
    return dict(**counts,p95_us=float(np.quantile(ns,.95))/1000,ns=ns,
                violations=violations,old=boundary,qp_sha=row['qp_sha'],binary=row['binary'],
                ports=row.get('port_sha'),pfc=int(row['pfc']),control=int(row.get('control',0)))


def load(raw):
    data = {}
    hashes = {}
    archived = {(int(rec['seed']),rec['method']):rec for rec in
                read_csv(ROOT/'studies/place/holdout.csv')}
    for items,path in ((ITEMS,'trials.csv'),(EXTRA,'extra.csv'),(REVISIT,'revisit.csv')):
        for key,row in zip(items,read_csv(path),strict=True):
            c,s,m = key
            require(key==(row['case'],int(row['seed']),row['method']),"mismatched grid")
            r = parse(row,raw)
            if c=="revisit" and m not in ("loose","safe"):
                prev = archived[s,m]
                require(all(prev[k]==row[k] for k in ("input_sha","finish_ns","cross_bytes","bytes")),
                        "changed reference holdout")
            if c.startswith('fast_'):
                ref = data[c[5:],s,m]
                require(all(ref[k]==r[k] for k in ('input_sha','topo_sha','ports')),
                        "priority changed path, port or workload")
            signature = (s,r["binary"],r["input_sha"],r["topo_sha"])
            require(hashes.setdefault(signature,r["qp_sha"])==r["qp_sha"],"non-repeatable replay")
            data[key] = r
    bins = {p:{r["binary"] for (c,s,m),r in data.items() if c.startswith('fast_')==p}
            for p in (False,True)}
    require(len(bins[True])==len(bins[False])==1 and bins[True]!=bins[False],"binary receipts")
    audit = dict(records=len(data),unique_signatures=len(hashes),
                 qp=sum(r['n'] for r in data.values()),cross=sum(r['cross'] for r in data.values()),
                 bytes=sum(r['bytes'] for r in data.values()),pfc=sum(r['pfc'] for r in data.values()),
                 ack_or_nack_observed_priority=sum(r['control'] for r in data.values()))
    return data,audit


def summary(data):
    for c,seeds in SCENES.items():
        for m in METHODS:
            group = [data[c,s,m] for s in seeds]
            metrics = {k:mean(r[k] for r in group) for k in (*METRICS,"shared_ports_step0","overloaded")}
            yield dict(case=c,method=m,seeds=len(seeds),**metrics,
                       cap_violations=sum(r["violations"] for r in group) if m!="size_color" else "",
                       changed_from_lock=sum(r['input_sha']!=data[c,s,'size_guard']['input_sha']
                                             for r,s in zip(group,seeds)))


@lru_cache(None)
def draws(n):
    return np.random.default_rng(87003+n).integers(n,size=(20000,n))


def compare(pairs,case,base,new):
    gains = {k:[100*(a[k]-b[k])/a[k] for a,b in pairs] for k in METRICS}
    avg = np.asarray(gains['avg_us'])
    lo,hi = np.percentile(avg[draws(len(avg))].mean(axis=1),[2.5,97.5])
    jobs = [(x,y,i<a['old']) for a,b in pairs for i,(x,y) in enumerate(zip(a['ns'],b['ns'],strict=True))]
    return dict(case=case,base=base,new=new,pairs=len(pairs),
                **{k[:-3]+"_gain":mean(v) for k,v in gains.items()},
                low=lo,high=hi,wins=int((avg>0).sum()),ties=int((avg==0).sum()),
                losses=int((avg<0).sum()),jobs=len(jobs),old_jobs=sum(z for x,y,z in jobs),
                slower=sum(y>x for x,y,z in jobs),hurt10=sum(10*y>11*x for x,y,z in jobs),
                hurt10_old=sum(z and 10*y>11*x for x,y,z in jobs),
                worst_loss_pct=max(0,max(100*(y-x)/x for x,y,z in jobs)))


def comparisons(data):
    for c,seeds in SCENES.items():
        for a,b in PAIRS:
            yield compare([(data[c,s,a],data[c,s,b]) for s in seeds],c,a,b)
    for c in ('slack','packed'):
        for m in METHODS:
            yield compare([(data[c,s,m],data["fast_"+c,s,m]) for s in EXTRA_SEEDS],c,
                          m,'priority_'+m)


def verdicts(pairs):
    table = {(r["case"],r["base"],r["new"]):r for r in pairs}
    for c in SCENES:
        s = table[c,"size_guard","safe"]
        if c=="revisit":
            continue
        regular = s['avg_gain']>=2 and s['wins']>=9
        side = s['old_gain']>=-1 and s['p95_gain']>=-1 and s['hurt10_old']<=s['old_jobs']*.02
        strong = all(table[c,b,"safe"]['avg_gain']>=-1 for b in ["fit_guard","size_color"])
        fit = [table[c,b,"fit_guard"] for b in ["size_guard","size_color","binary_guard"]]
        yield dict(case=c,safe_gain=regular,safe_side=side,safe_controls=strong,
                   safe_pass=regular and side and strong,
                   fit_pass=all(r['avg_gain']>=2 and r['wins']>=9 for r in fit))


def rounded(records):
    return [{k:round(v,6) if isinstance(v,float) else v for k,v in row.items()} for row in records]


def audit(raw=False,write=False):
    if not write:
        for line in (OUT/'SHA256SUMS').read_text().splitlines():
            h,name = line.split('  ',1)
            require(h==sha(OUT/name),'edited receipt '+name)
    data,totals = load(raw)
    pairs = list(comparisons(data))
    with TemporaryDirectory() as tmp:
        dest = OUT if write else Path(tmp)
        for name,rows in (("means.csv",summary(data)),("effects.csv",pairs),
                          ("costs.csv",costs()),("verdicts.csv",verdicts(pairs))):
            write_csv(dest/name,rounded(rows))
        (dest/'audit.json').write_text(json.dumps(totals,indent=2)+'\n')
        if not write:
            for p in dest.iterdir():
                require(p.read_bytes()==(OUT/p.name).read_bytes(),'changed '+p.name)
        else:
            files = sorted([*OUT.glob("*.csv"),OUT/'audit.json'])
            (OUT/'SHA256SUMS').write_text("".join(f"{sha(p)}  {p.name}\n" for p in files))
    print(totals)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',action='store_true')
    p.add_argument('--write',action='store_true')
    p.add_argument('--timing',action='store_true')
    opts = p.parse_args()
    if opts.timing:
        timing()
    else:
        audit(opts.raw,opts.write)
