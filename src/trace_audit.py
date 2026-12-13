"""Rebuild public trace inputs and check prefix lengths by scanning history backwards."""
from collections import Counter
from dataclasses import replace
from .evaluate import load
from .fabric import demands, rng
from .lab import render
from .real import traces, window, replay, records
from .study import digest


def recent_blocks(history, owners, limit):
    """The first distinct blocks seen in reverse order are the LRU survivors."""
    if len(history)!=len(owners) or limit<=0:
        raise ValueError('invalid warmup')
    survivors={}
    for (_,length,keys),owner in zip(reversed(history),reversed(owners)):
        keep=survivors.setdefault(int(owner),set())
        for key in reversed(keys[:length//512]):
            if len(keep)==limit:
                break
            keep.add(key)
    return survivors


def prefix_counts(spec, seed, trace, flows):
    if len(flows)!=spec.n:
        raise ValueError('incomplete cache window')
    first=spec.hosts//2
    owners=rng(seed,101).integers(first, size=spec.offset)
    cached=recent_blocks(trace[:spec.offset],owners,spec.cache_blocks)
    sizes=Counter()
    unit=131072//spec.scale
    for f,(_,tokens,keys) in zip(flows, trace[spec.offset:spec.offset+spec.n],strict=True):
        original=tokens*unit
        costs=set()
        if len({a.dst for a in f.offers})!=spec.choices or len(f.offers)!=spec.choices:
            raise ValueError('wrong candidate set')
        for offer in f.offers:
            present=cached.get(offer.dst-first,set())
            prefix=0
            for j,key in enumerate(keys):
                if (j+1)*512>=tokens or key not in present:
                    break
                prefix+=512
            if offer.size!=(tokens-prefix)*unit:
                raise ValueError('incorrect candidate payload')
            costs.add(offer.size)
        sizes['different' if len(costs)>1 else 'no_hit' if original in costs else 'shared_hit']+=1
        sizes['min_tied']+=int(sum(a.size==min(costs) for a in f.offers)>1)
        sizes['uncached_bytes']+=original
        sizes['min_bytes']+=min(costs)
    return sizes


def check_inputs(tag):
    group=traces[tag]
    df=load(tag)
    totals=[]
    for i,spec in enumerate(group.specs):
        counts=Counter()
        for seed in group.seeds:
            block=df[(df['case']==i)&(df.seed==seed)]
            if tag=='mixedcache':
                trace=records(spec.shape)
                flows,_=replay(spec,seed,trace)
                c=prefix_counts(spec,seed,trace,flows)
                for k in ('uncached_bytes','min_bytes','differing'):
                    if not block[k].eq(c['different' if k=='differing' else k]).all():
                        raise ValueError('prefix total mismatch')
                if not block['bytes'].between(c['min_bytes'],c['uncached_bytes']).all():
                    raise ValueError('payload outside cache bounds')
                counts.update(c)
            else:
                current=spec
                if tag=='natural':
                    start=window(spec,seed)
                    if not block.window_start.eq(start).all():
                        raise ValueError('trace offset mismatch')
                    current=replace(spec,offset=start)
                flows=demands(current,seed)
            if not block.input_sha.eq(digest(render(spec.fabric(),flows))).all():
                raise ValueError('trace reconstruction mismatch')
        totals.append(counts)
        print(tag,i,len(group.seeds),'verified inputs',dict(counts),flush=True)
    return totals


if __name__=='__main__':
    for name in traces:
        check_inputs(name)
