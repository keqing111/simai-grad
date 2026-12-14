"""Enumerate every quota per pair for singleton and multi-leaf cut certificates."""
import csv
from .expert_trace import OUT,ITEMS,demand,place
from .moe_next_audit import check,encode


def lower(d,pairs,cap,mask):
    n = d.hosts//8
    dleaf = d.current.reshape(n,8,-1).sum(1)
    z = d.current.sum(axis=0)
    active = {e for e,g in pairs}
    inside = {r for r in range(n) if mask>>r & 1}
    total = sum(int(z[i]-dleaf[i//8,i]) for i in range(d.hosts)
                if i not in active and i//8 in inside)
    for e,g in pairs:
        i,j = e//8,g//8
        if i not in inside and j not in inside:
            continue
        home = int(z[e]-dleaf[i,e])
        guest = int(dleaf[j,e])
        low,high = max(0,z[e]-cap),min(z[e],cap-z[g])
        total += min((max(0,home-q) if i in inside else 0)+
                     (max(0,q-guest) if j in inside else 0)
                     for q in range(low,high+1))
    return total


def verify(write=False):
    with (OUT/'policies.csv').open() as src:
        records = [r for r in csv.DictReader(src) if r['method']=='cpu']
    outputs = []
    for entry,key in zip(records,ITEMS,strict=True):
        d = demand(*key)
        check((entry['layout'],int(entry['layer']),int(entry['seed']))==key,'batch mismatch')
        pairs = place(d.history,'hot',12)
        optimum,cap,mask = (int(entry[k]) for k in ('optimum','cap','cut'))
        count = mask.bit_count()
        value = lower(d,pairs,cap,mask)
        simple = max(lower(d,pairs,cap,1<<i) for i in range(16))
        check(simple<=optimum and value>count*(optimum-1) and value<=count*optimum,'bad certificate')
        outputs.append(dict(layout=key[0],layer=key[1],seed=key[2],cut=mask,members=count,
                            singleton=simple,minimum_sum=value,optimum=optimum))
    path = OUT/'cuts.csv'
    if write:
        path.write_text(encode(outputs))
    check(path.read_text()==encode(outputs),'changed witnesses')
    print('Qwen nontrivial cuts',sum(r['singleton']<r['optimum'] for r in outputs),'of',len(outputs))


if __name__=='__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    verify(p.parse_args().write)
