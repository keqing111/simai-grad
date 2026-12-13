"""Post-hoc timing decomposition for the 12 held-out all-slow layouts."""
from collections import Counter
import argparse
import pandas as pd

from .diagnostics import read
from .hetero import audit_rows
from .lab import render
from .shards import BASE, OUT, SIZE, choose, net_for, compile_orders, certify
from .shards_holdout import checked
from .study import digest, sha, verify_fct, write_csv

ROUNDS = OUT / 'shards_holdout_rounds.csv'
METHODS = ('best', 'unit', 'eight', 'auto')


def peaks(fab, orders):
    """Count directed mixed pairs before packet rounding, without consulting FCT."""
    slow = dict(fab.slow_links)
    if (set(slow)!=set(range(fab.leaves)) or fab.spines!=4 or len(orders)!=fab.per_leaf
            or any(sorted(row)!=list(range(fab.leaves)) for row in orders)):
        raise ValueError('requires all racks degraded with valid permutations')
    for bit in range(fab.leaves.bit_length()-1):
        affected, port = Counter(), Counter()
        for lane in orders:
            for i, src in enumerate(lane):
                dst = lane[i ^ (1<<bit)]
                a,b = slow[src],slow[dst]
                affected[src] += int(a!=b)
                # Units of one sixth of this round's single-lane message.
                for p in range(fab.spines):
                    if p!=a and p!=b:
                        port[src,p] += 3 if a!=b else 2
        yield sum(affected.values()), max(affected.values()), max(port.values())


def geometry(record):
    fab = net_for(128, 8, 128, record.seed)
    orders, _ = choose(fab, record.seed, record.mapping)
    pressure = [(0,0,0)]*3 + list(peaks(fab, orders))
    cost = sum(peak/(600*(1<<i)) for i,(_,_,peak) in enumerate(pressure[3:]))
    if round(cost,13)!=record.cost:
        raise ValueError('link load disagrees with the planner')
    return fab, orders, pressure


def collect(record):
    fab, orders, pressure = geometry(record)
    work = BASE / f'l128-w8-c128-s{record.seed}-{record.mapping}'
    flows = compile_orders(fab, SIZE, orders)
    certify(flows, fab, SIZE)
    if digest(render(fab,flows))!=record.input_sha or sha(work/'fct.txt')!=record.fct_sha:
        raise ValueError('different packet plan or completion log')
    rows = read(work)
    verify_fct(work,rows)
    steps = audit_rows(fab,flows,rows)
    for i,(mixed, maximum, peak) in enumerate(pressure):
        a,b = steps[i], steps[-1-i]
        yield dict(seed=record.seed, mapping=record.mapping, step=i,
                   bytes_per_sender=SIZE>>(i+1), mixed=mixed, max_mixed=maximum,
                   peak_sixths=peak, reduce_ns=a['span_ns'], gather_ns=b['span_ns'],
                   qps=a['qps']+b['qps'])


def verify(d, rounds):
    key = ['seed','mapping','step']
    if rounds.isna().any().any() or rounds.duplicated(key).any() or len(rounds)!=10*len(d):
        raise ValueError('missing or repeated stages')
    index = rounds.set_index(key).sort_index()
    if not (rounds[['reduce_ns','gather_ns','qps']]>0).all().all():
        raise ValueError('nonpositive clock or QP count')
    for row in d.itertuples():
        info = index.loc[row.seed, row.mapping, :]
        _, _, pressure = geometry(row)
        if (list(info.index)!=list(range(10))
                or info.bytes_per_sender.tolist()!=[SIZE>>(i+1) for i in range(10)]
                or info[['mixed','max_mixed','peak_sixths']].to_records(index=False).tolist()!=pressure
                or info.qps.sum()!=row.qps
                or info.reduce_ns.sum()+info.gather_ns.sum()!=round(1000*row.span_us)):
            raise ValueError('stage totals or bottleneck mismatch')
    if not rounds.groupby(['seed','step'])[['mixed','qps']].nunique().eq(1).all().all():
        raise ValueError('within-class invariants violated')


def load(raw=False, write=False):
    d,effects = checked()
    full = d[(d['count']==128) & d.mapping.isin(METHODS)]
    if raw:
        data = pd.DataFrame([r for row in full.itertuples() for r in collect(row)])
        verify(full,data)
        if write:
            write_csv(ROUNDS,data.to_dict('records'))
        pd.testing.assert_frame_equal(data,pd.read_csv(ROUNDS),check_exact=True)
    else:
        if write:
            raise ValueError('only publish after raw checks')
        data = pd.read_csv(ROUNDS)
        verify(full,data)
    return d, effects, data


def mean_rows(rounds):
    """Paired contributions sum to the measured time difference, including leaf-local rounds."""
    t = rounds.assign(span_us=(rounds.reduce_ns+rounds.gather_ns)/1000)
    return t.groupby(['step','mapping'])[['max_mixed','peak_sixths','span_us']].mean().unstack('mapping')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', action='store_true')
    p.add_argument('--write', action='store_true')
    a=p.parse_args()
    _,_,t=load(a.raw,a.write)
    print(mean_rows(t).round(3).to_string())
