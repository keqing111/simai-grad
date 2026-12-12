"""Build the offline AllReduce inspector from an audited CSV and actual QP traces."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from math import isclose

import pandas as pd

from .diagnostics import read
from .hetero import audit_rows
from .lab import ROOT, render
from .lanecert import certify
from .layout_audit import keys, verify, contrast, check_cache, compare_raw
from .portfolios import BASE, OUT, cases, layouts, schedule, topology
from .study import digest, sha, verify_fct

RACKS = '0123456789ABCDEFGHIJKLMNOPQRSTUV'  # 32 physical leaf identifiers.
METHODS = ('plain', 'group', 'kitor', 'sample', 'random', 'best', 'lane_only', 'auto')
COUNTS = (4, 16, 24, 32)
RULE = 'fast_dense'


def complete(table, preview):
    """Use one CSV snapshot. Each included seed must cover all four strata and both rules."""
    tasks = set(cases('confirm'))
    actual = set(table[keys].itertuples(index=False, name=None))
    if len(table) != len(actual) or not actual <= tasks:
        raise ValueError('unknown or duplicate layout case')
    if not preview and actual != tasks:
        raise ValueError('confirmation matrix unfinished, use --preview for complete seeds only')
    missing = {row[4] for row in tasks - actual}
    subset = table.loc[~table.seed.isin(missing)].copy()
    if subset.empty:
        raise ValueError('no complete seed')
    return subset


def comparison(g, a, b):
    out = contrast(g, a, b, RULE, RULE)
    return {k:out[k] for k in ('n', 'changed', 'wins', 'ties', 'losses', 'gain', 'lo', 'hi')}


def mixed(net, encoded):
    """Each logical lane counts once even if its message was divided into several QPs."""
    slow = dict(net.slow_links)
    counts = [0]*net.leaves
    for src, remote in enumerate(encoded):
        a, b = src//4, RACKS.index(remote)
        if a in slow and b in slow and slow[a] != slow[b]:
            counts[a] += 1
    return counts


def measure(net, flows, rows, meta):
    stages = audit_rows(net, flows, rows)
    if net.hosts != 128 or len(stages) != 14:
        raise ValueError('unexpected rack or step count')
    # Encode only the reduce-scatter half. Confirm the gather exchanges have the same peers.
    partners = [[None]*128 for _ in range(14)]
    last = [0]*14
    for r in rows:
        t, u, v = r['step'], r['src'], r['dst']
        if r['finish_ns'] == stages[t]['end_ns']:
            last[t] |= 1 << (u//4)
        if 2 <= t <= 11:
            if u%4 != v%4 or u//4==v//4 or partners[t][u] not in (None, v):
                raise ValueError('invalid remote peer')
            partners[t][u] = v
    if partners[2:7] != partners[11:6:-1] or any(not x for x in last):
        raise ValueError('gather or completion inconsistency')
    peers = [''.join(RACKS[v//4] for v in layer) for layer in partners[2:7]]
    counts = [mixed(net, p) for p in peers]
    compare_raw(meta, dict(peak_mixed=max(counts[0]),
                           conflicts=sum(map(sum,counts))/8,
                           bad_stages=sum(any(x) for x in counts),
                           exposed_bytes=2*sum(stages[t+2]['cross_bytes']
                                               for t,x in enumerate(counts) if any(x))))
    return dict(t=[s['span_ns'] for s in stages], q=[s['qps'] for s in stages],
                p=peers, last=last)


def extract(ref, net):
    n,size,count,rate,seed,mapping,rule,service = (ref[k] for k in keys)
    work = BASE/f'n{n}-m{size}-c{count}-r{rate}-s{seed}-{mapping}-{rule}-o{service}'
    check_cache(work)
    manifest = json.loads((work/'manifest.json').read_text())
    params = dict(stream=ref['input_sha'], topology=ref['topology_sha'], seed=seed,
                  policy='fixed', options=dict(audit=True))
    if (manifest['parameters'] != params or manifest['input_signature'] != digest(json.dumps(params,sort_keys=True))
            or manifest['executable_sha'] != ref['binary']):
        raise ValueError(f'unexpected trial {work}')
    files = ('traffic.txt','flows.csv','fct.txt','topo.txt','SimAI.conf','pfc.txt')
    hashes = {k:sha(work/k) for k in files}
    if (hashes != manifest['hashes'] or hashes['traffic.txt'] != ref['input_sha']
            or hashes['topo.txt'] != ref['topology_sha'] or hashes['fct.txt'] != ref['fct_sha']):
        raise ValueError(f'trace mismatch {work}')
    # Never call execute/evaluate. A missing trace must not trigger a new simulation.
    flows, meta = schedule(net,size,mapping,rule,{},seed=seed)
    if digest(render(net,flows)) != ref['input_sha']:
        raise ValueError('mapping does not match the recorded workload')
    certify(flows,n,size)
    rows = read(work)
    verify_fct(work,rows)
    compare_raw(ref,meta)
    with (work/'pfc.txt').open() as f:
        pauses = sum(int(line.split()[-1]) == 1 for line in f)
    compare_raw(ref,dict(pfc=pauses,bytes=sum(r['bytes'] for r in rows),
                         cross_bytes=sum(r['bytes'] for r in rows if r['path']>=0)))
    data = measure(net,flows,rows,meta)
    if (sum(data['q']) != ref['qps'] or sum(data['q'][2:12]) != ref['checked']
            or not isclose(sum(data['t']),ref['span_us']*1000,abs_tol=1e-6)):
        raise ValueError('duration or QP count mismatch')
    return dict(**data,h=ref['input_sha'],f=ref['fct_sha'])


def assemble(preview=False):
    path = OUT/'portfolio_confirm.csv'
    snapshot = path.read_bytes()
    d = complete(pd.read_csv(BytesIO(snapshot),float_precision='round_trip'),preview)
    seeds = sorted(map(int,d.seed.unique()))
    verify(d,[x for x in cases('confirm') if x[4] in seeds])
    d = d.loc[d.rule==RULE]
    output = dict(preview=preview, seeds=seeds, methods=METHODS, counts=COUNTS,
                  table=digest(snapshot.decode()), groups={})
    for c in COUNTS:
        group = d[d['count']==c]
        stats = {a:{b:comparison(group,a,b) for b in METHODS} for a in METHODS}
        trials = {}
        for seed in seeds:
            net = topology(128,c,25,seed)
            slow = dict(net.slow_links)
            order = layouts(net,seed)
            selected = next(k for k,v in order.items() if order['best']==v)
            choices = {r['mapping']:extract(r,net)
                       for r in group[group.seed==seed].to_dict('records')}
            if set(choices)!=set(METHODS):
                raise ValueError('missing method')
            trials[seed] = dict(label=''.join(str(slow.get(i,'-')) for i in range(net.leaves)),
                                selected=selected, runs=choices)
        output['groups'][c] = dict(stats=stats,trials=trials)
        print(f'{c}/32 leaves, {len(seeds)} paired seeds checked',flush=True)
    return output


def document(data):
    template = (ROOT/'tools/layout_view.html').read_text()
    if template.count('__LAYOUT_DATA__') != 1:
        raise ValueError('invalid HTML template')
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',',':'))
    return template.replace('__LAYOUT_DATA__',payload.replace('<','\\u003c'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true',help='Use complete seed blocks only; write logs/layout.html')
    args = parser.parse_args()
    html = document(assemble(args.preview))
    folder = ROOT/('logs' if args.preview else 'reports')
    folder.mkdir(exist_ok=True)
    output = folder/'layout.html'
    output.write_text(html,encoding='utf-8')
    print(output.relative_to(ROOT),len(html.encode()),'bytes')


if __name__=='__main__':
    main()
