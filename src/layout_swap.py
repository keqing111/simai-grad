"""Post-hoc structural and local-search controls for the four-lane AllReduce."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import combinations, product
import json
import os

import numpy as np

from .lab import ROOT, BIN, render
from .shards import SIZE, RULE, OUT, net_for, choose, compile_orders, certify
from .lanecert import certify as lane_certify
from .portfolios import wire_cost
from .study import execute, verify_fct, write_csv, digest, sha
from .diagnostics import read
from .hetero import audit_rows
from .evaluate import check_run
from .layout_audit import contrast

BASE = ROOT / 'runs/swap'
CONTROL = OUT / 'shards_control.csv'
CONTROL_HASH = '77968314363d57c59c1b429339e709c9bac4ff1dd4f405f881014e1ec8fbc0a6'
PLAN = OUT / 'swap_plan.csv'
RESULT = OUT / 'swap_runs.csv'
SEEDS = range(8601, 8617)
METHODS = ('unit', 'bits', 'swap1', 'swap8')
DESIGN = tuple(product(SEEDS, METHODS))
MOVES = tuple((lane, i, j) for lane in range(1, 4) for i, j in combinations(range(32), 2))
SCALE = 9600
PORT = np.array([[[0 if p in (a, b) else (2 if a == b else 3)
                   for p in range(4)] for b in range(4)] for a in range(4)], dtype=np.int8)


def _json(value):
    return json.dumps(value, separators=(',', ':'))


def _net(seed):
    return net_for(32, 4, 32, seed)


def _units(fab, orders):
    return round(SCALE * wire_cost(fab, orders, RULE))


def unit_stride(fab, base):
    groups = defaultdict(list)
    slow = dict(fab.slow_links)
    for pos, u in enumerate(base):
        groups[slow[u]].append(pos)
    orders = [base.copy() for _ in range(4)]
    for lane, row in enumerate(orders):
        for slots in groups.values():
            for i, slot in enumerate(slots):
                row[slot] = base[slots[(i + lane) % len(slots)]]
    return orders


def bit_rotation(base):
    # Logical XOR bit b maps to the original bit (b + lane) mod 5.
    return [[base[((i << j) | (i >> (5 - j))) & 31] for i in range(32)]
            for j in range(4)]


def batch_units(fab, orders):
    """Compute 9600 * wire_cost exactly, in sixths, for all-slow 32-leaf networks."""
    if (fab.leaves, fab.spines, fab.per_leaf, fab.trunk, fab.reduced) != (32, 4, 4, 100, 25):
        raise ValueError('outside fixed fabric')
    if [u for u, _ in fab.slow_links] != list(range(32)):
        raise ValueError('requires all 32 leaves to have a slow uplink')
    labels = np.array([c for _, c in fab.slow_links])
    if np.any((labels < 0) | (labels >= 4)):
        raise ValueError('invalid class')
    x = np.asarray(orders)
    if (x.ndim != 3 or x.shape[1:] != (4, 32) or x.dtype.kind not in 'iu'
            or not np.all(np.sort(x, axis=2) == np.arange(32))):
        raise ValueError('bad lane permutations')
    positions = np.argsort(x, axis=2)
    totals = np.zeros(len(x), dtype=np.int64)
    for b in range(5):
        peer = np.take_along_axis(x, positions ^ (1 << b), axis=2)
        load = PORT[labels, labels[peer]].sum(axis=1, dtype=np.int16)
        totals += (16 >> b) * load.max(axis=(1, 2))
    return totals


def neighbors(fab, orders):
    x = np.repeat(np.asarray(orders)[None, :, :], len(MOVES), axis=0)
    lane, i, j = np.asarray(MOVES).T
    ix = np.arange(len(MOVES))
    a, b = x[ix, lane, i].copy(), x[ix, lane, j].copy()
    x[ix, lane, i], x[ix, lane, j] = b, a
    classes = np.array([p for _, p in fab.slow_links])
    return x, batch_units(fab, x), classes[a] != classes[b]


def search(fab, start, limit):
    orders = start
    score = _units(fab, orders)
    log = []
    for _ in range(limit):
        choices, costs, cross = neighbors(fab, orders)
        ix = int(costs.argmin())
        new = choices[ix].tolist()
        # Confirm the best neighbor and the first/last entries in each lane.
        for k in (0, 495, 496, 991, 992, 1487, ix):
            if costs[k] != _units(fab, choices[k].tolist()):
                raise ValueError('batched and scalar costs disagree')
        target = int(costs[ix])
        log.append(dict(move=MOVES[ix], score=target, distinct=len(np.unique(costs)),
                        cross=int(cross[ix]), improving=int((costs < score).sum()),
                        improving_cross=int(((costs < score) & cross).sum()),
                        accepted=int(target < score)))
        if target >= score:
            break
        orders, score = new, target
    return orders, log


def candidate(fab, best, method):
    if method in ('swap1', 'swap8'):
        return search(fab, best, int(method[-1]))
    if method not in ('unit', 'bits'):
        raise ValueError('unexpected alternative')
    alt = unit_stride(fab, best[0]) if method == 'unit' else bit_rotation(best[0])
    cost = _units(fab, alt)
    accept = int(cost < _units(fab, best))
    return (alt if accept else best), [dict(score=cost, accepted=accept)]


def _compile(fab, orders):
    flows = compile_orders(fab, SIZE, orders)
    certify(flows, fab, SIZE)
    lane_certify(flows, fab.hosts, SIZE)
    if sum(f.size for f in flows) != 2 * (fab.hosts-1) * SIZE:
        raise ValueError('incorrect volume')
    return flows


def plans():
    records = []
    for seed in SEEDS:
        fab = _net(seed)
        best = choose(fab, seed, 'best')[0]
        for method in METHODS:
            orders, steps = candidate(fab, best, method)
            if orders[0] != best[0]:
                raise ValueError('moved first lane')
            flows = _compile(fab, orders)
            base, score = (_units(fab, p) for p in (best, orders))
            accepted = sum(m['accepted'] for m in steps)
            if score > base or (accepted > 0) != (score < base):
                raise ValueError('incorrect acceptance rule')
            records.append(dict(seed=seed, mapping=method, rule=RULE,
                            topology_sha=digest(fab.topology()), ranks=fab.hosts,
                            payload=SIZE, base_units=base, selected_units=score,
                            cost=wire_cost(fab, orders, RULE), qps=len(flows),
                            candidates=1 + (len(MOVES)*len(steps) if method.startswith('swap') else 1),
                            accepted=accepted, input_sha=digest(render(fab, flows)),
                            trace=_json(steps), orders=_json(orders)))
    return records


def validate_plan(records):
    if [(int(r['seed']), r['mapping']) for r in records] != list(DESIGN):
        raise ValueError('missing, repeated or unordered plans')
    expected = plans()
    if records != [{k: str(v) for k, v in r.items()} for r in expected]:
        raise ValueError('plan changed after preparation')
    return expected


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f, strict=True))


def controls():
    if sha(CONTROL) != CONTROL_HASH:
        raise ValueError('baseline table differs from the locked experiment')
    rows = [r for r in read_csv(CONTROL) if r['mapping'] in ('best', 'auto')]
    ctrl = {(int(r['seed']), r['mapping']): r for r in rows}
    if len(rows) != 32 or set(ctrl) != set(product(SEEDS, ('best', 'auto'))):
        raise ValueError('incomplete controls')
    binary = sha(BIN)
    for (seed, mode), row in ctrl.items():
        fab = _net(seed)
        orders = choose(fab, seed, mode)[0]
        flows = _compile(fab, orders)
        if (row['binary'] != binary or row['rule'] != RULE
                or int(row['payload']) != SIZE or row['topology_sha'] != digest(fab.topology())
                or int(row['qps']) != len(flows) or int(row['bytes']) != 2 * (fab.hosts-1)*SIZE
                or row['input_sha'] != digest(render(fab, flows))
                or float(row['cost']) != wire_cost(fab, orders, RULE)):
            raise ValueError('stale controls')
    return ctrl


def run_one(rec, raw, details=None):
    seed, mode = rec['seed'], rec['mapping']
    if (seed, mode) not in DESIGN:
        raise ValueError('unexpected task')
    fab = _net(seed)
    flows = _compile(fab, json.loads(rec['orders']))
    work = BASE / f's{seed}-{mode}'
    if raw and not (work/'manifest.json').is_file():
        raise ValueError('expected a recorded replay')
    if rec['input_sha'] != digest(render(fab, flows)):
        raise ValueError('input differs from planned schedule')
    m = execute(work, fab, flows, 'fixed', seed, audit=True)
    receipt = check_run(work, dict(policy='fixed', seed=seed, **m), paths=True)
    rows = read(work)
    verify_fct(work, rows)
    rounds = audit_rows(fab, flows, rows)
    if details is not None:
        details.extend(dict(seed=seed, mapping=mode, **r) for r in rounds)
    cross = sum(r['cross_bytes'] for r in rounds)
    if (len(rounds) != 14 or m['n'] != rec['qps'] or m['input_sha'] != rec['input_sha']
            or sum(r['slow_bytes'] for r in rounds) or cross != 2 * (fab.leaves - 1)*SIZE
            or m['bytes'] != 2*(fab.hosts - 1)*SIZE or receipt['observed'] != len(flows)-512
            or rounds[-1]['end_ns'] != round(1000 * m['span_us'])):
        raise ValueError('incorrect replay')
    return dict(**{k:v for k,v in rec.items() if k not in ('trace', 'orders')},
                binary=receipt['executable'], fct_sha=sha(work/'fct.txt'), checked=receipt['observed'],
                bytes=m['bytes'], cross_bytes=cross, pfc=m['pfc_pause'],
                bound_us=sum(r['bound_ns'] for r in rounds)/1000, span_us=m['span_us'])


def compare(out, ctrl):
    import pandas as pd

    if ([(r['seed'], r['mapping']) for r in out] != list(DESIGN)
            or set(ctrl) != set(product(SEEDS, ('best', 'auto')))):
        raise ValueError('incomplete paired comparison')
    rows = []
    fields = ('seed', 'mapping', 'rule', 'binary', 'topology_sha', 'input_sha', 'fct_sha',
              'bytes', 'bound_us', 'span_us', 'pfc', 'qps', 'checked', 'cost')
    for rec in [*ctrl.values(), *out]:
        rows.append({k: rec[k] for k in fields})
    frame = pd.DataFrame(rows)
    numeric = ['seed', 'bytes', 'bound_us', 'span_us', 'pfc', 'qps', 'checked', 'cost']
    for key in numeric:
        frame[key] = frame[key].map(float if key in ('bound_us', 'span_us', 'cost') else int)
    signatures = ['seed', 'binary', 'topology_sha', 'input_sha']
    outcome = ['qps', 'checked', 'bytes', 'bound_us', 'span_us', 'fct_sha', 'pfc', 'cost']
    if (frame.binary.nunique() != 1 or set(frame.rule) != {RULE}
            or not np.isfinite(frame[numeric].to_numpy()).all()
            or not (frame['bytes'] == 2 * 127 * SIZE).all()
            or not (frame.checked == frame.qps - 512).all()
            or not ((frame.bound_us > 0) & (frame.span_us >= frame.bound_us)).all()
            or (frame.groupby(signatures)[outcome].nunique() > 1).any().any()):
        raise ValueError('duplicate or incompatible input signatures')
    pairs, effects = [], []
    for base, name in product(('auto', 'best'), METHODS):
        subset = [r for r in out if r['mapping'] == name]
        effect = contrast(frame, base, name, RULE, RULE)
        deltas, wire = [], []
        for row in subset:
            ref = ctrl[row['seed'], base]
            dx = row['qps'] - int(ref['qps'])
            dz = 100 * (1 - row['cost'] / float(ref['cost']))
            deltas.append(dx)
            wire.append(dz)
            pairs.append(dict(seed=row['seed'], base=base, target=name, accepted=row['accepted'],
                              changed=int(row['input_sha'] != ref['input_sha']),
                              base_us=ref['span_us'], target_us=row['span_us'],
                              gain=100 * (1-row['span_us']/float(ref['span_us'])),
                              base_qps=ref['qps'], target_qps=row['qps'], delta_qps=dx,
                              base_cost=ref['cost'], target_cost=row['cost'], estimated_gain=dz))
        effects.append(dict(**effect, switched=sum(int(r['accepted'] > 0) for r in subset),
                            estimated_gain=float(np.mean(wire)), delta_qps=float(np.mean(deltas)),
                            min_delta_qps=min(deltas), max_delta_qps=max(deltas)))
    return pairs, effects, len(frame.drop_duplicates(signatures))


def summarize(out, ctrl, details):
    pairs, effects, signatures = compare(out, ctrl)
    if len(details) != len(DESIGN)*14:
        raise ValueError('missing phase totals')
    configs = {sha(BASE / f's{s}-{m}' / 'SimAI.conf') for s, m in DESIGN}
    if len(configs) != 1:
        raise ValueError('changed simulation configuration')
    write_csv(OUT/'swap_pairs.csv', pairs)
    write_csv(OUT/'swap_contrasts.csv', effects)
    write_csv(OUT/'swap_rounds.csv', details)
    receipt = dict(plans=len(out), controls=len(ctrl), unique_with_controls=signatures,
                   new_unique=signatures-len({(int(r['seed']), r['input_sha']) for r in ctrl.values()}),
                   new_qps=sum(r['qps'] for r in out), observed=sum(r['checked'] for r in out),
                   pfc=sum(r['pfc'] for r in out), bytes=sum(r['bytes'] for r in out),
                   cross_bytes=sum(r['cross_bytes'] for r in out),
                   binary=out[0]['binary'], config_sha=configs.pop(), control_sha=sha(CONTROL),
                   plan_sha=sha(PLAN), run_sha=sha(RESULT))
    write_csv(OUT/'swap_receipts.csv', [receipt])
    for row in effects:
        print(row['base'], row['target'], round(row['gain'], 3), row['wins'], row['ties'],
              row['losses'], row['delta_qps'])
    print('Unique including controls:', signatures, 'New:', receipt['new_unique'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('plan','run','audit'))
    mode = p.parse_args().mode
    if mode == 'plan':
        proposed = plans()
        if PLAN.exists():
            validate_plan(read_csv(PLAN))
        else:
            write_csv(PLAN, proposed)
    locked = validate_plan(read_csv(PLAN))
    ctrl = controls()
    print('Checked', len(locked), 'plans,', len(ctrl), 'controls, plan hash', sha(PLAN), flush=True)
    if mode == 'plan':
        return
    if mode == 'run' and os.nice(0) < 5:
        raise ValueError('use nice -n 5 for this serial suite')
    out, details = [], []
    for task in locked:
        out.append(run_one(task, raw=(mode == 'audit'), details=details))
        print(len(out), task['seed'], task['mapping'], out[-1]['span_us'], flush=True)
    if mode == 'run':
        write_csv(RESULT, out)
    elif read_csv(RESULT) != [{k: str(v) for k,v in r.items()} for r in out]:
        raise ValueError('summary disagrees with raw results')
    summarize(out, ctrl, details)


if __name__ == '__main__':
    main()
