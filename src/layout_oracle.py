"""Exact within-class assignment for the four-lane fast_dense wire objective.

The solver is only needed to generate the table. Reading orders and replaying
the plans require no optimizer, training data, or simulation feedback.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
import warnings
from collections import defaultdict

if __name__ == '__main__':
    for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[_key] = '1'

from .portfolios import OUT, layouts, rotate, topology, wire_cost
from .study import digest

TABLE = OUT / 'portfolio_oracle.csv'
SEEDS = range(8601, 8617)
RULE = 'fast_dense'
SECONDS = 20
FIELDS = ('seed', 'topology_sha', 'rule', 'best_units', 'auto_units', 'lower_units',
          'upper_units', 'best_cost', 'auto_cost', 'lower_cost', 'oracle_cost',
          'proved', 'status', 'nodes', 'cpu_s', 'scipy', 'orders', 'row_sha')


def _json(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False)


def _context(fab, seed):
    """Each step uses units of 1/6 of a full-speed uplink per message."""
    if (fab.per_leaf != 4 or fab.spines != 4 or fab.trunk != 100 or fab.reduced != 25
            or fab.slow_hosts or len(fab.slow_links) != fab.leaves
            or sorted(x for x, _ in fab.slow_links) != list(range(fab.leaves))
            or any(p not in range(4) for _, p in fab.slow_links)):
        raise ValueError('expected one slow uplink at every four-lane leaf')
    base = layouts(fab, seed)['best']
    slow = dict(fab.slow_links)
    bits = range(fab.leaves.bit_length() - 1)
    scale = 600 * (fab.leaves // 2)
    uniform = [base] * 4
    auto = min((uniform, rotate(fab, base)), key=lambda o: wire_cost(fab, o, RULE))
    best_units, auto_units = [round(wire_cost(fab, o, RULE) * scale) for o in (uniform, auto)]
    return base, slow, bits, scale, auto, best_units, auto_units


def _check_orders(orders, base, slow):
    if (type(orders) is not list or len(orders) != 4 or orders[0] != base
            or any(type(o) is not list or any(type(v) is not int for v in o)
                   or sorted(o) != sorted(base)
                   or any(slow[u] != slow[v] for u, v in zip(base, o)) for o in orders)):
        raise ValueError('invalid lane permutation or changed slow class')


def _decompose(counts, base):
    """Color a 3-regular bipartite multigraph. counts[leaf][slot] is residual demand."""
    n = len(base)
    if (len(counts) != n or any(len(row) != n or min(row) < 0 or sum(row) != 3
                                for row in counts) or any(sum(col) != 3 for col in zip(*counts))):
        raise ValueError('nonregular assignment')
    remaining = [row.copy() for row in counts]
    orders = [base.copy()]
    for _ in range(3):
        owner = [-1] * n

        def augment(leaf, seen):
            for slot, weight in enumerate(remaining[leaf]):
                if not weight or slot in seen:
                    continue
                seen.add(slot)
                if owner[slot] == -1 or augment(owner[slot], seen):
                    owner[slot] = leaf
                    return True
            return False

        for leaf in range(n):
            if not augment(leaf, set()):
                raise ValueError('no perfect matching')
        for slot, leaf in enumerate(owner):
            remaining[leaf][slot] -= 1
        orders.append(owner)
    return orders


def _model(base, slow, bits, upper):
    """Compress template slots that see the same peer classes in every round."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint
    from scipy.sparse import coo_matrix

    slots = defaultdict(list)
    for i, u in enumerate(base):
        peers = tuple(slow[base[i ^ (1 << b)]] for b in bits)
        slots[slow[u], peers].append(i)

    def units(pattern, b, p):
        own, peers = pattern
        return 0 if p in (own, peers[b]) else (2 if own == peers[b] else 3)

    # The first four-lane slot is already fixed to base. For each remaining
    # lane we choose the template type its physical leaf will execute.
    items = [(u, t) for u in base for t in slots if slow[u] == t[0]]
    offset = len(items)
    weights = [len(base) >> (b + 1) for b in bits]
    costs = np.array([0] * offset + weights)
    idx, coeffs, low, high = [], [], [], []

    def constraint(terms, lo, hi):
        for col, val in terms:
            if val:
                idx.append((len(low), col))
                coeffs.append(val)
        low.append(lo)
        high.append(hi)

    for t, positions in slots.items():
        demand = 3 * len(positions)
        constraint(((i, 1) for i, (_, a) in enumerate(items) if a == t), demand, demand)
    for slot, u in enumerate(base):
        own = next(t for t, positions in slots.items() if slot in positions)
        group = [(i, t) for i, (v, t) in enumerate(items) if u == v]
        constraint(((i, 1) for i, _ in group), 3, 3)
        for b in bits:
            for p in range(4):
                if p == slow[u]:
                    continue
                row = [(i, units(t, b, p)) for i, t in group] + [(offset + b, -1)]
                constraint(row, -np.inf, -units(own, b, p))
    constraint(((offset + b, weights[b]) for b in bits), -np.inf, upper)
    rows, cols = zip(*idx)
    matrix = coo_matrix((coeffs, (rows, cols)), shape=(len(low), len(costs))).tocsc()
    bounds = Bounds([0] * offset + [8] * len(bits), [3] * offset + [12] * len(bits))
    return (costs, bounds, LinearConstraint(matrix, low, high)), items, slots


def _expand(base, items, slots, solution):
    # Equal profiles are interchangeable. Allocate each original position
    # three residual copies, then recover the actual three lane permutations.
    available = {t: positions * 3 for t, positions in slots.items()}
    counts = [[0] * len(base) for _ in base]
    for (u, t), value in zip(items, solution):
        for _ in range(round(value)):
            counts[u][available[t].pop()] += 1
    return _decompose(counts, base)


def _checksum(record):
    return digest(_json([str(record[key]) for key in FIELDS[:-1]]))


def solve(fab, seed):
    """Optimize the continuous wire surrogate. An incumbent survives a timeout."""
    import scipy
    from scipy.optimize import milp

    start = time.process_time()
    base, slow, bits, scale, auto, best_units, auto_units = _context(fab, seed)
    model, items, slots = _model(base, slow, bits, auto_units)
    costs, bounds, constraints = model
    with warnings.catch_warnings():
        # scipy forwards this native HiGHS setting even when it emits a warning.
        warnings.filterwarnings('ignore', message=r"Unrecognized options detected: .*'threads'.*",
                                category=RuntimeWarning)
        result = milp(costs, integrality=1, bounds=bounds, constraints=constraints,
                      options={'threads': 1, 'mip_rel_gap': 0.0, 'time_limit': SECONDS - 0.2})
    if result.status not in (0, 1):
        raise RuntimeError(result.message)
    orders, upper = auto, auto_units
    if result.x is not None:
        if any(abs(x - round(x)) > 1e-5 for x in result.x):
            raise ValueError('noninteger incumbent')
        candidate = _expand(base, items, slots, result.x)
        _check_orders(candidate, base, slow)
        value = round(wire_cost(fab, candidate, RULE) * scale)
        if value > round(result.fun):
            raise ValueError('matching contradicts solver bound')
        # Use the independent solver witness even on an auto tie. The replay
        # policy still favors the uniform order if its score also ties.
        if value <= upper:
            orders, upper = candidate, value
    dual = result.mip_dual_bound
    lower = 8 * (len(base) - 1)
    if dual is not None and math.isfinite(dual):
        lower = max(lower, math.ceil(dual - 1e-5))
    if lower > upper or (result.status == 0 and lower != upper):
        raise ValueError('invalid integer proof interval')
    record = dict(seed=seed, topology_sha=digest(fab.topology()), rule=RULE,
                  best_units=best_units, auto_units=auto_units, lower_units=lower,
                  upper_units=upper, best_cost=round(best_units / scale, 13),
                  auto_cost=round(auto_units / scale, 13), lower_cost=round(lower / scale, 13),
                  oracle_cost=round(upper / scale, 13), proved=int(lower == upper),
                  status='optimal' if result.status == 0 else 'limit',
                  nodes=int(result.mip_node_count or 0), cpu_s=round(time.process_time()-start, 6),
                  scipy=scipy.__version__, orders=_json(orders))
    record['row_sha'] = _checksum(record)
    return record


def _validate(row, fab, seed):
    base, slow, _, scale, _, best, auto = _context(fab, seed)
    if (row['seed'] != str(seed) or row['topology_sha'] != digest(fab.topology())
            or row['rule'] != RULE or row['row_sha'] != _checksum(row)):
        raise ValueError('wrong oracle record provenance')
    orders = json.loads(row['orders'])
    _check_orders(orders, base, slow)
    lower, upper = int(row['lower_units']), int(row['upper_units'])
    if (not 8 * (len(base) - 1) <= lower <= upper <= auto <= best
            or (int(row['best_units']), int(row['auto_units'])) != (best, auto)
            or row['proved'] != str(int(lower == upper))
            or row['status'] not in ('optimal', 'limit')
            or (row['status'] == 'optimal' and lower != upper)
            or not 0 <= float(row['cpu_s']) < math.inf or int(row['nodes']) < 0
            or not row['scipy'] or round(wire_cost(fab, orders, RULE) * scale) != upper):
        raise ValueError('inconsistent oracle costs or proof')
    for key, value in zip(('best_cost', 'auto_cost', 'lower_cost', 'oracle_cost'),
                          (best, auto, lower, upper)):
        if float(row[key]) != round(value / scale, 13):
            raise ValueError('inconsistent wire normalization')
    return orders


def load_orders(fab, seed):
    """Read the locked 16-seed table. Fail closed on altered or incompatible inputs."""
    if type(seed) is not int or seed not in SEEDS or fab != topology(128, 32, 25, seed):
        raise ValueError('outside the fixed oracle cohort')
    with TABLE.open(newline='') as source:
        reader = csv.DictReader(source, strict=True)
        rows = list(reader)
        if (reader.fieldnames != list(FIELDS)
                or [r['seed'] for r in rows] != list(map(str, SEEDS))
                or any(None in r or None in r.values() or r['row_sha'] != _checksum(r) for r in rows)):
            raise ValueError('invalid oracle table')
    return _validate(rows[seed - SEEDS.start], fab, seed)


def main():
    import resource
    # One solver at a time. The virtual memory ceiling is stricter than RSS.
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = 750 * 1024**2
    resource.setrlimit(resource.RLIMIT_AS, (min(hard, cap) if hard >= 0 else cap, hard))
    records = []
    for seed in SEEDS:
        fab = topology(128, 32, 25, seed)
        row = solve(fab, seed)
        _validate({k: str(v) for k, v in row.items()}, fab, seed)
        records.append(row)
        print(seed, row['best_units'], row['auto_units'], row['lower_units'],
              row['upper_units'], row['status'], row['cpu_s'], flush=True)
    with TABLE.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    print('Peak KiB:', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main()
