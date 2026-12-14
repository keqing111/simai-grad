"""Check and time the holdout admission kernel against the unchanged Python planner."""
from __future__ import annotations

import argparse
import csv
import ctypes as c
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import time

import numpy as np

from .lab import ROOT, render
from .place import OUT, assign, batch, coloring, ring_edges, traffic
from .study import digest, sha, write_csv

OUTPUT = ROOT / 'studies/place_fast'
SOURCE = ROOT / 'src/place_fast.cpp'
SEEDS = tuple(range(8311, 8327))
METHODS = ('fit_guard', 'binary_guard', 'size_guard')
REPEATS, BLOCKS = 64, 11
Input = c.c_int * (4 * 48 + 32 + 12)
Result = c.c_int * (5 * 12)


def compile_kernel(directory):
    lib = Path(directory) / 'place_fast.so'
    subprocess.run(['g++', '-std=c++17', '-O3', '-fPIC', '-shared', str(SOURCE), '-o', str(lib)],
                   check=True)
    kernel = c.CDLL(str(lib)).placement
    kernel.argtypes = (Input, c.c_int, Result, c.c_int, c.POINTER(c.c_int64))
    kernel.restype = c.c_int
    return kernel


def fixed_routes(spec):
    pins = coloring(ring_edges(spec.residents), spec.fabric.leaves, spec.fabric.spines)
    for edge in spec.flip:
        pins[edge] = 1 - pins[edge]
    return pins


def pack(spec, pins):
    if (len(spec.residents), len(spec.idle), len(pins), len(spec.sizes),
            spec.fabric.spines, spec.fabric.per_leaf) != (16, 32, 48, 28, 2, 8):
        raise ValueError('holdout layout required')
    values = [v for (j, a, b), p in pins.items() for v in (a, b, p, spec.sizes[j])]
    values += [len(rack) for rack in spec.idle] + list(spec.sizes[16:])
    return Input(*values)


def invoke(kernel, data, method, repeats=1):
    result = Result()
    elapsed = c.c_int64()
    status = kernel(data, METHODS.index(method), result, repeats, c.byref(elapsed))
    if status:
        raise ValueError(f'kernel rejected input ({status})')
    return [tuple(result[i:i+5]) for i in range(0, 60, 5)], elapsed.value


def recover(spec, pins, decisions):
    groups = list(spec.residents) + [None] * 12
    paths = dict(pins)
    if [d[0] for d in decisions] != sorted(range(16, 28), key=lambda j: -spec.sizes[j]):
        raise ValueError('job order')
    used = set()
    for j, a, b, p, q in decisions:
        if not (0 <= a < b < 32 and {p, q} <= {0, 1}) or {a, b} & used:
            raise ValueError('rack reuse or path error')
        used.update([a, b])
        groups[j] = spec.idle[a] + spec.idle[b]
        paths[j, a, b] = p
        paths[j, b, a] = q
    return tuple(groups), paths


def cpu_call(fn, *args):
    start = time.thread_time_ns()
    value = fn(*args)
    return value, time.thread_time_ns() - start


def check_plan(spec, method, pins, decisions):
    expected = assign(spec, method)
    got = recover(spec, pins, decisions)
    if expected != got:
        raise ValueError('host or path mismatch')
    groups, paths = expected
    for j, a, b, p, q in decisions:
        if ((groups[j][0] // 8, groups[j][-1] // 8, paths[j, a, b], paths[j, b, a])
                != (a, b, p, q)):
            raise ValueError('per-job decision mismatch')


def measure(directory):
    with (OUT / 'holdout.csv').open() as fp:
        hashes = {(int(r['seed']), r['method']): r['input_sha'] for r in csv.DictReader(fp)}
    kernel = compile_kernel(directory)
    timings, decisions = [], []
    for seed in SEEDS:
        spec = batch('holdout', seed)
        pins = fixed_routes(spec)
        data = pack(spec, pins)
        reference = {}
        for method in METHODS:
            plan, _ = invoke(kernel, data, method, REPEATS)
            check_plan(spec, method, pins, plan)
            if digest(render(spec.fabric, traffic(spec, method))) != hashes[seed, method]:
                raise ValueError('archived SimAI input mismatch')
            reference[method] = plan
            decisions.extend(dict(seed=seed, method=method, step=i, job=j, a=a, b=b,
                                  forward=p, reverse=q) for i, (j, a, b, p, q) in enumerate(plan))
        for block in range(BLOCKS):
            current, init_ns = cpu_call(fixed_routes, spec)
            packed, pack_ns = cpu_call(pack, spec, current)
            offset = (block + seed) % len(METHODS)
            for method in METHODS[offset:] + METHODS[:offset]:
                plan, cpu = invoke(kernel, packed, method, REPEATS)
                if plan != reference[method]:
                    raise ValueError('nonrepeatable decision')
                timings.append(dict(seed=seed, method=method, block=block, repeats=REPEATS,
                                    cpu_ns=cpu, pins_python_ns=init_ns, pack_python_ns=pack_ns,
                                    input_sha=hashes[seed, method]))
    return timings, decisions


def summarize(rows):
    results = []
    for method in METHODS:
        stats = []
        for seed in SEEDS:
            group = [r for r in rows if r['method'] == method and int(r['seed']) == seed]
            if sorted(int(r['block']) for r in group) != list(range(BLOCKS)):
                raise ValueError('missing or duplicate timing')
            def med(field, scale=1):
                return median(int(r[field]) for r in group) / scale / 1000
            stats.append([med('cpu_ns', REPEATS), med('pins_python_ns'), med('pack_python_ns')])
        a = np.array(stats)
        results.append(dict(method=method, seeds=len(stats), blocks=BLOCKS, repeats=REPEATS,
                            core_median_us=median(a[:, 0]), core_min_us=min(a[:, 0]),
                            core_max_us=max(a[:, 0]), pins_python_median_us=median(a[:, 1]),
                            pack_python_median_us=median(a[:, 2])))
    return results


def benchmark():
    with tempfile.TemporaryDirectory() as directory:
        rows, plans = measure(directory)
    summary = summarize(rows)
    for item in summary:
        print(item)
    write_csv(OUTPUT / 'timings.csv', rows)
    write_csv(OUTPUT / 'decisions.csv', plans)
    write_csv(OUTPUT / 'summary.csv', summary)
    info = dict(compiler=subprocess.check_output(['g++', '--version'], text=True).splitlines()[0],
                cpu=next(x.split(':')[-1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines()
                         if x.startswith('model name')), cpp_sha=sha(SOURCE),
                planner_sha=sha(ROOT / 'src/place.py'), holdout_sha=sha(OUT / 'holdout.csv'))
    (OUTPUT / 'environment.json').write_text(json.dumps(info, indent=2) + '\n')


def verify():
    """Check stored decisions and aggregates without changing the benchmark files."""
    def records(filename):
        with (OUTPUT / filename).open() as fp:
            return list(csv.DictReader(fp))
    info = json.loads((OUTPUT / 'environment.json').read_text())
    if (info['cpp_sha'], info['planner_sha'], info['holdout_sha']) != (
            sha(SOURCE), sha(ROOT / 'src/place.py'), sha(OUT / 'holdout.csv')):
        raise ValueError('kernel, reference, or holdout changed')
    rows, decisions = records('timings.csv'), records('decisions.csv')
    if len(rows) != len(SEEDS)*len(METHODS)*BLOCKS or len(decisions) != len(SEEDS)*len(METHODS)*12:
        raise ValueError('incomplete design')
    expected = summarize(rows)
    for actual, ref in zip(records('summary.csv'), expected, strict=True):
        if actual != {k: str(v) for k, v in ref.items()}:
            raise ValueError('summary differs from raw timings')
    with (OUT / 'holdout.csv').open() as fp:
        hashes = {(int(r['seed']), r['method']): r['input_sha'] for r in csv.DictReader(fp)}
    for r in rows:
        if (int(r['repeats']) != REPEATS or min(int(r[k]) for k in (
                'cpu_ns', 'pins_python_ns', 'pack_python_ns')) <= 0 or
                r['input_sha'] != hashes[int(r['seed']), r['method']]):
            raise ValueError('unmatched timing')
    with tempfile.TemporaryDirectory() as directory:
        kernel = compile_kernel(directory)
        for seed in SEEDS:
            spec = batch('holdout', seed)
            pins = fixed_routes(spec)
            data = pack(spec, pins)
            for method in METHODS:
                plan, _ = invoke(kernel, data, method)
                check_plan(spec, method, pins, plan)
                if digest(render(spec.fabric, traffic(spec, method))) != hashes[seed, method]:
                    raise ValueError('archived SimAI input mismatch')
                group = [r for r in decisions if int(r['seed']) == seed and r['method'] == method]
                actual = [tuple(int(r[k]) for k in ('step','job','a','b','forward','reverse'))
                          for r in group]
                if actual != [(i, *row) for i, row in enumerate(plan)]:
                    raise ValueError('saved decisions differ from kernel')
    print('Verified 48 assignments, 576 rack pairs, 1152 directed path decisions and 528 timing blocks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='replace benchmark timings and decisions')
    if parser.parse_args().write:
        benchmark()
    else:
        verify()
