"""Value and mutation tests for independent inter-leaf AllReduce lanes."""
from dataclasses import replace
import random

import pytest

from src.hetero import METHODS, build, fabric
from src.lab import Flow, Offer
from src.lanecert import certify


def make(n=32, size=4096, *, permuted=True, split=True):
    levels = n.bit_length()-1
    rng = random.Random(17462)
    coordinates = {}
    partner = {}
    for lane in range(4):
        leaves = list(range(n//4))
        if permuted:
            rng.shuffle(leaves)
        for i, leaf in enumerate(leaves):
            host = 4*leaf + lane
            coordinates[host] = 4*i + lane
            for level in range(2, levels):
                partner[host, level] = 4*leaves[i ^ (1 << (level-2))] + lane
    result = []
    for t in range(2*levels):
        level = min(t, 2*levels-1-t)
        volume = size >> (level+1)
        for src in range(n):
            if level < 2:
                result.append(Flow(0, src, src ^ (1<<level), volume, -1, 0, t))
                continue
            dst = partner[src, level]
            count = min(volume//4, 1+src%4) if split else 1
            # Different cut points for the two directions are legal.
            parts = [4]*(count-1) + [volume-4*(count-1)]
            for j, part in enumerate(parts):
                result.append(Flow(0, src, dst, part, (j+t)%4, 0, t))
    return result, coordinates


@pytest.mark.parametrize('n,size', [(4, 64), (8, 32), (16, 2048), (32, 4096), (128, 512)])
def test_independent_coordinates_and_integer_values(n, size):
    flows, logical = make(n, size)
    random.Random(15).shuffle(flows)
    certify(flows, n, size)
    # Independent exact integer reduction, indexed by original vector offsets.
    p = n.bit_length()-1
    values = [{k: (i+1)*(k+1)+i*i for k in range(size//4)} for i in range(n)]
    for t in range(2*p):
        peers = {f.src:f.dst for f in flows if f.step == t}
        nxt = []
        for i, current in enumerate(values):
            incoming = values[peers[i]]
            if t < p:
                assert current.keys() == incoming.keys()
                keys = sorted(current)
                mid = len(keys)//2
                keep = keys[mid:] if logical[i] & (1<<t) else keys[:mid]
                nxt.append({k:current[k]+incoming[k] for k in keep})
            else:
                assert current.keys().isdisjoint(incoming)
                nxt.append(current | incoming)
        values = nxt
    expected = {k:sum((i+1)*(k+1)+i*i for i in range(n)) for k in range(size//4)}
    assert all(v == expected for v in values)


@pytest.mark.parametrize('method', [m for m in METHODS if m != 'flat'])
def test_compatible_with_shared_leaf_order(method):
    certify(build(fabric(32,'mixed',187), 1048576, method), 32, 1048576)


@pytest.mark.parametrize('change', [
    dict(src=-1), dict(dst=32), dict(dst=0), dict(size=0), dict(size=-4),
    dict(step=-1), dict(step=10), dict(gap_ns=1), dict(job=1),
    dict(offers=(Offer(2,2048),)), dict(start_ns=1), dict(path=4),
    dict(size=2048.0),
])
def test_invalid_flow(change):
    flows, _ = make()
    flows[0] = replace(flows[0], **change)
    with pytest.raises(ValueError):
        certify(flows, 32, 4096)


@pytest.mark.parametrize('n,size', [(2,4096), (12,4096), (32,0), (32,4064), (32,-4096)])
def test_invalid_shape(n, size):
    with pytest.raises(ValueError):
        certify([], n, size)


def test_per_sender_volume_and_path_mutations():
    flows, _ = make(permuted=False)
    at = [i for i,f in enumerate(flows) if f.step == 2 and f.src == 3]
    i, j = at[0], at[-1]
    other = next(k for k,f in enumerate(flows) if f.step == 2 and f.src == 4)
    for changes in [
        {j:dict(path=flows[i].path)},         # Duplicate path, same total.
        {i:dict(path=-1)}, {i:dict(path=4)},
        {i:dict(dst=11)},                    # Redirect only one slice.
        {i:dict(size=6), j:dict(size=flows[j].size-2)},
        {j:dict(size=flows[j].size-4), other:dict(size=flows[other].size+4)},
    ]:
        bad = list(flows)
        for index, change in changes.items():
            bad[index] = replace(bad[index], **change)
        with pytest.raises(ValueError):
            certify(bad, 32, 4096)
    with pytest.raises(ValueError):
        certify(flows[:-1], 32, 4096)
    with pytest.raises(ValueError):
        certify([f for f in flows if f.step != 6], 32, 4096)


def test_communication_mutations_preserve_bytes():
    flows, _ = make(permuted=False)
    loop = {0:7,7:0,1:2,2:1,3:4,4:3,5:6,6:5}
    for t, peer in [
        (0, lambda i:i^2),                         # Wrong local phase.
        (9, lambda i:i^2),
        (2, lambda i:i^5),                         # Cross lanes, still reciprocal.
        (3, lambda i:i^4),                         # Repeated reduction.
        (3, lambda i:4*loop[i//4]+i%4),             # Perfect matching, wrong cube.
        (5, lambda i:i^8),                         # First gather repeats wrong dimension.
        (7, lambda i:i^8),
    ]:
        bad = [replace(f,dst=peer(f.src)) if f.step == t else f for f in flows]
        assert sum(f.size for f in bad) == sum(f.size for f in flows)
        with pytest.raises(ValueError):
            certify(bad, 32, 4096)
