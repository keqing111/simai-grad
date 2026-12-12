"""Relabel the two 1x2x8 MCCL Fail2 XML plans with no simulator dependency."""
from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
import xml.etree.ElementTree as ET


def _int(node, field):
    value = node.get(field)
    if value == '-1':
        return -1
    if value is None or not value.isascii() or not value.isdecimal():
        raise ValueError(f'invalid {node.tag}.{field}')
    return int(value)


def _parse(data):
    if not isinstance(data, bytes) or b'<!' in data:
        raise ValueError('expected plain MCCL XML bytes')
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError('invalid MCCL XML') from exc
    coll = root.get('coll')
    if (root.tag != 'algo' or coll not in ('allgather', 'alltoall')
            or _int(root, 'ngpus') != 16 or len(root) != 16
            or _int(root, 'nchunksperloop') != (64 if coll == 'allgather' else 16)
            or _int(root, 'nchannels') <= 0 or root.get('proto') != 'Simple'
            or root.get('inplace') != '1' or root.get('outofplace') != '0'
            or root.get('firstRankId', '-1') != '-1' or root.get('groupType', 'NONE') != 'NONE'):
        raise ValueError('expected a 16-rank in-place Fail2 AG or A2A plan')
    return root


def _audit(root):
    """Match both step descriptions and propagate chunk identities through the DAG."""
    ag = root.get('coll') == 'allgather'
    channels = _int(root, 'nchannels')
    capacities = {}
    values, expected = {}, {}
    for u, gpu in enumerate(root):
        if gpu.tag != 'gpu' or _int(gpu, 'id') != u:
            raise ValueError('GPUs must be listed once in physical rank order')
        cap = {b: _int(gpu, b+'_chunks') for b in 'ios'}
        if ((cap['i'], cap['o']) != ((0, 64) if ag else (16, 16))
                or cap['s'] < 0 or (ag and cap['s'])):
            raise ValueError('unexpected buffer sizes')
        capacities[u] = cap
        if ag:
            for j in range(4):
                values[u, 'o', 4*u+j] = (u, j)
            for j in range(64):
                expected[u, 'o', j] = divmod(j, 4)
        else:
            for v in range(16):
                values[u, 'i', v] = (u, v)
                expected[u, 'o', v] = (v, u)

    def slot(rank, step, side):
        buf = step.get(side+'buf')
        pos = _int(step, side+'off')
        if buf not in capacities[rank] or not 0 <= pos < capacities[rank][buf]:
            raise ValueError(f'bad buffer slot on GPU {rank}')
        return rank, buf, pos

    # These schedules use pure send, pure receive and local copy thread blocks.
    # The index in a directed channel is part of the send/receive contract.
    sends, receives, ops, predecessors = {}, {}, {}, {}
    writers, dependencies, flags = {}, {}, set()
    load = [0]*16
    for u, gpu in enumerate(root):
        for t, tb in enumerate(gpu):
            if tb.tag != 'tb' or _int(tb, 'id') != t or not len(tb):
                raise ValueError('non-contiguous or empty thread block')
            send, recv, chan = (_int(tb, k) for k in ('send', 'recv', 'chan'))
            if (not 0 <= chan < channels or not -1 <= send < 16 or not -1 <= recv < 16
                    or u in (send, recv) or (send >= 0 and recv >= 0)):
                raise ValueError('invalid channel or peer')
            kind = 's' if send >= 0 else 'r' if recv >= 0 else 'cpy'
            src, dst = (recv if recv >= 0 else u), (send if send >= 0 else u)
            for i, step in enumerate(tb):
                if (step.tag != 'step' or len(step) or _int(step, 's') != i
                        or step.get('type') != kind or _int(step, 'cnt') != 1):
                    raise ValueError('invalid step order, type or count')
                key = u, t, i
                a, b = slot(src, step, 'src'), slot(dst, step, 'dst')
                if (ag and (a[1:] != b[1:] or kind == 'cpy')) or (
                        not ag and (a[1] not in 'is' or b[1] not in 'os'
                                    or (kind == 'cpy' and (a[1], b[1]) != ('i', 'o')))):
                    raise ValueError('unsupported buffer operation')
                ops[key] = (a, b)
                predecessors[key] = [(u, t, i-1)] if i else []
                dep, prev, flag = (_int(step, k) for k in ('depid', 'deps', 'hasdep'))
                if flag not in (0, 1) or (dep < 0) != (prev < 0):
                    raise ValueError('malformed dependency')
                if flag:
                    flags.add(key)
                if dep >= 0:
                    if kind != 's':
                        raise ValueError('expected dependency on a forwarding send')
                    dependencies[key] = (u, dep, prev)
                    predecessors[key].append(dependencies[key])
                if kind != 's':
                    if b in values or b in writers:
                        raise ValueError('duplicate or overwritten chunk')
                    writers[b] = key
                if kind == 'cpy':
                    continue
                stream = sends if kind == 's' else receives
                msg = src, dst, chan, i
                if msg in stream:
                    raise ValueError('ambiguous channel position')
                stream[msg] = key
                if kind == 's' and src//8 != dst//8:
                    # With AS_PXN_ENABLE=1 the local GPU aligned with dst is the egress.
                    load[8*(src//8) + dst%8] += 1

    if sends.keys() != receives.keys():
        raise ValueError('unmatched channel or step')
    for msg, sender in sends.items():
        receiver = receives[msg]
        if ops[sender] != ops[receiver]:
            raise ValueError('send and receive disagree on buffer slots')
        predecessors[receiver].append(sender)
        a, _ = ops[sender]
        if (a not in values and a not in writers) or writers.get(a) != dependencies.get(sender):
            raise ValueError('send must depend on its actual local producer')
    if flags != set(dependencies.values()):
        raise ValueError('hasdep flag inconsistent with local consumers')
    for u, cap in capacities.items():
        if sum(rank == u and buf == 's' for rank, buf, _ in writers) != cap['s']:
            raise ValueError('missing scratch chunk')
    if any(k not in flags for (_, buf, _), k in writers.items() if buf == 's'):
        raise ValueError('unused scratch chunk')
    try:
        for key in TopologicalSorter(predecessors).static_order():
            a, b = ops[key]
            if a not in values:
                raise ValueError('read before producer')
            if writers[b] == key:
                values[b] = values[a]
    except CycleError as exc:
        raise ValueError('cyclic schedule') from exc
    if any(values.get(b) != token for b, token in expected.items()):
        raise ValueError('missing output or wrong physical contributor')
    return tuple(load)


def describe(data: bytes) -> tuple[int, ...]:
    """Check a Fail2 plan and count cross-node XML chunks per physical GPU egress."""
    return _audit(_parse(data))


def _swap(root, permutation):
    ag = root.get('coll') == 'allgather'
    for gpu in root:
        gpu.set('id', str(permutation[_int(gpu, 'id')]))
        for tb in gpu:
            for peer in ('send', 'recv'):
                rank = _int(tb, peer)
                if rank >= 0:
                    tb.set(peer, str(permutation[rank]))
            for step in tb:
                for side in ('src', 'dst'):
                    if step.get(side+'buf') == 's':
                        continue  # private scratch indices move with the GPU
                    width = 4 if ag else 1
                    rank, index = divmod(_int(step, side+'off'), width)
                    step.set(side+'off', str(width*permutation[rank]+index))
    root[:] = sorted(root, key=lambda gpu: _int(gpu, 'id'))


def _serialize(root):
    # Match the published indentation, compact empty tags and final newline.
    ET.indent(root)
    return ET.tostring(root, encoding='utf-8').replace(b' />', b'/>') + b'\n'


def remap(data: bytes, rail: int) -> bytes:
    """Swap the roles of local GPUs 0 and rail in both nodes, keeping rank semantics."""
    if type(rail) is not int or not 0 <= rail < 8:
        raise ValueError('rail must be an integer in [0, 7]')
    root = _parse(data)
    before = _audit(root)
    if rail == 0:
        return data
    original = _serialize(root)
    perm = list(range(16))
    for offset in (0, 8):
        perm[offset], perm[offset+rail] = perm[offset+rail], perm[offset]
    _swap(root, perm)
    result = _serialize(root)
    check = _parse(result)
    if _audit(check) != tuple(before[i] for i in perm):
        raise ValueError('rail load did not follow rank permutation')
    _swap(check, perm)
    if _serialize(check) != original:
        raise ValueError('irreversible XML permutation')
    return result
