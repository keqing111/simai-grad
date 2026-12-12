"""Symbolic certificate for four local lanes with independent leaf permutations.

A Flow carries only a byte count. Pieces of a directed message are assigned
contiguous subintervals in input order, and are reassembled at the barrier.
The checker validates an executable partition, not numerical GPU arithmetic.
"""
from __future__ import annotations

from numbers import Integral


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


def _messages(flows, n, size, levels):
    """Validate the concrete QP pieces and recover one peer per sender."""
    messages = [{} for _ in range(2*levels)]
    for f in flows:
        if (not all(_integer(x) for x in (f.src, f.dst, f.step, f.path, f.size))
                or not (0 <= f.src < n and 0 <= f.dst < n and f.src != f.dst)
                or not 0 <= f.step < len(messages) or f.size <= 0 or f.size % 4
                or f.job != 0 or f.start_ns or f.gap_ns or f.offers):
            raise ValueError('invalid lane collective QP')
        level = min(f.step, 2*levels-1-f.step)
        if level < 2:
            if f.dst != f.src ^ (1 << level) or not -1 <= f.path < 4:
                raise ValueError('invalid local exchange')
        elif f.src % 4 != f.dst % 4 or not 0 <= f.path < 4:
            raise ValueError('wrong lane or invalid spine')
        pieces = messages[f.step].setdefault(int(f.src), [])
        if pieces and (level < 2 or pieces[0].dst != f.dst or
                       any(qp.path == f.path for qp in pieces)):
            raise ValueError('duplicate path or multiple destinations')
        pieces.append(f)

    peer = []
    for t, stage in enumerate(messages):
        if len(stage) != n:
            raise ValueError('missing sender or entire step')
        volume = size >> (1 + min(t, 2*levels-1-t))
        partners = [int(stage[i][0].dst) for i in range(n)]
        for i, j in enumerate(partners):
            if partners[j] != i or sum(int(f.size) for f in stage[i]) != volume:
                raise ValueError('asymmetric pair or incorrect per-sender bytes')
        peer.append(partners)
    return messages, peer


def _coordinates(peer, n, levels):
    """Set a separate leaf of origin for each lane's logical hypercube."""
    # Physical leaf zero can be called logical leaf zero independently on
    # each lane. This choice only complements entire logical bit dimensions.
    positions = {lane:lane for lane in range(4)}
    for t in range(2, levels):
        for src, pos in list(positions.items()):
            dst = peer[t][src]
            if dst in positions:
                raise ValueError('missing or repeated leaf dimension')
            positions[dst] = pos | (1 << t)
    for t in range(2, levels):
        for src, dst in enumerate(peer[t]):
            if positions[src] ^ positions[dst] != 1 << t:
                raise ValueError('inconsistent lane coordinates')
            if peer[2*levels-1-t][src] != dst:
                raise ValueError('gather must undo the lane-specific scatter')
    return positions


def certify(flows, n, size):
    """Raise ValueError unless the DAG implements the two-level AllReduce.

    n is a power of two, with four consecutive ranks per leaf. size is the
    per-rank vector size in bytes. Each FP32 element is modeled by its exact
    contributor bitset, compressed into a single contiguous interval per rank.
    """
    if (not _integer(n) or not _integer(size) or n < 4 or n & (n-1)
            or size <= 0 or size % (4*n)):
        raise ValueError('invalid lane count or vector size')
    n, size = int(n), int(size)
    levels = n.bit_length()-1
    messages, peer = _messages(flows, n, size, levels)
    position = _coordinates(peer, n, levels)
    complete = (1 << n)-1
    state = [(0, size, 1 << i) for i in range(n)]
    for t, stage in enumerate(messages):
        next_state = []
        for i, (lo, hi, contrib) in enumerate(state):
            j = peer[t][i]
            left, right, other = state[j]
            if t < levels:
                if (lo, hi) != (left, right) or contrib & other:
                    raise ValueError('wrong shard or repeated input contribution')
                mid = (lo+hi)//2
                # The two low bits are physical lanes. All higher bits
                # belong to this lane's own independent leaf ordering.
                if position[i] & (1 << t):
                    send_lo, send_hi = lo, mid
                    keep_lo, keep_hi = mid, hi
                else:
                    send_lo, send_hi = mid, hi
                    keep_lo, keep_hi = lo, mid
                merged = contrib | other
                if merged.bit_count() != 1 << (t+1):
                    raise ValueError('incomplete reduction')
                next_state.append((keep_lo, keep_hi, merged))
            else:
                if contrib != complete or other != complete or not (hi == left or right == lo):
                    raise ValueError('nonadjacent or incompletely reduced gather')
                send_lo, send_hi = lo, hi
                next_state.append((min(lo, left), max(hi, right), complete))

            cursor = send_lo
            for f in stage[i]:
                end = cursor + int(f.size)
                if not 0 <= cursor < end <= send_hi <= size or cursor % 4 or end % 4:
                    raise ValueError('fragment outside the source interval')
                cursor = end
            if cursor != send_hi:
                raise ValueError('incomplete path partition')
        state = next_state
    if state != [(0, size, complete)] * n:
        raise ValueError('incomplete lane collective')
