"""Admission of ring groups on a fragmented Clos. Timings come from SimAIReplay."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from itertools import combinations, product
from statistics import mean

from .diagnostics import read
from .lab import Fabric, ROOT
from .pilots import allreduce
from .study import execute, parallel, rng

RAW = ROOT / "runs/place"
OUT = ROOT / "studies/place"
# Case: racks, admitted jobs, spines
CASES = {"tight": (16, 6, 2), "scale": (32, 12, 2), "spare": (16, 4, 2),
         "full": (16, 8, 2), "equal": (16, 6, 2), "wide": (16, 6, 4)}
SEEDS = tuple(range(7311, 7319))
METHODS = ("compact_ecmp", "compact_color", "degree_color", "size_color",
           "compact_guard", "degree_guard", "size_guard", "fit_guard", "size_ecmp")
ITEMS = tuple(product(CASES, SEEDS, METHODS))
EXTRA_CASES = ("pinned", "uneven", "jitter")
EXTRA_METHODS = tuple(m for m in METHODS if not m.endswith("ecmp"))
EXTRA_ITEMS = tuple(product(EXTRA_CASES, range(8111, 8127), EXTRA_METHODS))
BOUNDARY_CASES = ("mixed", "heavy")
CONTROLS = ("mirror_guard", "binary_guard")
CONTROL_ITEMS = tuple(product(EXTRA_CASES, range(8111, 8127), CONTROLS))
BOUNDARY_ITEMS = CONTROL_ITEMS + tuple(product(BOUNDARY_CASES, range(8211, 8227),
                                                EXTRA_METHODS + ("binary_guard",)))
HOLDOUT_METHODS = ("compact_color", "degree_color", "size_color", "size_guard",
                   "binary_guard", "fit_guard", "countplace_guard", "fit_count")
HOLDOUT_ITEMS = tuple(product(("holdout",), range(8311, 8327), HOLDOUT_METHODS))
RANKS = 8
ROUNDS = 2 * (RANKS - 1)


@dataclass(frozen=True)
class Batch:
    fabric: Fabric
    residents: tuple[tuple[int, ...], ...]
    idle: tuple[tuple[int, ...], ...]
    sizes: tuple[int, ...]
    starts: tuple[int, ...]
    flip: tuple[tuple[int, int, int], ...]


def flip_components(edges, seed):
    """Relabel independent old path components, preserving isolated directed ports."""
    connected = defaultdict(list)
    for edge in edges:
        j, a, b = edge
        connected["up", a].append(edge)
        connected["down", b].append(edge)
    coins = rng(seed, 313)
    seen, flip = set(), []
    for edge in edges:
        if edge in seen:
            continue
        switch = coins.integers(2)
        stack = [edge]
        while stack:
            e = stack.pop()
            if e in seen:
                continue
            seen.add(e)
            if switch:
                flip.append(e)
            stack.extend(connected["up", e[1]])
            stack.extend(connected["down", e[2]])
    return tuple(flip)


def batch(case, seed):
    same_shape = case in BOUNDARY_CASES or case == "holdout"
    shape = "tight" if case in EXTRA_CASES + BOUNDARY_CASES else case
    leaves, admitted, spines = CASES["scale" if case == "holdout" else shape]
    fab = Fabric(leaves=leaves, per_leaf=8, spines=spines)
    # Shuffle GPU IDs too. Only rack membership, not host numbering, encodes load.
    layout = rng(seed, 310)
    slots = [list(map(int, layout.permutation(8) + 8 * r)) for r in range(leaves)]
    order = list(map(int, layout.permutation(leaves)))
    low, high = order[:leaves//2], order[leaves//2:]
    old = []

    def take(group, counts):
        width = len(counts)
        for start in range(0, len(group), width):
            allocation = sorted(zip(group[start:start+width], counts))
            old.append(tuple(slots[r].pop() for r, n in allocation for _ in range(n)))

    if same_shape:
        for i, r in enumerate(low):
            take([r, high[i], high[(i+1) % len(high)]], (4, 2, 2))
    elif case in ("uneven", "jitter"):
        take(low[:4], (2, 6))
        take(low[4:], (4, 4))
        take(high, (3, 1, 3, 1))
        # A second partition, maintaining the intended per-rack residuals.
        for parity in (0, 1):
            part = high[parity::2]
            layout.shuffle(part)
            high[parity::2] = part
        take(high, (3, 1, 3, 1))
    else:
        take(low, (4, 4))
        take(high, (2, 2, 2, 2))
        layout.shuffle(high)
        take(high, (2, 2, 2, 2))
    layout.shuffle(old)

    def sizes(count, stream):
        if case == "equal":
            return (2**20,) * count
        payloads = [2**18, 2**20] * (count//2)
        if case in ("heavy", "holdout") and stream == 312:
            small = count//6
            payloads = [2**18]*small + [2**20]*(count-small)
        return tuple(map(int, rng(seed, stream).permutation(payloads)))

    flip = ()
    if case in EXTRA_CASES:
        coins = rng(seed, 313)
        flip = tuple(e for e in ring_edges(old) if e[1] in low and coins.integers(2))
    elif same_shape:
        flip = flip_components(ring_edges(old), seed)
    starts = (0,) * (len(old) + admitted)
    if case in ("jitter", "holdout"):
        starts = tuple(map(int, rng(seed, 314).integers(100001, size=len(starts))))
    return Batch(fab, tuple(old), tuple(map(tuple, slots)),
                 sizes(len(old), 311) + sizes(admitted, 312), starts, flip)


def ring_edges(groups):
    """List of directed inter-rack edges keyed by (job, source rack, target rack)."""
    return [(j, x//8, y//8) for j, g in enumerate(groups)
            for x, y in zip(g, g[1:] + g[:1]) if x//8 != y//8]


def matching(neighbors):
    """One perfect matching via layered augmenting paths on a regular bipartite graph."""
    n = len(neighbors)
    left = [n] * n
    right = [n] * n
    inf = n + 1
    while n in left:
        d = [inf if v != n else 0 for v in left] + [inf]
        queue = deque(u for u in range(n) if d[u] == 0)
        while queue:
            u = queue.popleft()
            if d[u] < d[n]:
                for v in neighbors[u]:
                    if d[right[v]] == inf:
                        d[right[v]] = d[u] + 1
                        queue.append(right[v])

        def augment(u):
            if u == n:
                return True
            for v in neighbors[u]:
                if d[right[v]] == d[u] + 1 and augment(right[v]):
                    left[u], right[v] = v, u
                    return True
            d[u] = inf
            return False

        if d[n] == inf:
            raise ValueError("no perfect matching")
        for u in range(n):
            if left[u] == n:
                augment(u)
    return left


def coloring(edges, racks, spines):
    """MonkeyTree §5.4. Fill holes with dummy edges, then peel maximum matchings."""
    out, inc = Counter(a for _, a, b in edges), Counter(b for _, a, b in edges)
    delta = max((*out.values(), *inc.values()), default=0)
    graph = defaultdict(deque)
    for e in edges:
        graph[e[1:]].append(e)

    def holes(count):
        return (a for a in range(racks) for _ in range(delta - count[a]))

    for a, b in zip(holes(out), holes(inc)):
        graph[a, b].append(None)
    paths = {}
    for color in range(delta):
        neighbors = [[b for b in range(racks) if graph.get((a, b))] for a in range(racks)]
        for a, b in enumerate(matching(neighbors)):
            e = graph[a, b].popleft()
            if e is not None:
                paths[e] = color % spines
    if len(paths) != len(edges):
        raise ValueError("duplicate or lost directed ring edge")
    return paths


def locality(free, need):
    """MonkeyTree §6.1's locality-aware scheduler, stable rack-ID tie break."""
    chosen = []
    while need:
        fitting = [a for a in free if len(free[a]) >= need]
        if fitting:
            a = min(fitting, key=lambda r: (len(free[r]), r))
        elif free:
            a = min(free, key=lambda r: (-len(free[r]), r))
        else:
            raise ValueError("insufficient slots")
        take = min(len(free[a]), need)
        chosen.extend(free[a][:take])
        need -= take
        free[a] = free[a][take:]
        if not free[a]:
            del free[a]
    return tuple(chosen)


def guarded(old, sizes, spines):
    """Price a new edge against already pinned rings. One new job per rack at most."""
    up, down = defaultdict(list), defaultdict(list)
    for (j, a, b), k in old.items():
        up[a, k].append(sizes[j])
        down[b, k].append(sizes[j])

    def route(j, a, b):
        def cost(k):
            # All groups have the same number of ranks and rounds; size is
            # proportional to each cross-rack transfer's bytes.
            x = sum(min(sizes[j], v) for v in up.get((a, k), ()))
            y = sum(min(sizes[j], v) for v in down.get((b, k), ()))
            return max(x, y), x+y, k
        return min(cost(k) for k in range(spines))
    return route


def assign(spec, method):
    if method not in METHODS + CONTROLS + HOLDOUT_METHODS:
        raise ValueError(method)
    alloc, route = method.split("_")
    f = spec.fabric
    free = dict(enumerate(spec.idle))
    ids = list(range(len(spec.residents), len(spec.sizes)))
    if alloc in ("size", "fit", "mirror", "binary", "countplace"):
        ids.sort(key=lambda j: -spec.sizes[j])
    positions = dict(enumerate(spec.residents))
    old = ring_edges(spec.residents)
    degree = Counter(a for j, a, b in old)
    pins = coloring(old, f.leaves, f.spines) if route in ("guard", "count") else {}
    if route in ("guard", "count"):
        for edge in spec.flip:
            pins[edge] = 1 - pins[edge]
    count_price = guarded(pins, (1,) * len(spec.sizes), f.spines)
    byte_price = guarded(pins, spec.sizes, f.spines)
    price = count_price if alloc in ("binary", "countplace") else byte_price
    spine_price = count_price if alloc == "binary" or route == "count" else byte_price
    reuse = {tuple(sorted({v//8 for v in hosts})) for hosts in spec.residents}

    def greedy_key(ab):
        a, b = ab
        if alloc == "mirror":
            return sorted((degree[a], degree[b])), ab not in reuse, a, b
        return sorted((degree[r], r) for r in ab)

    def pair_cost(j, a, b):
        excess = sum(max(0, degree[r]+1-f.spines) for r in (a, b))
        x, y = price(j, a, b), price(j, b, a)
        return excess, max(x[0], y[0]), x[1]+y[1], a, b

    for j in ids:
        if alloc == "compact":
            positions[j] = locality(free, RANKS)
        else:
            pairs = ((a, b) for a, b in combinations(free, 2) if len(free[a])+len(free[b]) == RANKS)
            if alloc in ("fit", "binary", "countplace"):
                a, b = min(pairs, key=lambda ab: pair_cost(j, *ab))
            else:
                a, b = min(pairs, key=greedy_key)
            positions[j] = free.pop(a) + free.pop(b)
    # Release times and submission order are fixed by immutable job ID.
    groups = tuple(positions[j] for j in range(len(spec.sizes)))
    edges = ring_edges(groups)
    if route == "color":
        pins = coloring(edges, f.leaves, f.spines)
    elif route in ("guard", "count"):
        for j, a, b in edges[len(old):]:
            pins[j, a, b] = spine_price(j, a, b)[2]
    return groups, pins


def traffic(spec, method):
    groups, paths = assign(spec, method)
    flows = []
    for j, hosts in enumerate(groups):
        for flow in allreduce(hosts, spec.sizes[j], "ring", job=j, start=spec.starts[j]):
            key = j, flow.src//8, flow.dst//8
            flows.append(replace(flow, path=paths.get(key, -1)))
    return flows


def report(spec, rows):
    old = len(spec.residents)
    ns = [0] * len(spec.sizes)
    cross, degree, load = 0, Counter(), Counter()
    for r in rows:
        j = r["job"]
        ns[j] = max(ns[j], r["finish_ns"] - spec.starts[j])
        a, b = r["src"]//8, r["dst"]//8
        if a != b:
            cross += r["bytes"]
            if r["step"] == 0:
                degree[a] += 1
                load["up", a, r["observed"]] += 1
                load["down", b, r["observed"]] += 1
    return dict(avg_us=mean(ns)/1000, old_us=mean(ns[:old])/1000, new_us=mean(ns[old:])/1000,
                worst_us=max(ns)/1000, finish_ns=" ".join(map(str, ns)),
                cross_bytes=cross, overloaded=sum(n > spec.fabric.spines for n in degree.values()),
                peak_degree=max(degree.values()), shared_ports_step0=sum(n > 1 for n in load.values()))


def directory(case, seed, method):
    return RAW / f"{case}-{seed}-{method}"


def trial(case, seed, method):
    spec = batch(case, seed)
    work = directory(case, seed, method)
    policy = "ecmp" if method.endswith("ecmp") else "fixed"
    data = execute(work, spec.fabric, traffic(spec, method), policy, seed, audit=True)
    return dict(case=case, seed=seed, method=method, policy=policy,
                **report(spec, read(work)), **data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--extra", action="store_true")
    group.add_argument("--boundary", action="store_true")
    group.add_argument("--holdout", action="store_true")
    args = p.parse_args()
    items, name = ITEMS, "trials"
    if args.extra:
        items, name = EXTRA_ITEMS, "extra"
    elif args.boundary:
        items, name = BOUNDARY_ITEMS, "boundary"
    elif args.holdout:
        items, name = HOLDOUT_ITEMS, "holdout"
    parallel(items, trial, args.workers, OUT / (name + ".csv"))
