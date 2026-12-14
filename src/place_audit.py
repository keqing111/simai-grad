"""Audit all placement inputs and per-job timings, then recompute paired contrasts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
from statistics import mean

from .diagnostics import read
from .evaluate import check_run
from .lab import render
from .place import (BOUNDARY_ITEMS, EXTRA_ITEMS, HOLDOUT_ITEMS, ITEMS, OUT, RANKS, ROUNDS, assign, batch,
                    directory, report, ring_edges, traffic)
from .study import digest, sha, write_csv

TIMES = ("avg_us", "old_us", "new_us", "worst_us")
PROXIES = ("overloaded", "peak_degree", "shared_ports_step0")
PAIRS = (("compact_ecmp", "compact_color"), ("compact_ecmp", "size_ecmp"),
         ("compact_color", "degree_color"), ("compact_guard", "degree_guard"),
         ("degree_color", "size_color"), ("degree_guard", "size_guard"),
         ("compact_color", "compact_guard"), ("degree_color", "degree_guard"),
         ("size_color", "size_guard"), ("size_guard", "fit_guard"),
         ("compact_ecmp", "fit_guard"), ("compact_color", "fit_guard"),
         ("degree_color", "fit_guard"), ("size_color", "fit_guard"),
         ("compact_guard", "fit_guard"), ("degree_guard", "fit_guard"),
         ("mirror_guard", "fit_guard"), ("binary_guard", "fit_guard"),
         ("binary_guard", "countplace_guard"), ("binary_guard", "fit_count"),
         ("countplace_guard", "fit_guard"), ("fit_count", "fit_guard"))


def require(test, msg):
    if not test:
        raise ValueError(msg)


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def durations(row):
    return tuple(map(int, row["finish_ns"].split()))


@lru_cache(None)
def state(case, seed):
    return batch(case, seed)


def layout_check(spec, method):
    groups, mapping = assign(spec, method)
    old = len(spec.residents)
    require(groups[:old] == spec.residents, "moved an incumbent")
    idle = {v for row in spec.idle for v in row}
    hosts = {v for row in groups for v in row}
    require(len(hosts) == len(groups)*RANKS and all(len(g) == RANKS for g in groups),
            "duplicate or missing endpoints")
    new_edges = ring_edges(groups[old:])
    require(all(v in idle for g in groups[old:] for v in g)
            and len({a for _, a, b in new_edges}) == len(new_edges) == 2*(len(groups)-old)
            and all(len({v//8 for v in g}) == 2 for g in groups[old:]),
            "must allocate disjoint idle rack pairs")
    edges = ring_edges(groups)
    count = Counter(a for j, a, b in edges)
    bound = spec.fabric.spines
    if not method.endswith("ecmp"):
        require(set(mapping) == set(edges) and all(0 <= k < bound for k in mapping.values()),
                "incomplete path decisions")
    if method.endswith("color") and max(count.values()) <= bound:
        require(len({(a, k) for (j, a, b), k in mapping.items()}) == len(edges)
                and len({(b, k) for (j, a, b), k in mapping.items()}) == len(edges),
                "failed to isolate a colorable graph")
    return count


def raw_check(spec, row, flows):
    case, seed, method = row["case"], row["seed"], row["method"]
    work = directory(case, seed, method)
    obj = json.loads((work / "manifest.json").read_text())
    require(obj["parameters"]["options"] == {"audit": True}
            and obj["parameters"]["topology"] == digest(spec.fabric.topology()),
            f"settings {work}")
    receipt = check_run(work, row, paths=True)
    rows = read(work)
    prev = defaultdict(int)
    for r, f in zip(rows, flows, strict=True):
        if f.path >= 0:
            require(f.path == r["observed"], f"wrong path {work}")
        require((r["path"] >= 0) == (f.src//8 != f.dst//8), f"wrong locality {work}")
        t = prev[f.job, f.step-1] if f.step else spec.starts[f.job]
        require(t == r["ready_ns"], f"round without barrier {work}")
        key = f.job, f.step
        prev[key] = max(prev[key], r["finish_ns"])
    for k, v in report(spec, rows).items():
        require(v == row[k], f"wrong {k} {work}")
    return receipt


def load_trials(path, expected, raw):
    trials = {}
    binary = set()
    for rec in records(path):
        row = {k: (v if k in ("case", "method", "policy", "input_sha", "finish_ns")
                   else float(v) if "." in v or "e" in v else int(v)) for k, v in rec.items()}
        case, seed, method = key = (row["case"], row["seed"], row["method"])
        require(key not in trials, f"duplicate {key}")
        trials[key] = row
        spec = state(case, seed)
        old = len(spec.residents)
        n = len(spec.sizes)
        ns = durations(row)
        require(len(ns) == n and min(ns) > 0, f"bad job times {key}")
        times = (mean(ns), mean(ns[:old]), mean(ns[old:]), max(ns))
        require(all(row[k] == v / 1000 for k, v in zip(TIMES, times)), f"job summary {key}")
        count = layout_check(spec, method)
        require(row["overloaded"] == sum(x > spec.fabric.spines for x in count.values())
                and row["peak_degree"] == max(count.values()), f"degree {key}")
        # Cross-rack volume is fixed before selecting any rack pairs.
        cross = sum(spec.sizes[j] for j, _, _ in ring_edges(spec.residents))
        cross += 2 * sum(spec.sizes[old:])
        require(row["n"] == n*RANKS*ROUNDS and row["bytes"] == ROUNDS*sum(spec.sizes)
                and row["cross_bytes"] == ROUNDS*cross//RANKS, f"unpaired bytes {key}")
        flows = traffic(spec, method)
        require(row["policy"] == ("ecmp" if method.endswith("ecmp") else "fixed")
                and row["input_sha"] == digest(render(spec.fabric, flows)),
                f"policy or input differs {key}")
        if raw:
            receipt = raw_check(spec, row, flows)
            require(receipt["observed"] == ROUNDS*sum(count.values()), f"cross QP count {key}")
            binary.add(receipt["executable"])
    require(set(trials) == set(expected), f"missing or extra trial in {path}")
    return trials, binary


def pct(ref, alt):
    return 100*(ref-alt)/ref


def contrasts(case, seeds, trials, base, candidate):
    pairs = [(trials[case, s, base], trials[case, s, candidate]) for s in seeds]
    changes = [pct(a["avg_us"], b["avg_us"]) for a, b in pairs]
    rec = dict(case=case, base=base, candidate=candidate, seeds=len(seeds),
               wins=sum(v > 0 for v in changes), ties=changes.count(0),
               losses=sum(v < 0 for v in changes))
    for k in TIMES:
        rec[k.removesuffix("_us") + "_gain_pct"] = mean(pct(a[k], b[k]) for a, b in pairs)
    rec.update(min_gain_pct=min(changes), max_gain_pct=max(changes))
    jobs = []
    for seed, (a, b) in zip(seeds, pairs):
        spec = state(case, seed)
        jobs.extend((x, y, j < len(spec.residents), spec.sizes[j] == 2**18)
                    for j, (x, y) in enumerate(zip(durations(a), durations(b))))
    rec.update(jobs=len(jobs), slower=sum(y > x for x, y, old, small in jobs),
               hurt10=sum(10*y > 11*x for x, y, old, small in jobs),
               hurt10_old=sum(old and 10*y > 11*x for x, y, old, small in jobs),
               new_short=sum(not old and small for x, y, old, small in jobs),
               hurt10_new_short=sum(not old and small and 10*y > 11*x for x, y, old, small in jobs),
               worst_individual_loss_pct=max(0, max(-pct(x, y) for x, y, old, small in jobs)))
    return rec


def aggregate(trials):
    sums, pairs = [], []
    for case in dict.fromkeys(key[0] for key in trials):
        by_method = defaultdict(list)
        for (c, seed, m), row in trials.items():
            if c == case:
                by_method[m].append(row)
        for method, rows in by_method.items():
            sums.append(dict(case=case, method=method, seeds=len(rows),
                             **{k: mean(r[k] for r in rows) for k in (*TIMES, *PROXIES)}))
        for a, b in PAIRS:
            if a in by_method and b in by_method:
                seeds = sorted(r["seed"] for r in by_method[a])
                pairs.append(contrasts(case, seeds, trials, a, b))
    return {"means.csv": sums, "pairs.csv": pairs}


def table(rows):
    return [{k: f"{v:.6f}" if isinstance(v, float) else str(v) for k, v in r.items()} for r in rows]


def audit(raw=False, write=False, holdout=False):
    require(not write or raw, "writing evidence requires --raw")
    inputs = {"holdout.csv": HOLDOUT_ITEMS} if holdout else {
        "trials.csv": ITEMS, "extra.csv": EXTRA_ITEMS, "boundary.csv": BOUNDARY_ITEMS}
    trials, binary = {}, set()
    prefix = "holdout_" if holdout else ""
    for name, expected in inputs.items():
        rows, hashes = load_trials(OUT / name, expected, raw)
        trials.update(rows)
        binary.update(hashes)
    tables = {prefix+k: v for k, v in aggregate(trials).items()}
    if raw:
        require(len(binary) == 1, "different backends")
    result = dict(trials=len(trials), qp=sum(x["n"] for x in trials.values()),
                  bytes=sum(x["bytes"] for x in trials.values()),
                  cross_qp=sum(ROUNDS*sum(layout_check(state(c, s), m).values())
                               for c, s, m in trials))
    path = OUT / (prefix + "audit.json")
    if write:
        for name, rows in tables.items():
            write_csv(OUT / name, table(rows))
        result["backend_sha256"] = next(iter(binary))
        result["sha256"] = {p: sha(OUT / p) for p in (*inputs, *tables)}
        path.write_text(json.dumps(result, indent=2) + "\n")
    saved = json.loads(path.read_text())
    require(all(result[k] == saved[k] for k in result)
            and (not raw or saved["backend_sha256"] in binary), "audit totals")
    for name in (*inputs, *tables):
        require(sha(OUT / name) == saved["sha256"][name], f"changed {name}")
    for name, rows in tables.items():
        require(records(OUT / name) == table(rows), f"unreproducible {name}")
    return saved


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--holdout", action="store_true")
    args = p.parse_args()
    print(json.dumps(audit(args.raw, args.write, args.holdout), indent=2))
