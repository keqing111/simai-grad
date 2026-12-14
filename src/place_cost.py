"""Measure the pure Python planning CPU time separately from network completions."""
from __future__ import annotations

from statistics import median
from time import process_time_ns

from .place import OUT, SEEDS, assign, batch
from .study import write_csv


def benchmark(repeats=11):
    records = []
    for case, seeds in (("tight", SEEDS), ("scale", SEEDS), ("mixed", range(8211, 8227)),
                        ("holdout", range(8311, 8327))):
        for seed in seeds:
            spec = batch(case, seed)
            methods = ("compact_color", "size_color", "size_guard", "fit_guard")
            times = {method: [] for method in methods}
            for method in methods:
                assign(spec, method)
            for iteration in range(repeats):
                for i in range(len(methods)):
                    method = methods[(i+iteration) % len(methods)]
                    start = process_time_ns()
                    assign(spec, method)
                    times[method].append(process_time_ns() - start)
            for method, values in times.items():
                records.append(dict(case=case, seed=seed, method=method,
                                    repeats=repeats, cpu_median_us=median(values)/1000))
    return records


if __name__ == "__main__":
    write_csv(OUT / "setup_cost.csv", benchmark())
