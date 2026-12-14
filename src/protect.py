"""Generate reproducible paired traffic for the packet-level train/KV isolation study."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace

from .lab import Fabric, ROOT, render
from .mixed import BINARY, Mix, shared_inputs
from .protect_build import EXE
from .study import digest, execute, parallel

OUT = ROOT / 'studies/protect'
RAW = ROOT / 'runs/protect'
FAB = Fabric(8, 8, 4)
SEEDS = tuple(range(16401, 16407))
CASES = ((2, 55), (1, 55), (2, 75), (2, 35), (1, 75), (1, 35))
POLICIES = ('shared', 'pin', 'static', 'idle', 'fit', 'fit-rack')
REFS = ('iso-shared', 'iso-pin')


def trials():
    # Controls precede all KV sends and use identical train QP IDs, bytes,
    # paths and compute gaps at all loads. Reuse them across the three rates.
    return [(jobs, rate, seed, p) for jobs, rate in CASES for seed in SEEDS
            for p in ((REFS if rate == 55 else ()) + POLICIES)]


def setup(jobs, rate, seed, policy):
    if (jobs, rate, seed, policy) not in trials():
        raise ValueError('outside the registered design')
    work = RAW / f'j{jobs}-r{rate}-s{seed}-{policy}'
    mix = Mix(jobs=jobs, n=288, scale=512, load=rate / 100, train_bytes=2**20, iters=28)
    if policy in REFS:
        mix = replace(mix, shift_ns=2_000_000_000)
    flows = shared_inputs(mix, seed)
    if policy in ('shared', 'iso-shared'):
        return work, mix, flows, BINARY, 'known-joint+social'
    guard = policy.removeprefix('iso-').split('-')[0]
    decoder = 'rack' if policy == 'fit-rack' else 'joint'
    return work, mix, flows, EXE, f'{guard}-{decoder}+social'


def packet_run(jobs, rate, seed, policy):
    work, mix, flows, binary, mode = setup(jobs, rate, seed, policy)
    record = execute(work, FAB, flows, mode, seed, binary=binary, audit=True, timeout=600)
    if record['input_sha'] != digest(render(FAB, flows)):
        raise ValueError(f'changed input in {work}')
    return dict(**asdict(mix), seed=seed, policy=policy, mode=mode,
                input_sha=record['input_sha'], elapsed_s=record['elapsed_s'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=3, choices=range(1, 4))
    args = parser.parse_args()
    if not EXE.exists():
        parser.error('Run python3 -m src.protect_build first')
    parallel(trials(), packet_run, args.workers, RAW / 'completed.csv')
