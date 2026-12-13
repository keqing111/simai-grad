"""Independent 1,024-endpoint test of rack order and two within-class rotations."""
import argparse
import pandas as pd
from .design import project_usage, PROJECT_QUOTA_BYTES
from .layout_audit import contrast
from .shards import BASE, OUT, RULE, evaluate
from .shards_audit import review, SIGNATURE
from .study import parallel, write_csv

SEEDS = range(9101, 9113)
MODES = {64: ('kitor', 'best'), 128: ('plain', 'best', 'auto', 'eight', 'unit')}
PAIRS = ((64, 'kitor', 'best'), (128, 'best', 'auto'),
         (128, 'eight', 'auto'), (128, 'unit', 'auto'),
         (128, 'best', 'unit'), (128, 'plain', 'auto'))
TABLE = OUT / 'shards_holdout.csv'
EFFECTS = OUT / 'shards_holdout_effects.csv'


def design():
    return [(128, 8, k, seed, method) for seed in SEEDS
            for k, modes in MODES.items() for method in modes]


def contrasts(d):
    return pd.DataFrame([dict(count=k, **contrast(d[d['count']==k], base, target, RULE, RULE))
                         for k, base, target in PAIRS])


def checked(raw=False, plans=False, write=False):
    d = pd.read_csv(TABLE, float_precision='round_trip')
    review(d, design(), raw=raw, plan=plans)
    effects = contrasts(d)
    if write:
        if not raw:
            raise ValueError('recheck the raw completions before publishing')
        write_csv(EFFECTS, effects.to_dict('records'))
    pd.testing.assert_frame_equal(effects, pd.read_csv(EFFECTS, float_precision='round_trip'),
                                  check_exact=True)
    return d, effects


def simulate(workers):
    jobs = design()
    if not 1 <= workers <= len(jobs):
        raise ValueError('invalid worker count')
    # Upper estimate for 20 steps including up to four paths per sender.
    if project_usage() + len(jobs)*20*1024*4*512 > PROJECT_QUOTA_BYTES:
        raise ValueError('insufficient workspace quota')
    partial = BASE / 'holdout-progress.csv'
    parallel(jobs, evaluate, workers, partial)
    d = pd.read_csv(partial, float_precision='round_trip')
    review(d, jobs)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    write_csv(TABLE, d.to_dict('records'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true', help='run SimAI and verify all event logs')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--raw', action='store_true', help='verify previously generated logs')
    p.add_argument('--plans', action='store_true', help='regenerate every QP input offline')
    args = p.parse_args()
    if args.run:
        simulate(args.workers)
    d, effects = checked(raw=args.run or args.raw, plans=args.plans, write=args.run)
    print(len(d), 'records,', len(d.drop_duplicates(SIGNATURE)), 'inputs,',
          d.qps.sum(), 'QPs,', d.checked.sum(), 'cross-rack routes')
    print(effects[['count','base','target','gain','lo','hi','wins','ties','losses']].to_string(index=False))


if __name__ == '__main__':
    main()
