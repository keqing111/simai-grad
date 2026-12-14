"""Validate the additional four studies without a simulator, traces, or raw logs."""
from pathlib import Path
import csv
import subprocess
import sys

from src.study import ROOT, sha

BASE = ROOT/'followup'
RECEIPTS = {
    'A': {'collective/runs':206,'collective/holdout':104,'collective/extended':40,
          'collective/mixed':104,'collective/scale':60},
    'C': {'shared/trials':352,'gaps/runs':144,'shared_cap/trials':88},
    'D': {'placement/trials':432,'placement/extra':360,'placement/revisit':96},
    'E': {'moe/runs':392,'moe/budget':48,'moe_fixed/runs':80,'moe_counts/runs':24},
}
CHECKS = (
    'collective_next','collective_next_holdout','collective_mixed','collective_scale',
    'collective_stages','shared_next_audit','gap_prediction_audit','shared_cap_audit',
    'placement_next_audit','moe_next_audit','moe_next_figure','moe_counts_audit',
)
# The count-cost audit also runs the fixed-replica audit, including its choice table.


def manifest(base=BASE):
    return ''.join(f'{sha(file)}  {file.relative_to(base)}\n'
                   for file in sorted(Path(base).rglob('*'))
                   if file.is_file() and file!=base/'SHA256SUMS')


def verify_inventory():
    if manifest()!=(BASE/'SHA256SUMS').read_text():
        raise ValueError('changed followup data or inventory')
    for branch,files in RECEIPTS.items():
        for name,n in files.items():
            with (BASE/(name+'.csv')).open() as f:
                if sum(1 for _ in csv.DictReader(f))!=n:
                    raise ValueError(f'wrong row count in {name}')
        print(branch,sum(files.values()),'simulation records',flush=True)


if __name__=='__main__':
    verify_inventory()
    for name in CHECKS:
        subprocess.run([sys.executable,'-m','src.'+name],check=True,cwd=ROOT)
    verify_inventory()
    total = sum(sum(files.values()) for files in RECEIPTS.values())
    print(f'Verified {total:,} simulation records. Repeated inputs and runs are not independent samples.')
