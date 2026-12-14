"""Verify the five studies from tracked files, including controller equivalence."""
import csv
import subprocess
import sys
from src.study import ROOT, sha

BASE = ROOT/'studies'
COUNTS = {
    'A': {'pressure/runs':512},
    'B': {'prefix/runs':144,'live/runs':216,'live/extra':72},
    'C': {'protect/trials':588},
    'D': {'place/trials':432,'place/extra':336,'place/boundary':352,'place/holdout':128},
    'E': {'moebudget/primary-runs':472,'moebudget/paced-runs':480,'moebudget/scale-runs':72},
}


def check_files():
    lines = (BASE/'SHA256SUMS').read_text().splitlines()
    expected = [line.split('  ',1) for line in lines]
    actual = sorted(p for p in BASE.rglob('*') if p.is_file() and p!=BASE/'SHA256SUMS')
    if [str(p.relative_to(BASE)) for p in actual]!=[name for _,name in expected]:
        raise ValueError('changed inventory of study files')
    for (digest,name),path in zip(expected,actual,strict=True):
        if sha(path)!=digest:
            raise ValueError('changed study file '+name)
    for key,files in COUNTS.items():
        for name,count in files.items():
            with (BASE/(name+'.csv')).open() as f:
                if sum(1 for _ in csv.DictReader(f))!=count:
                    raise ValueError('wrong trial count '+name)
        print(key,sum(files.values()),'policy records')
    print(len(actual),'verified files',flush=True)


if __name__=='__main__':
    check_files()
    for args in (('src.recheck','--check'),('src.endpoint_probe',),('src.place_audit',),
                 ('src.place_audit','--holdout'),('src.place_fast',),('src.protect_audit',),
                 ('src.protect_plot','--check'),('src.moebudget_audit',)):
        subprocess.run([sys.executable,'-m',*args],check=True,cwd=ROOT)
    print('Verified 3,804 policy records and 36 single-path controls. Online replay is separate.')
