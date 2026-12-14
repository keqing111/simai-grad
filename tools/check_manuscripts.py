"""Check the manuscripts' experiment tables from a clean repository export."""
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from src.study import ROOT,sha

DATA = ROOT/'evidence'
FILES = {
    'AR': {'ar/probe':294,'ar/runs':378,'ar/combined':199},
    'KV': {'kv/trials':216,'parallel/trials':54,'interference/runs':111},
    'MoE': {'moe/runs':151,'moe/control':48,'qwen/runs':172,'ingress/runs':40}
}
GROUPS = [
    ('ready_ar_audit','rack_risk'),
    ('ready_kv_audit','ready_kv_plot','ready_kv_parallel_audit','ready_kv_parallel_plot','interference'),
    ('ready_moe_audit','ready_moe_limits','ready_moe_fig','ingress_audit'),
    ('expert_trace_audit','expert_witness'),
]


def manifest():
    return ''.join(f'{sha(f)}  {f.relative_to(DATA)}\n' for f in sorted(DATA.rglob('*'))
                   if f.is_file() and f!=DATA/'SHA256SUMS')


def records():
    if manifest()!=(DATA/'SHA256SUMS').read_text():
        raise ValueError('unrecognized data files or changed hashes')
    for name,tables in FILES.items():
        for fname,n in tables.items():
            with (DATA/(fname+'.csv')).open() as file:
                if sum(1 for _ in csv.DictReader(file))!=n:
                    raise ValueError('wrong measurement count '+fname)
        print(name,sum(tables.values()),'network records',flush=True)


def office():
    for name in ('ar','moe','kv'):
        with zipfile.ZipFile(ROOT/'reports/manuscripts'/(name+'.docx')) as z:
            xml = z.read('word/document.xml')
            ET.fromstring(xml)
            if z.testzip() or str(Path.home()).encode() in z.read('word/_rels/document.xml.rels'):
                raise ValueError('incomplete archive '+name)
            counts = [xml.count(x) for x in (b'<m:oMath>',b'<w:tbl>',b'<w:drawing>')]
            if min(counts)<1:
                raise ValueError('missing manuscript elements')
            print(name,'equations, tables and plots:',*counts)


def verify(group):
    for module in group:
        env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        task = subprocess.run([sys.executable,'-m','src.'+module],cwd=ROOT,env=env,
                              text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if task.returncode:
            raise RuntimeError(module+'\n'+task.stdout[-2000:])
        print(module,'OK',flush=True)


if __name__=='__main__':
    records()
    office()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(verify,GROUPS))
    records()
    print('Validated 1,663 primary network records, including calibration and control tests.')
    print('The 270 KV replay checks and two same-tick diagnostics require local raw runs.')
