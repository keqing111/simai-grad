"""Run SimAI in an isolated tree, then compare the output against published receipts."""
from __future__ import annotations
import argparse
import csv
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from src import evidence,receipts
from src.design import plan,PROJECT_QUOTA_BYTES
from src.evaluate import groups
from src.real import traces
from src.lab import ROOT,SIMAISRC
from src.study import sha

PROFILES=('pilots','full')


def tags(profile):
    if profile not in PROFILES:raise ValueError('unknown profile')
    if profile=='pilots':return set(evidence.PILOTS)|{'pilot_ark'}
    return set(evidence.expected())


def invocation(args):
    return args if args[0]=='bash' else [sys.executable,*args]


def stages(profile,workers):
    """Module calls are deliberately serial. SimAI trials within a group are independent."""
    todo=tags(profile)
    if not 1<=workers<=16:raise ValueError('choose 1 to 16 workers')
    w=['--workers',str(workers)]
    if profile=='full':yield ['-m','tools.traces']
    yield ['bash','tools/native_smoke.sh']
    yield ['-m','src.pilots',*w]
    yield ['-m','src.study','--tag','pilot_ark','--seeds','71','72','73','--rates','1','5','15','25','30',
           '--count','384','--scale','256','--audit',*w]
    yield ['-m','src.baseline','pilots','pilot_ark']
    if profile=='pilots':
        yield ['-m','src.receipts','--write','--tags',*sorted(todo)]
        return
    yield ['-m','src.study','--tag','paper',*w]
    yield ['-m','src.baseline','paper']
    yield ['-m','src.timeline']
    for tag,group in groups.items():
        limit=max(x.hosts for x in group.specs)
        cap=2 if limit>1024 else 6 if limit>512 else 12 if limit>256 else 16
        args=['--workers',str(min(workers,cap))]
        if tag in plan:cmd=['src.design',tag]
        elif tag in traces:cmd=['src.real',tag]
        elif tag in {'neighbors','fair'}:cmd=['src.'+tag]
        else:cmd=['src.release','--tag',tag]
        yield ['-m',*cmd,*args]
        yield ['-m','src.evaluate',tag,'--raw']
    yield ['-m','src.trace_audit']
    yield ['-m','src.cache_ties','--run',*w]
    yield ['-m','src.diagnostics','primary','unscaled16','unscaled64','largefull','neighbors','factorial']
    for tag in ('probe','mixed','step'):
        yield ['-m','src.'+tag,*w]
    yield ['-m','src.extras','probe','mixed']
    yield ['-m','src.cases','--collect']
    yield ['-m','src.cases']
    yield ['-m','src.fidelity']
    yield ['-m','src.release']
    yield ['-m','src.interaction']
    yield ['-m','src.receipts','--write']
    yield ['-m','src.factors']
    yield ['-m','src.evidence','--make-manifest','--raw-repeat']
    yield ['-m','src.closure','--raw']
    yield ['-m','src.explorer']
    yield ['-m','src.report']


def isolated(profile,root=ROOT):
    tags(profile)
    base=root/'runs'/'replica'/profile
    if base.resolve()!=base:raise ValueError('replica path must not contain symlinks')
    for folder in ('results','reports','runs'):
        path=base/folder
        if path.is_symlink():raise ValueError('output path must not be a symlink')
        path.mkdir(parents=True,exist_ok=True)
    for folder in ('src','tools'):
        files={p.name:p for p in (root/folder).iterdir() if p.is_file() and p.suffix in
               {'.py','.inc','.h','.css','.html','.sh'}}
        target=base/folder
        if target.exists():
            if target.is_symlink() or {k:sha(v) for k,v in files.items()}!={
                    p.name:sha(p) for p in target.iterdir() if p.is_file()}:
                raise ValueError(f'{folder} changed. Move the old replica aside before re-running.')
        else:
            target.mkdir()
            for name,p in files.items():shutil.copy2(p,target/name)
    link=base/'bin'
    if not link.exists():link.symlink_to(root/'bin',target_is_directory=True)
    if link.resolve()!=(root/'bin').resolve():raise ValueError('different bin directory')
    return base


def compare(reference,local,names,fields=receipts.FIELDS):
    total=0
    for tag in sorted(names):
        def read(folder):
            with (folder/(tag+'.csv')).open() as f:rows=list(csv.DictReader(f))
            data={x['trial']:x for x in rows}
            if not data or len(data)!=len(rows):raise ValueError(f'{tag} empty or duplicate trial')
            return data
        a,b=read(reference),read(local)
        if a.keys()!=b.keys():raise ValueError(f'{tag} trial set')
        for trial,x in a.items():receipts.match(x,b[trial],fields=fields)
        total+=len(a)
    return total


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('profile',choices=PROFILES)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--list',action='store_true',help='Print module calls without executing.')
    a=p.parse_args()
    commands=list(stages(a.profile,a.workers))
    if a.list:
        for args in commands:print(shlex.join(invocation(args)))
        return
    if not all((ROOT/'bin'/exe).is_file() for exe in ('SimAIReplay','AstraSimNetwork')):
        raise FileNotFoundError('Build SimAI with tools/build.sh first.')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONHASHSEED='0',
             SIMAI_SOURCE=str(SIMAISRC))
    env.pop('PYTHONPATH',None)
    if a.profile=='full':
        evidence.check_manifest()
        for mode in ('','--mixed','--comparison','--step','--fair','--release','--netkv'):
            subprocess.run([sys.executable,'tools/build_probe.py']+([mode] if mode else []),
                           cwd=ROOT,env=env,check=True)
    names=tags(a.profile)
    expected=sum(receipts.verify(t) for t in names)
    base=isolated(a.profile)
    for args in commands:
        used=int(subprocess.check_output(['du','-s','-B1',str(ROOT.parent)]).split()[0])
        if used>=PROJECT_QUOTA_BYTES:raise ValueError('project quota reached')
        print('>>',shlex.join(args),flush=True)
        subprocess.run(invocation(args),cwd=base,env=env,check=True)
    count=compare(receipts.PUBLISHED,base/'results/receipts',names)
    if count!=expected:raise ValueError('inconsistent trial coverage')
    if a.profile=='full':
        extra=compare(ROOT/'results',base/'results',{'cache_ties'},
                      fields=receipts.FIELDS+('parent_sha','run_sha','min_tied'))
        print('Matched',extra,'additional minimum-byte controls.')
    print('Independent SimAI replay matched',count,'published inputs, byte counts, QP and PFC logs.')


if __name__=='__main__':main()
