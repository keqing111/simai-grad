"""Workload inputs and integrity checks for the SimAI packet backend."""
from __future__ import annotations
import os
import csv
from dataclasses import dataclass
from pathlib import Path
import subprocess
import hashlib

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / 'bin/SimAIReplay'
SIMAISRC = Path(os.environ.get('SIMAI_SOURCE', ROOT.parent/'SimAI-clean')).resolve()


@dataclass(frozen=True)
class Offer:
    """Eligible decoder, effective uncached KV bytes and supplied delay estimate."""
    dst: int
    size: int
    penalty_ns: int = 0


@dataclass(frozen=True)
class Flow:
    start_ns: int
    src: int
    dst: int
    size: int
    path: int = -1
    job: int = -1
    step: int = 0
    gap_ns: int = 0
    offers: tuple[Offer, ...] = ()


@dataclass(frozen=True)
class Fabric:
    leaves: int = 2
    per_leaf: int = 8
    spines: int = 4
    edge: int = 100
    trunk: int = 100
    latency_ns: int = 500
    slow_hosts: tuple[int, ...] = ()
    slow_links: tuple[tuple[int, int], ...] = ()
    reduced: int = 50

    @property
    def hosts(self):
        return self.leaves * self.per_leaf

    def topology(self):
        h, l, s = self.hosts, self.leaves, self.spines
        if min(l, s, self.per_leaf, self.latency_ns) < 1 or max(s+self.per_leaf, l)>128 or h>65535:
            raise ValueError('unsupported fabric size')
        edges = [(i,h+i//self.per_leaf,self.reduced if i in self.slow_hosts else self.edge) for i in range(h)]
        edges += [(h+j,h+l+k,self.reduced if (j,k) in self.slow_links else self.trunk)
                  for j in range(l) for k in range(s)]
        if any(r not in (25, 50, 100, 200, 400, 1600) for _,_,r in edges):
            raise ValueError('ECN thresholds missing for link speed')
        # One independent network endpoint per accelerator. No synthetic local NVSwitch.
        lines = [f'{h+l+s} 1 0 {l+s} {len(edges)} H100', ' '.join(map(str,range(h,h+l+s)))]
        lines += [f'{a} {b} {r}Gbps {self.latency_ns}ns 0' for a,b,r in edges]
        return '\n'.join(lines)+'\n'


def make_config(work, cc=1, mtu=9000, window=1, buffer_mib=None):
    conf = (SIMAISRC/'astra-sim-alibabacloud/inputs/config/SimAI.conf').read_text()
    if not (128 <= mtu < 65000) or cc not in (0,1,3,7,8,10) or window not in (0,1):
        raise ValueError('unsupported network parameters')
    opts = {'ENABLE_TRACE':0,'CC_MODE':cc, 'PACKET_PAYLOAD_SIZE':mtu,'HAS_WIN':window,
            'GLOBAL_T':1, 'FLOW_FILE':'empty.txt','TRACE_FILE':'empty.txt',
            'TRACE_OUTPUT_FILE':'topo.bin','PFC_OUTPUT_FILE':'pfc.txt','FCT_OUTPUT_FILE':'fct.txt'}
    if buffer_mib is not None:
        if not isinstance(buffer_mib,int) or not 1<=buffer_mib<=1024:
            raise ValueError('invalid per-switch buffer')
        opts['BUFFER_SIZE']=buffer_mib
    lines = []
    for line in conf.replace('/etc/astra-sim/simulation/','').splitlines():
        k = line.split()[0] if line.strip() else ''
        lines.append(f'{k} {opts.pop(k)}' if k in opts else line)
    if opts:
        raise ValueError(f'unknown SimAI config keys {opts}')
    (work/'SimAI.conf').write_text('\n'.join(lines)+'\n')
    (work/'empty.txt').write_text('0\n')


def render(fab, flows):
    if not flows:
        raise ValueError('no traffic')
    lines=[]
    for f in flows:
        if not (0 <= f.src < fab.hosts and 0 <= f.dst < fab.hosts and f.src != f.dst
                and f.size>0 and min(f.start_ns,f.gap_ns,f.step)>=0 and -1<=f.path<fab.spines):
            raise ValueError(f'invalid flow {f}')
        if f.step and f.job<0:
            raise ValueError('steps require a job')
        if f.offers:
            a=f.offers[0]
            if ((a.dst,a.size)!=(f.dst,f.size) or len({x.dst for x in f.offers})!=len(f.offers)
                or any(x.size<=0 or x.penalty_ns<0 or x.dst==f.src or not 0<=x.dst<fab.hosts
                       for x in f.offers)):
                raise ValueError('invalid candidates')
        choices=''.join(f' {x.dst} {x.size} {x.penalty_ns}' for x in f.offers)
        lines.append(f'{f.start_ns} {f.src} {f.dst} {f.size} {f.path} {f.job} {f.step} {f.gap_ns}{choices}')
    return '\n'.join(lines)+'\n'


def simulate(work, fab, flows, policy, *, seed=1, audit=False, cc=1, mtu=9000,
             window=1, send_us=0, timeout=600, extra=None, binary=BIN, buffer_mib=None):
    work=Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    stream=render(fab,flows)
    (work/'traffic.txt').write_text(stream)
    (work/'topo.txt').write_text(fab.topology())
    make_config(work,cc,mtu,window,buffer_mib)
    args=[str(Path(binary).resolve()),policy,str(fab.leaves),str(fab.per_leaf),str(fab.spines),
          str(seed),str(int(audit)),*map(str,(extra or []))]
    with (work/'console.log').open('wb') as out:
        p = subprocess.run(args, cwd=work, stdout=out,stderr=subprocess.STDOUT,
                           env={**os.environ,'AS_SEND_LAT':str(send_us),'AS_NVLS_ENABLE':'0'},
                           timeout=timeout)
    if p.returncode:
        raise RuntimeError(f'SimAI exited {p.returncode} in {work}: '+(work/'console.log').read_text(errors='replace')[-800:])
    with (work/'flows.csv').open() as inp:
        rows=[{k:int(v) for k,v in r.items()} for r in csv.DictReader(inp)]
    rows.sort(key=lambda r:r['id'])
    if len(rows)!=len(flows):
        raise RuntimeError('missing completion')
    for i,(r,f) in enumerate(zip(rows,flows)):
        eligible=f.offers or (Offer(f.dst,f.size),)
        if '+' not in policy:
            eligible=eligible[:1]
        chosen=Offer(r['dst'],r['bytes'],r.get('penalty_ns',0))
        if (r['id'],r['src'])!=(i,f.src) or chosen not in eligible:
            raise RuntimeError('flow mismatch')
        if not f.step and r['ready_ns']!=f.start_ns:
            raise RuntimeError('flow start mismatch')
        if not (f.start_ns<=r['ready_ns']<=r['launch_ns']<r['finish_ns']):
            raise RuntimeError('causality violation')
        if audit and r['path']>=0 and (r['path']!=r['observed'] or r['packets']<(chosen.size+mtu-1)//mtu):
            raise RuntimeError('forwarding mismatch')
    return rows
