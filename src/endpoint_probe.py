"""A single-path endpoint control, not an emulation of a particular NIC or GPU."""
import argparse
from itertools import product
import pandas as pd

from .lab import ROOT, Flow, Fabric
from .study import execute, parallel, sha
from .diagnostics import read
from .evaluate import check_run

OUT = ROOT/'studies/endpoint/runs.csv'
BG = 12*1024*1024
T = 20000
CASES = [('solo',0)]+list(product(('same','opposite'),(1,2,4,6)))
ITEMS = [(r,k,d,n) for r,k in product((25,100),(64,512)) for d,n in CASES]


def make(rate,kib,direction,n):
    if (rate,kib,direction,n) not in ITEMS:
        raise ValueError('unregistered trial')
    net = Fabric(1,2,1,edge=rate,trunk=rate)
    start = int(direction=='opposite')
    flows = [Flow(0,start,1-start,BG//n) for _ in range(n)]+[Flow(T,0,1,kib*1024)]
    return net,flows


def trial(rate,kib,direction,n):
    net,flows = make(rate,kib,direction,n)
    w = ROOT/'runs/endpoint'/f'{rate}-{kib}-{direction}-{n}'
    m = execute(w,net,flows,'fixed',15001,audit=True)
    audit = check_run(w,dict(policy='fixed',seed=15001,**m),paths=True)
    rows = read(w)
    probe = rows[-1]
    if (any(x['path']!=-1 for x in rows) or any(x['finish_ns']<=T for x in rows[:-1])
        or probe['tx_n']!=n*int(direction=='same') or probe['rx_n']!=probe['tx_n']):
        raise ValueError('not an isolated one-path test')
    return dict(rate=rate,kib=kib,direction=direction,bg_n=n,bg_bytes=m['bytes']-1024*kib,
                fct_us=(probe['finish_ns']-T)/1e3,active_tx=probe['tx_n'],active_rx=probe['rx_n'],
                last_us=m['span_us'],input_sha=m['input_sha'],qp_sha=sha(w/'fct.txt'),binary=audit['executable'])


def check():
    d = pd.read_csv(OUT)
    if list(d.iloc[:,:4].itertuples(index=False,name=None))!=ITEMS or d.binary.nunique()!=1:
        raise ValueError('incomplete control')
    if (not (d.bg_bytes==BG*(d.bg_n>0)).all() or not (d.active_tx==d.active_rx).all()
        or not (d.active_tx==d.bg_n*(d.direction=='same')).all()
        or not (d.fct_us*1000>=8*d.kib*1024/d.rate).all()):
        raise ValueError('invalid timing or load')
    print(d.pivot(index=['rate','kib'],columns=['direction','bg_n'],values='fct_us').to_string())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    if parser.parse_args().run:
        parallel(ITEMS,trial,2,OUT)
    check()
