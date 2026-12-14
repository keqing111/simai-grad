"""Exact marginal conflict law for a dimension of a binary exchange graph."""
from fractions import Fraction
from math import comb
from .study import ROOT
from .moe_next_audit import check,encode

OUT = ROOT/'evidence/risk'


def distribution(n,k):
    if n<2 or n%2 or not 0<=k<=n:
        raise ValueError('invalid matching')
    m = n//2
    return {r:Fraction(comb(m,r)*comb(m-r,k-2*r)*2**(k-2*r),comb(n,k))
            for r in range(max(0,k-m),k//2+1)}


def risk(n,k,coincidence=Fraction(1,4)):
    check(0<=coincidence<=1,'invalid coincidence probability')
    d = distribution(n,k)
    check(sum(d.values())==1,'wrong probability')
    return 1-sum(p*coincidence**r for r,p in d.items())


def rows():
    for n in (16,32,64,128):
        for k in sorted({2,n//8,n//4,n//2,3*n//4,n}):
            for p in (Fraction(1,4),Fraction(1,2),Fraction(1)):
                a = risk(n,k,p)
                yield dict(racks=n,marked=k,same_direction=float(p),p_bad=round(float(a),10),
                           mean_bad_bits=round(float(a)*(n.bit_length()-1),10),
                           mean_bad_edges=round(float((1-p)*k*(k-1)/(2*(n-1))),10))


def run(write=False):
    table = list(rows())
    dest = OUT/'distribution.csv'
    if write:
        OUT.mkdir(parents=True,exist_ok=True)
        dest.write_text(encode(table))
    check(dest.read_text()==encode(table),'changed analytic table')
    print(len(table),'exact layout conditions')


if __name__=='__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    run(p.parse_args().write)
