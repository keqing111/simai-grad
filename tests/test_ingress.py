"""Check the projected flow optimum against the original exhaustive integer problem."""
from itertools import product
import numpy as np
import pytest
from src.ingress import incoming,solve,certify,send
from src.moe_next import Demand,quotas


@pytest.mark.parametrize('seed',range(10))
def test_original_quota_domain(seed):
    r = np.random.default_rng(seed)
    n = 24
    z = r.integers(0,7,size=n)
    pairs = ((0,8),(1,9),(10,16),(17,2))
    x = np.stack([r.multinomial(v,np.full(n,1/n)) for v in z],axis=1)
    d = Demand(z,x,r.permutation(n),1)
    bound = incoming(d,pairs,quotas(x,pairs,'cpu'))[1]
    q,cut = solve(d,pairs,bound)
    actual = int(max(incoming(d,pairs,q)[0].sum(0)))
    options = [range(max(0,z[e]-bound),min(z[e],bound-z[g])+1) for e,g in pairs]
    best = min(max(incoming(d,pairs,dict(zip([e for e,g in pairs],choice)))[0].sum(0))
               for choice in product(*options))
    assert best==actual
    with pytest.raises(ValueError):
        certify(d,pairs,bound,q,0)


def test_multiple_and_antiparallel():
    arcs = [(0,1,2),(0,1,2),(1,0,3),(1,2,1)]
    assert send([8,0,1],arcs,4)[0]==9
    assert send([8,0,1],arcs,3)[0]<9
