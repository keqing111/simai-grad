from fractions import Fraction
from itertools import product
from collections import Counter

import numpy as np
import pytest

from src.moe_next import (EXTRA, ITEMS, SEEDS, WIDTH, Demand,
                          assign, demand, eplb, place, plan, quotas, weights)
from src.moe_next_audit import compare, mandatory, timing_check, validate_grid, validate_plan


def test_distribution_and_no_hidden_overlap():
    for n in (128,256):
        for seed in SEEDS:
            base,_ = weights(n,seed,'mixed')
            for case in ('mixed','partial','shift','spread'):
                old,now = weights(n,seed,case)
                assert Counter(old)==Counter(now)==Counter(base)
                if case=='shift':
                    assert not np.any((old>1)&(now>1))
                elif case=='partial':
                    assert np.count_nonzero((old>1)&(now>1))==8
                else:
                    np.testing.assert_array_equal(old,now)
            np.testing.assert_array_equal(weights(n,seed,'uniform')[0],np.ones(n))
    with pytest.raises(ValueError):
        weights(99,101,'mixed')


def test_current_is_not_the_history():
    d = demand('mixed',SEEDS[0])
    assert d.current.sum()==d.tokens*8*d.hosts
    assert d.history.sum()==8*128*d.hosts
    assert d.current.max()<=d.tokens
    np.testing.assert_array_equal(demand('shift',SEEDS[0]).history,d.history)
    assert (demand('shift',SEEDS[0]).current!=d.current).any()
    assert len(ITEMS)==392 and len(EXTRA)==48


def test_eplb_exact_rational_ties():
    for history in (np.array([10,9,8,7]),np.array([100,30,30,30]),np.array([2,2,2,2])):
        copies = [1]*len(history)
        for chosen in eplb(history,9):
            check = max(range(len(history)),key=lambda i:Fraction(int(history[i]),copies[i]))
            assert chosen==check
            copies[chosen]+=1
    assert eplb(np.array([100,1]),3)==[0,0,0]


@pytest.mark.parametrize('rule,limit',list(product(('hot','leaf','guard'),(8,12))))
def test_resident_separation_and_quota_capacity(rule,limit):
    for seed in SEEDS[:3]:
        d = demand('mixed',seed)
        pairs = place(d.history,rule,limit)
        assert len(pairs)==limit and len({x for pair in pairs for x in pair})==limit*2
        assert all(a//8!=b//8 for a,b in pairs)
        if rule=='hot':
            assert {a for a,b in pairs}==set(np.argsort(-d.history,kind='stable')[:limit])
        cpu,net = (assign(d,pairs,quotas(d.current,pairs,k)) for k in ('cpu','net'))
        assert net.sum(axis=0).max()<=cpu.sum(axis=0).max()
        np.testing.assert_array_equal(net.sum(axis=1),d.current.sum(axis=1))
        for i in range(d.hosts):
            if i not in {x for pair in pairs for x in pair}:
                np.testing.assert_array_equal(net[:,i],d.current[:,i])
        for e,g in pairs:
            np.testing.assert_array_equal(net[:,e]+net[:,g],d.current[:,e]+d.current[:,g])


def test_guest_local_has_priority_and_home_local_has_last_priority():
    matrix = np.zeros((24,24),dtype=int)
    matrix[[0,8,16],4] = [5,5,5]
    d = Demand(matrix.sum(axis=0),matrix,np.arange(24),2)
    after = assign(d,((4,10),),{4:7})
    assert list(after[[0,8,16],10])==[0,5,2]
    with pytest.raises(ValueError):
        assign(d,((4,10),),{4:16})
    with pytest.raises(ValueError):
        assign(d,((4,3),),{4:0})


def test_zero_slack_for_predeclared_compute_protected_mixed_loads():
    for seed in SEEDS:
        d = demand('mixed',seed)
        pairs = place(d.history,'hot')
        ref = assign(d,pairs,quotas(d.current,pairs,'cpu'))
        stats = mandatory('mixed',seed,{'hot-cpu':{'peak_tasks':ref.sum(axis=0).max()}})
        assert stats['mandatory']==8 and stats['free_slots']==0
        assert not stats['mandatory_first'] and not stats['mandatory_second']
        assert stats['first_original']==stats['first_mandatory_bound']


def test_plan_is_leaf_aggregated_and_measured_paths_are_legal():
    meta,net,flows = plan('mixed',SEEDS[0],'leaf-net')
    assert len(flows)==len({(f.src,f.dst) for f in flows})
    assert all(f.size%WIDTH==0 and f.src%8==f.dst%8 and f.path in range(4) for f in flows)
    stamp = {k:str(v) for k,v in meta.items()}
    stamp.update(observed=str(len(flows)),qps=str(len(flows)),cct_us='5000',
                 p95_us='4500',bytes=str(sum(f.size for f in flows)),
                 times_sha='0'*64,fct_sha='1'*64,binary='2'*64)
    validate_plan(stamp,meta,flows)
    with pytest.raises(ValueError,match='wrong QP'):
        validate_plan(dict(stamp,qps='8'),meta,flows)
    with pytest.raises(ValueError,match='unexpected logical'):
        validate_plan(dict(stamp,logical_sha='x'),meta,flows)
    evidence = dict(case='mixed',seed=SEEDS[0],policy='leaf-net',lower_ns=4500000,
                    upper_ns=4500000,last_ns=5000000,last_id=0,last_dst=flows[0].dst,
                    packets=sum((f.size+8999)//9000 for f in flows))
    timing_check(evidence,stamp,flows)
    with pytest.raises(ValueError,match='order statistics'):
        timing_check(dict(evidence,last_ns=5000001),stamp,flows)


def test_effects_match_ratio_of_means_and_compute_crossover():
    xs = [50,50,50,50,150,150,150,150]
    old = [dict(cct_us=v,p95_us=20,peak_tasks=90,peak_in=5,bytes=100,logical_sha=str(i))
           for i,v in enumerate(xs)]
    new = [dict(r,cct_us=90,peak_tasks=95) for r in old]
    effect = compare('demo','cpu','net',old,new)
    assert effect['cct_us_gain']==10 and effect['cct_us_wins']==4
    assert effect['crossover_ns']==2000
    with pytest.raises(ValueError):
        compare('demo','cpu','net',old,new[::-1])
    with pytest.raises(ValueError):
        validate_grid([])
