from dataclasses import replace
from collections import Counter
import pytest


def test_cube_from_possessions_matches_rdmc_steps_and_chain():
    from src.fanout_audit import edges
    a=list(edges(8,3,1))
    assert a[:7]==[(0,1,0),(0,2,1),(1,3,0),(0,4,2),(1,5,0),(2,6,1),(3,7,0)]
    assert len(a)==21
    for w in [1,2,4,8]:
        assert Counter((v,b) for u,v,b in edges(8,3,w))==Counter(
            (v,b) for v in range(1,8) for b in range(3))
    assert list(edges(4,2,4))==[(u,u+1,c) for c in range(2) for u in range(3)]


def test_check_signature_uses_depth_spines_and_seed():
    from src.fanout_audit import Case
    p=Case(64,4,16,2,1,'fixed',7751)
    assert p.name=='n64-k4-m4-c16-w2-d1-fixed-s7751'
    assert len({p.signature('x'),replace(p,depth=2).signature('x'),
                replace(p,seed=4).signature('x'),replace(p,spines=2).signature('x')})==4


def test_ledger_rejects_incorrect_route_or_delay():
    from src.fanout_audit import Case, timeline
    p=Case(16,4,1,16,1,'fixed',9)
    rs=[]
    for i in range(15):
        k=0 if i==7 else -1
        rs.append(dict(id=i,step=i+1,job=0,src=i,dst=i+1,bytes=4194304,ready_ns=i*500000,
                       launch_ns=i*500000,finish_ns=(i+1)*500000,path=k,observed=k,
                       packets=467 if k>=0 else 0))
    assert timeline(p,rs)['span_us']==7500
    for changes in (dict(launch_ns=3),dict(observed=2,path=2),dict(ready_ns=0),dict(job=5)):
        with pytest.raises(ValueError):
            timeline(p,rs[:7]+[dict(rs[7],**changes)]+rs[8:])


def test_expected_suites_intersect_only_in_ten_cases():
    from src.fanout_audit import suites
    s=suites()
    assert {k:len(v) for k,v in s.items()}==dict(pilot=40,sweep=80,scale=36,control=8,paired=90)
    assert len(set.union(*s.values()))==244
    assert len(s['sweep']&s['pilot'])==10
