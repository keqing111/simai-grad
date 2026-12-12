from collections import Counter
from dataclasses import replace
import numpy as np
import pytest


def test_pair_quota_satisfies_both_sides_when_class_frequencies_are_balanced():
    from src.exchange import quota
    for k in (3,4,8):
        for slow in (.25,.5):
            q=slow/(k-1+slow)
            for a in range(k):
                assert np.allclose(quota(k,a,a,slow,'min'),quota(k,a,a,slow,'quota'))
                qsum=np.zeros(k)
                for b in range(k):
                    w=quota(k,a,b,slow,'quota')
                    assert w[a]==w[b]==pytest.approx(q)
                    assert sum(w)==pytest.approx(1)
                    assert min(w)>=0
                    assert np.allclose(w,quota(k,b,a,slow,'quota'))
                    if a!=b:assert quota(k,a,b,slow,'min')[a]>q
                    qsum+=w
                assert np.allclose(qsum/k,[q if i==a else 1/(k-1+slow) for i in range(k)])


def test_lane_slicing_conserves_exact_bytes_and_ideal_fraction():
    from src.exchange import lane_share,split,quota
    for a in range(4):
        w=quota(4,2,a,.25,'quota')
        for rotation in (0,1,7,8,17):
            m=np.array([lane_share(w,(i+rotation)%8,8) for i in range(8)])
            assert np.allclose(m.mean(axis=0),w)
            assert np.allclose(m.sum(axis=1),1)
            for r in m:
                assert np.count_nonzero(r)<=2
                for n in (1,2,137,65539):
                    out=split(n,r)
                    assert sum(out)==n and min(out)>=0
                    assert np.max(abs(np.asarray(out)-n*r))<1.00000001


def test_same_logical_matrix_even_across_network_changes():
    from src.exchange import Scenario,demands,route,verify_plan,POLICIES
    s=Scenario(64,'moe',8,25)
    matrix=demands(s,13)
    assert matrix==demands(replace(s,low=100),13)
    assert matrix!=demands(s,15)
    assert all(src%8==dst%8 and src//8!=dst//8 and b%8192==0 for src,dst,b in matrix)
    assert sum(b for _,_,b in matrix)<=64*8*8*8192
    for p in POLICIES:
        flows=route(s,matrix,p)
        verify_plan(s,matrix,flows,p)
        with pytest.raises(ValueError):verify_plan(s,matrix,flows[:-1],p)
        if p=='quota-lane':
            assert len(flows)<=2*len(matrix)
        if p not in ['ecmp','count']:
            assert all(f.path>=0 for f in flows)


def test_batch_metric_does_not_reward_fragments_and_rejects_wrong_egress(tmp_path):
    from src.exchange import Scenario,demands,route,run_cell
    s=Scenario(32,'flat',2,50)
    r=run_cell(tmp_path,s,6109,'quota')
    assert r['qp_count']==32*3*4 and r['logical']==32*3
    assert r['cct_us']>=r['ideal_us'] and r['cct_us']>=r['planned_bound_us']
    assert r['p95_message_us']<=r['cct_us']
    assert r['checked']==r['qp_count']
    assert r['bytes']==sum(x[2] for x in demands(s,6109))
    assert (tmp_path/'manifest.json').is_file()

def test_matching_slow_ends_and_rounding_fairness():
    from src.exchange import Scenario,demands,route,verify_plan
    for n in (8,16,32):
        for speed in (25,50):
            s=Scenario(n*8,'flat',4,speed)
            m=demands(s,5511)
            f=route(s,m,'paired')
            verify_plan(s,m,f,'paired')
            assert len(f)==len(m)
            up,down=Counter(),Counter()
            for q in f:
                a,b=q.src//8,q.dst//8
                assert (q.path==a%4)==(q.path==b%4)
                up[a,q.path]+=1
                down[b,q.path]+=1
            for ledger in (up,down):
                for leaf in range(n):
                    fast=[ledger[leaf,p] for p in range(4) if p!=leaf%4]
                    assert max(fast)-min(fast)<=1
                    expected=8*(n-1)*speed/(300+speed)
                    assert abs(ledger[leaf,leaf%4]-expected)<=1.

def test_only_buffer_parameter_changes(tmp_path):
    from src.lab import make_config
    make_config(tmp_path)
    stock=(tmp_path/'SimAI.conf').read_text()
    make_config(tmp_path,buffer_mib=128)
    changed=(tmp_path/'SimAI.conf').read_text()
    assert stock!=changed and stock.replace('BUFFER_SIZE 32','BUFFER_SIZE 128')==changed
    with pytest.raises(ValueError):make_config(tmp_path,buffer_mib=-1)
