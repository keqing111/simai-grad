from dataclasses import replace

import numpy as np
import pytest

from src import shared_next as synthetic
from src import shared_next_holdout as trace
from src import shared_next_scale as larger
from src.lab import Flow,Offer
from src.shared_next_audit import check_chain,check_loan,pair,pairs,summary_row


def request(size=9):
    return Flow(1,0,9,size,offers=(Offer(9,size),Offer(10,size)))


def test_frozen_grids():
    assert [len(x.TRIALS) for x in (synthetic,trace,larger)]==[132,156,64]
    assert set(trace.SEEDS).isdisjoint(larger.SEEDS)


def test_split_preserves_identifiers_and_bytes():
    bg = Flow(0,6,14,256,job=0)
    fs = synthetic.split([request(),request(4),bg],2,4)
    assert fs[2] is bg
    assert [(f.job,f.step,f.size) for f in fs]==[(8,0,4),(9,0,4),(0,0,256),(8,1,4),(8,2,1)]
    assert all(all(a.size==f.size for a in f.offers) for f in fs)


def test_mismatched_candidate_size():
    with pytest.raises(ValueError,match='equal-byte'):
        synthetic.split([replace(request(),offers=(Offer(9,10),))],1)


def test_train_and_initial_offers_unchanged():
    _,_,parent,raw,_=synthetic.setup(55,17301,'fit')
    _,_,same,part,_=synthetic.setup(55,17301,'part-fit')
    assert same==parent and part[synthetic.N:len(raw)]==raw[synthetic.N:]
    assert [[o.dst for o in x.offers] for x in part[:synthetic.N]]==[
        [o.dst for o in x.offers] for x in raw[:synthetic.N]]


def stage():
    return [dict(step=0,src=0,dst=10,bytes=5,ready_ns=1,finish_ns=9),
            dict(step=1,src=0,dst=10,bytes=4,ready_ns=5009,finish_ns=5021)]


def test_chain_includes_wait():
    check_chain(request(),stage(),'part-fit5')
    with pytest.raises(ValueError):
        check_chain(request(),stage(),'part-fit')


@pytest.mark.parametrize('bad',[dict(step=2),dict(dst=9),dict(ready_ns=9),dict(bytes=5),dict(src=1)])
def test_chain_invalid(bad):
    seq = stage()
    seq[-1].update(bad)
    with pytest.raises(ValueError):
        check_chain(request(),seq,'part-fit5')


def test_gap_deadline_and_cost():
    r = dict(ready_ns=10,estimate_ns=5100,bytes=62500)
    gaps = [(10,10010)]
    assert check_loan(r,gaps,'clock')==10010
    assert check_loan(r,gaps,'idle')==10010
    with pytest.raises(ValueError,match='fit estimate'):
        check_loan(r,gaps,'fit')
    with pytest.raises(ValueError):
        check_loan(dict(r,bytes=62501),gaps,'clock')
    with pytest.raises(ValueError):
        check_loan(r,gaps,'static')
    with pytest.raises(ValueError):
        check_loan(dict(r,ready_ns=10010),gaps,'idle')


def test_paired_bootstrap():
    a = [dict(seed=i,fct=4+2*i) for i in range(4)]
    b = [dict(seed=i,fct=2+i) for i in range(4)]
    assert pairs(a,b,'fct')==dict(reduction=50,low=50,high=50,wins=4,ties=0,worst=50)
    with pytest.raises(ValueError,match='paired'):
        pairs(a,b[::-1],'fct')


def test_paired_inputs():
    f = dict(starts=[0,10],sizes=[3,4],port_sha='abc',parent_sha='def')
    pair(f,f)
    with pytest.raises(ValueError,match='unpaired'):
        pair(f,dict(f,port_sha='other'))


def test_no_missing_short_requests_imputed():
    sizes = np.full(64,synthetic.CAP*2)
    c = dict(method='part-fit5',sizes=sizes,starts=np.arange(64),e2e=np.full(64,1000000),
             ends=np.array([20,45]),port_sha='abc',parent_sha='xyz',train_qps=5120,
             kv_qps=128,wait_ns=320000,loan_bytes=0,late_bytes=0,loans=0,late=0,
             train_conflicts=0,pfc=0,nacks=0,ack_count=6000,suite='larger',case='toy',seed=17501)
    ref = dict(c,starts=np.arange(64)+2000000000,ends=np.array([15,25]))
    row = summary_row(larger,c,ref,c)
    assert row['short_us'] is None and row['wait_us']==5
    assert row['by_iso_pct']==100*25/64 and row['by_end_pct']==100*45/64
