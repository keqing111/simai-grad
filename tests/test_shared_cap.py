"""Threshold boundaries, matched horizons and offline receipt integrity."""
import numpy as np
import pytest

from src import shared_cap as cap
from src.lab import Flow,Offer
from src.shared_cap_audit import expected_counts,summarize


def test_holdout_windows():
    unseen=[set(range(o,o+64)) for o in cap.OFFSETS.values()]
    previous=[set(range(o,o+384)) for o in range(100,9601,1900)]
    previous.extend(set(range(o,o+64)) for o in (1300,3300,6800,8700))
    assert all(x.isdisjoint(y) for x in unseen for y in previous)
    assert len(set.union(*unseen))==256
    assert len(set(cap.TRIALS))==len(cap.TRIALS)==88


def test_cap_applies_inclusively_and_preserves_offers():
    b=[cap.LIMIT,cap.LIMIT+1,cap.CAP+3,1]
    flows=[Flow(2,0,9,x,offers=(Offer(9,x),Offer(10,x))) for x in b]
    train=Flow(0,6,14,256,job=0)
    pieces=cap.cap_split(flows+[train],len(flows))
    assert pieces[4] is train and pieces[1]==flows[1]
    assert len(pieces)==1+64+1+2+1
    for i,x in enumerate(b):
        seq=[pieces[i]]+[f for f in pieces[5:] if f.job==8+i]
        assert sum(f.size for f in seq)==x
        assert [f.step for f in seq]==list(range(len(seq)))
        assert all([d.dst for d in f.offers]==[9,10] for f in seq)
    assert expected_counts('cap-clock',np.array(b)).tolist()==[64,1,2,1]
    assert expected_counts('part-fit',np.array(b)).tolist()==[64,65,2,1]
    assert expected_counts('fit',np.array(b)).tolist()==[1,1,1,1]


def sample():
    counts=np.ones(64,dtype=int)
    c=dict(method='cap-fit',iters=20,case='toy',seed=17601,
           starts=np.arange(64),ends=np.array([400000,400001]),e2e=counts*200000,
           dst=counts,sizes=counts*cap.CAP,counts=counts,after=counts*0,kv_qps=64,
           port_sha='a',parent_sha='b',first_port_sha='c',kv_sha='d',wait_ns=0,
           train_qps=5120,ack_count=5500,loans=0,loan_bytes=0,late=0,late_bytes=0,
           pfc=0,nacks=0)
    base=dict(c,starts=c['starts']+2_000_000_000)
    return c,base


def test_missing_long_values():
    c,base=sample()
    out=summarize(c,base,c,c)
    assert out['over_n']==0 and out['over_us'] is None
    assert out['within_us']==200 and out['finished_pct']==100


@pytest.mark.parametrize('change',[
    dict(after=np.ones(64)),dict(counts=np.ones(64)*2),
    dict(first_port_sha='other'),dict(kv_sha='other'),
    dict(kv_qps=66),dict(train_qps=10240),dict(e2e=np.ones(64))])
def test_bad_receipt(change):
    c,base=sample()
    with pytest.raises(ValueError):
        summarize(dict(c,**change),base,c,c)
