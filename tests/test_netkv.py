"""NetKV equations, compared with the paper's hand-worked example."""
import pytest


def test_published_worked_example_uses_gbits_not_gbytes():
    from src.netkv import transfer_ns, Tier
    d1=Tier(50,0.2)
    d2=Tier(25,0.2)
    assert transfer_ns(5*10**9,d1,1)==pytest.approx(2e9)
    assert transfer_ns(10**9,d2,0)==pytest.approx(4e8)
    assert transfer_ns(10**9,Tier(25,0.5),0)==pytest.approx(6.4e8)
    with pytest.raises(ValueError):transfer_ns(239,Tier(25,1),0)


def test_prefix_must_be_consecutive_and_block_aligned():
    from src.netkv import cache_hit
    assert cache_hit([1,2,33,4],{1,2,4},64)==32
    assert cache_hit([1,2,3,4],{1,2,3,4},63)==48
    assert cache_hit([1,2,3],{1,2,3},2000,block=512)==1536


def test_filters_memory_and_prices_queue():
    from src.netkv import Decoder,Tier,select,offers,DecodeModel
    model=DecodeModel(max_batch=6,intercept_ns=1000,slope_ns=100,reserve_bytes=50)
    # S=6400 B and 16-token blocks. d1 50% hit, d2 75% hit but queued behind 2.
    a=Decoder(4,Tier(100,0,500),3300,cache={1,2},batch=2)
    b=Decoder(5,Tier(100,0,500),2000,cache={1,2,3},batch=6,queued=2)
    c=Decoder(6,Tier(100,0,500),1649,cache={1,2,3})
    args=([a,b,c],64,100,[1,2,3,4],model)
    choices=offers(*args)
    assert [(x.dst,x.size,x.penalty_ns) for x in choices]==[(4,3200,1300),(5,1600,4900)]
    assert select(*args,active={}).dst==4
    assert select(*args,active={a.tier:40}).dst==4
    assert select(*args,active={a.tier:40},cap=None).dst==5
    assert select([c],64,100,[1,2,3,4],model,active={}) is None

def test_netkv_default_models_saturated_counter_not_an_unbounded_backlog():
    from src.netkv import Tier,transfer_ns
    tier=Tier(100,0,500)
    assert transfer_ns(3200,tier,40)==transfer_ns(3200,tier,16)==4852
    assert transfer_ns(3200,tier,15)==4596
    assert transfer_ns(3200,tier,40,cap=None)==10996
    with pytest.raises(ValueError):transfer_ns(1,tier,2,cap=0)
