from itertools import combinations_with_replacement,product
import pytest
from src.ready_kv_parallel import launches,ITEMS,SERVICE,ALL,SEEDS
from src.ready_kv_parallel_audit import heap_launch
from src.ready_kv_audit import launch_times


@pytest.mark.parametrize('count',[1,2,4,8])
def test_fixed_time_parallel_queue(count):
    for ready,s in product(combinations_with_replacement(range(4),5),(1,2,5)):
        order = launches(ready,count,s)
        assert order==heap_launch(ready,count,s)
        assert all(a+s<=l for a,l in zip(ready,order))
        assert order==sorted(order)
        if count==1:
            assert list(launch_times(ready,s))==order
        if count>=len(ready):
            assert order==[t+s for t in ready]


@pytest.mark.parametrize('slots,delay',[(0,1),(-1,2),(1,-1)])
def test_no_invalid_queue(slots,delay):
    for algorithm in (launches,heap_launch):
        with pytest.raises(ValueError):
            algorithm([],slots,delay)


def test_parallel_input_cells():
    assert len(ITEMS)==len(set(ITEMS))==54
    assert set(ITEMS)==set((p,a,s,m) for (p,a),s,m in product(
        [(2,'conversation'),(2,'toolagent'),(8,'toolagent')],SEEDS,ALL))
    assert SERVICE==dict(split=3000,own=4000,free=5000)
