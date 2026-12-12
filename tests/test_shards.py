from dataclasses import replace
import pytest
from src.portfolios import schedule,lanes,topology
from src.shards import choose,compile_orders,certify,design,wire_cost,net_for


@pytest.mark.parametrize('count',[4,16,24,32])
@pytest.mark.parametrize('method',['plain','kitor','best','auto'])
def test_four_lane_compiler(count,method):
    fab=topology(128,count,25,907)
    orders,_=choose(fab,907,method)
    assert orders==lanes(fab,907,method,'fast_dense')
    old,_=schedule(fab,4194304,method,'fast_dense',{},seed=907)
    flows=compile_orders(fab,4194304,orders)
    assert old==flows
    certify(flows,fab,4194304)


def test_shuffled_strata_and_search_budget():
    for width in (4,8):
        fab=net_for(32,width,32,920)
        slow=dict(fab.slow_links)
        base=choose(fab,920,'best')[0][0]
        for method,m in [('auto',1),('one',1),('eight',8)]:
            order,scores=choose(fab,920,method)
            assert len(scores)==m+1 and wire_cost(fab,order,'fast_dense')==min(scores)
            assert order[0]==base and len(order)==width
            assert all(sorted(p)==sorted(base) and [slow[h] for h in p]==[slow[h] for h in base] for p in order)
        assert choose(fab,920,'one')[1]==choose(fab,920,'eight')[1][:2]


def test_eight_lanes_and_rejection():
    fab=net_for(8,8,6,910)
    f=compile_orders(fab,65536,choose(fab,910,'eight')[0])
    certify(f,fab,65536)
    assert sum(x.size for x in f if x.src//8!=x.dst//8)==2*7*65536
    a=next(i for i,r in enumerate(f) if r.step==3)
    for change in [{'dst':f[a].dst^1},{'size':f[a].size-4},{'path':-1}]:
        with pytest.raises(ValueError):certify(f[:a]+[replace(f[a],**change)]+f[a+1:],fab,65536)
    with pytest.raises(ValueError):certify(f[:-1],fab,65536)
    with pytest.raises(ValueError):net_for(32,6,16,910)
    assert [len(design(tag)) for tag in ('control','width','large')]==[64,80,40]
