from dataclasses import replace
from collections import Counter
import pytest
from src.lab import Fabric,ROOT


def test_rdmc_figure_three():
    from src.fanout import cube
    trace=cube(8,3)
    assert len(trace)==5
    assert trace[0]==[(0,1,0)]
    assert trace[1]==[(0,2,1),(1,3,0)]
    assert trace[2]==[(0,4,2),(1,5,0),(2,6,1),(3,7,0)]
    assert (6,7,1) in trace[3] and (6,4,1) in trace[4]
    assert sum(map(len,trace))==21


@pytest.mark.parametrize('n',[16,32,128])
@pytest.mark.parametrize('chunks',[1,3,8,16])
def test_coverage_and_sender_order(n,chunks):
    from src.fanout import plan,predecessors
    fab=Fabric(n//8)
    for width in [1,2,4,8,n]:
        flows=plan(fab,65536,chunks,width)
        assert len(flows)==(n-1)*chunks
        assert Counter(x.dst for x in flows)==Counter({i:chunks for i in range(1,n)})
        assert sum(f.size for f in flows)==(n-1)*65536
        if width==8:
            assert sum(f.size for f in flows if f.src//8!=f.dst//8)==(fab.leaves-1)*65536
        for w in (1,2):
            p=predecessors(fab,flows,w)
            assert all(all(j<i for j in deps) for i,deps in enumerate(p))
        with pytest.raises(ValueError):predecessors(fab,flows[1:],1)
        with pytest.raises(ValueError):predecessors(fab,flows+[flows[-1]],1)


@pytest.mark.skipif(not (ROOT/'bin/SimAIFanout').exists(),reason='build --fanout')
def test_packet_causality_and_input_change(tmp_path):
    from src.fanout import trial
    r=trial(tmp_path,Fabric(2),65536,4,2,1,'fixed',72)
    assert r['qps']==60
    assert r['span_us']>=r['ideal_us'] and r['cross']>=4
    with pytest.raises(ValueError):trial(tmp_path,Fabric(2),65536,4,2,2,'fixed',72)
