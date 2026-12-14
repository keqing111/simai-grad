from collections import Counter
import pytest

from src.gap_prediction import intervals,setup,N
from src.gap_prediction_audit import budget,grant
from src.gap_prediction_build import controller
from src.lab import ROOT


def test_history_estimate_does_not_read_next_gap():
    hist = [75000,150000,225000,225000,225000]
    for value in (1,75000,999900):
        assert budget('history',hist,value)==150000
        assert budget('history',[],value)==150000
        assert budget('history',hist[:3],value)==75000
        assert budget('fit',hist,value)==value
        assert budget('clock',hist,value)==budget('nominal',hist,value)==150000


def test_controller_restricts_access_to_oracle():
    routing,replay = controller(*( (ROOT/'src'/k).read_text() for k in ['routing.h','replay.h']))
    assert routing.count('f.gap')==1
    assert 'if(guard=="fit") budget=f.gap;' in routing
    assert 'f.ready=now(); resumed(f.job);' in replay


@pytest.mark.parametrize('scenario',['phase','jitter'])
def test_paired_workloads(scenario):
    a = intervals(scenario,19602,0)
    b = intervals(scenario,19602,1)
    assert len(a)==19 and Counter(a)==Counter(b)=={75000:9,150000:1,225000:9}
    assert sum(a)==19*150000
    if scenario=='phase':
        assert a==b[::-1]
    orig,parts,_ = setup(scenario,19602,'history')
    oracle,chain,_ = setup(scenario,19602,'exact')
    assert orig==oracle and parts==chain
    assert sum(x.size for x in parts if x.job>=8)==sum(x.size for x in orig[:N])


def test_overshoot_does_not_change_admission():
    x = dict(path=0,bytes=512*1024,ready_ns=100000,finish_ns=183000,estimate_ns=55000)
    windows = [[(100000,175000,250000)],[]]
    assert grant(x,windows,[1e6,1e6],'history')==(1,512*1024,1)
    with pytest.raises(ValueError,match='during training'):
        grant(dict(x,ready_ns=175001),windows,[1e6,1e6],'history')
    with pytest.raises(ValueError,match='prediction ignored'):
        grant(dict(x,estimate_ns=145001),windows,[1e6,1e6],'nominal')
    with pytest.raises(ValueError,match='during training'):
        grant(x,windows,[1e6,1e6],'static')
