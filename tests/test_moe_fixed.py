import pytest

from src.moe_fixed import CASES, ITEMS, SEEDS, alternatives, classify, plan
from src.moe_fixed_audit import primary,verify
from src.moe_next import SEEDS as earlier


def test_equal_bounds_and_ties():
    # 115% of the mean, 2% relief, 1% bytes increase and same task peak.
    cpu = [1150,850]
    net = [1127,893]
    assert classify(cpu,net,{0},8,8)['chosen']=='hot-net'
    assert classify([100,100,1],[98,98,5],{0},8,8)['covered']==0
    assert classify([100,100,1],[98,98,5],{0,1},8,8)['chosen']=='hot-net'


@pytest.mark.parametrize('cpu,net,homes,new,failed',[
    ([1149,851],[1126,894],{0},8,'pressure'),
    ([1150,850],[1127,893],{1},8,'covered'),
    ([1150,850],[1128,892],{0},8,'relief'),
    ([1150,850],[1127,894],{0},8,'bytes_ok'),
    ([1150,850],[1127,893],{0},9,'tasks_ok')])
def test_gate_veto(cpu,net,homes,new,failed):
    flags = classify(cpu,net,homes,8,new)
    assert flags['chosen']=='hot-cpu'
    assert [k for k,v in flags.items() if v==0]==[failed]


def test_fixed_placement_and_independent_stream():
    assert len(ITEMS)==80
    assert not set(SEEDS).intersection((*earlier,*range(19201,19209)))
    for case in CASES:
        opts,flags = alternatives(case,SEEDS[0])
        a,b = (v[0] for v in opts.values())
        for k in ('history_sha','pair_sha','logical_sha'):
            assert a[k]==b[k]
        assert a['copies']==b['copies']==12
        assert a['peak_tasks']>=b['peak_tasks']
        meta,_,flows = plan(case,SEEDS[0],flags['chosen'])
        assert meta['chosen']==flags['chosen']
        assert all(f.src//8!=f.dst//8 for f in flows)
    with pytest.raises(ValueError):
        alternatives('mixed',earlier[0])


def test_registration():
    with pytest.raises(ValueError):
        verify([],False)
    effects = dict(cct_us_gain=3,cct_us_wins=6,p95_us_gain=-2)
    assert primary(effects)
    assert not primary(dict(effects,cct_us_wins=5))
    assert not primary(dict(effects,cct_us_gain=2.99))
    assert not primary(dict(effects,p95_us_gain=-2.01))
