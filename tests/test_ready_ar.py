from dataclasses import replace
from itertools import product
import pytest

from src.lab import Fabric
from src.lanecert import certify
from src.portfolios import schedule,layouts
from src import ready_ar as ar,ready_ar_combined as combined,ready_ar_audit as audit


def test_probe_finite_search():
    records = audit.records(ar.OUT/'probe.csv')
    assert len(records)==294 and len(set(ar.cal_grid()))==294
    assert ar.CAL_SEED not in combined.SEEDS
    c = ar.fit(records)
    assert len(c)==42
    for (b,r,k),v in c.items():
        assert v['cal'] in ar.weights(r)[1:]
        assert v['binary_choice'] in (0,r)
    with pytest.raises(ValueError):
        ar.fit(records[:-1])
    tied = [dict(r,span_ns='1') for r in records]
    assert all(v['cal']==k[1]==v['binary_choice'] for k,v in ar.fit(tied).items())


def test_weighted_rotation_exhaustive():
    for rate in (25,50):
        for code in product((-1,0,1,2,3),repeat=4):
            f = Fabric(4,4,4,edge=200,reduced=rate,
                       slow_links=tuple((j,v) for j,v in enumerate(code) if v>=0))
            audit.rotation_test(f,list(range(4)))
    count = 0
    for n in (16,32,64):
        for seed,rate in product(range(1101,1117),(25,50)):
            f = ar.topology(4*n,n,rate,seed)
            obj = audit.rotation_test(f,layouts(f,seed)['best'])
            count += obj['improved_rounds']>0
    assert count>0


@pytest.mark.parametrize('scene,method',[
    ('half','load'),('sparse','order'),('allslow','rotate'),('fullmild','rotate_avoid'),
    ('mild','nearest'),('small','order'),('scale','order')])
def test_same_paths_as_existing_generator(scene,method):
    seed = 22201 if scene=='scale' else 22101
    fab,flows = ar.plan(scene,seed,method)
    original,_ = schedule(fab,ar.CONDITIONS[scene][-1]*ar.MIB,ar.METHODS[method][0],
                          'fast_dense' if method.endswith('avoid') else 'dense',{},seed=seed)
    assert flows==original


def test_no_decrease_no_permutation():
    assert not combined.accept((4,5),(4,5))
    assert not combined.accept((4,5),(1,6))
    assert combined.accept((4,5),(4,4))
    with pytest.raises(ValueError):
        combined.accept((1,),(2,3))
    fab,ref = combined.plan('half',22301,'placed')
    assert ref==combined.plan('half',22301,'guarded')[1]
    assert sum(f.size for f in ref)==254*combined.SIZE


@pytest.mark.parametrize('case',['threequarters','full','mildfull'])
def test_calibrated_rotation_bound_and_bytes(case):
    for seed in (22301,22308):
        fab,ref = combined.plan(case,seed,'placed')
        _,candidate = combined.plan(case,seed,'guarded')
        certify(candidate,128,combined.SIZE)
        assert len(candidate)==len(ref)
        assert all(a<=b for a,b in zip(combined.costs(fab,candidate),
                                       combined.costs(fab,ref),strict=True))
        assert sorted((f.step,f.path,f.size) for f in candidate)==sorted(
            (f.step,f.path,f.size) for f in ref)


def test_timestamp_corruption_is_detected():
    r = audit.records(ar.OUT/'probe.csv')[0]
    fab,flows = ar.probe(*ar.cal_grid()[0])
    assert audit.check(r,fab,flows,1)==[int(r['span_ns'])]
    with pytest.raises(ValueError):
        audit.check(dict(r,stage_ns='1'),fab,flows,1)
    with pytest.raises(ValueError):
        audit.identity(r,fab,[replace(flows[0],size=4)]+flows[1:])
