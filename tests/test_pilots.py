from collections import Counter
from importlib.util import find_spec
import pytest


@pytest.mark.parametrize('alg,steps,send', [('ring',14,1792),('rab',6,1792),('rd',3,3072)])
def test_allreduce_communication_is_bidirectionally_balanced(alg,steps,send):
    assert find_spec('src.pilots'), 'collective workload missing'
    from src.pilots import allreduce
    pl=[0,1,2,3,8,9,10,11]
    flows=allreduce(pl,1024,alg)
    assert len(flows)==steps*8
    assert all(sum(f.size for f in flows if f.src==i)==send for i in pl)
    assert all(sum(f.size for f in flows if f.dst==i)==send for i in pl)
    assert all({f.src for f in flows if f.step==s}==set(pl) for s in range(steps))
    assert all({f.dst for f in flows if f.step==s}==set(pl) for s in range(steps))
    if alg=='rab':
        assert [f.size for f in flows if f.src==0]==[512,256,128,128,256,512]
        assert [f.dst for f in flows if f.src==0]==[8,2,1,1,2,8]


def test_single_link_cassini_scores():
    assert find_spec('src.pilots')
    from src.pilots import shift
    # Three saturated time bins and five idle per profile. First full gap at index 3.
    assert shift([1,1,1,0,0,0,0,0])==(3,1.0)
    # No room to rotate. Always overload 1/2 by volume.
    assert shift([.75,.75,.75,.75])==(0,0.5)


def test_job_dead_time_paid_once_per_iteration():
    assert find_spec('src.pilots')
    from src.pilots import allreduce
    flows=allreduce([0,1,4,5],2048,'rab',start=216,iters=3,compute=101)
    assert [f.step for f in flows if f.gap_ns and f.src==0]==[4,8]
    assert [f.start_ns for f in flows if f.src==0]==[216]+[0]*11
    with pytest.raises(ValueError):allreduce([0,1,2],1024,'rd')
    with pytest.raises(ValueError):allreduce([0,1,2,3],1023,'ring')


def test_ring_mapping_and_fixed_paths_not_confused():
    assert find_spec('src.pilots')
    from src.pilots import allreduce
    f=allreduce([0,1,2,3,8,9,10,11],1024,'rab',paths=4)
    assert {r.path for r in f if r.step==0 and r.src<4}=={0,1,2,3}
    assert {r.path for r in f if r.step==5 and r.src>=8}=={0,1,2,3}
