import pytest


def case(early_owner):
    return [dict(id=i,path=0,ready_ns=t,finish_ns=u,fallback=int(i==1)) for i,(t,u) in enumerate(
              [(0,4 if early_owner else 10),(1,10 if early_owner else 4),(5,20)])]


def test_release_by_fallback_can_evict_another_owner():
    from src.release import explain
    x=case(False)
    a=explain(x,'ark_literal',1,1)
    assert a['unowned_release']==1 and a['assigned_busy']==1 and a['fallback']==1
    with pytest.raises(ValueError):explain(x,'ark',1,1)
    x[-1]['fallback']=1
    b=explain(x,'ark',1,1)
    assert b['unowned_release']==0 and b['assigned_busy']==0 and b['fallback']==2
    assert explain(x,'ark_live',1,1)['fallback']==2


def test_owner_completion_is_not_always_last_completion():
    from src.release import explain
    x=case(True)
    assert explain(x,'ark',1,1)['assigned_busy']==1
    with pytest.raises(ValueError):explain(x,'ark_live',1,1)
    x[-1]['fallback']=1
    assert explain(x,'ark_live',1,1)['assigned_busy']==0


def test_release_profile_reuses_frozen_size_controls():
    from src.evaluate import groups
    assert groups['release16'].specs==groups['match16'].specs
    assert groups['release16'].seeds==groups['match16'].seeds
    assert groups['releasefull'].specs==groups['unscaled16'].specs
    assert groups['releasefull'].seeds==(20261212,)
    assert groups['releasefull'].policies==('ark_literal','ark_live')
