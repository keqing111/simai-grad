import pytest


def test_plan_separates_development_and_confirmation():
    from src.design import plan
    dev=set(plan['discover'].seeds)|set(plan['refine'].seeds)
    a=plan['primary']
    assert len(set(a.seeds))>=10 and not dev.intersection(a.seeds)
    assert set(['ark_rand','count','rescap','joint+social','rack+social','joint+repeat','joint+self'])<=set(a.policies)
    for name,g in plan.items():
        assert len(g.policies)==len(set(g.policies))
        assert len(g.specs)==len(set(g.specs))
        assert len(g.seeds)==len(set(g.seeds))
        for s in g.specs:
            s.fabric().topology()
        if name not in ('discover','refine'): assert not dev.intersection(g.seeds)


def test_large_and_unscaled_scenarios():
    from src.design import plan
    from src.fabric import demands
    from src.study import ark_traffic
    from dataclasses import replace
    assert max(spec.hosts for spec in plan['scale'].specs)==1024
    assert any(spec.hosts==2048 for spec in plan['scale2k'].specs)
    original=plan['unscaled16'].specs[0]
    assert [replace(q,offers=()) for q in demands(original,20261212)]==ark_traffic(20261212,25)
    assert plan['unscaled64'].specs[0].scale==1


def test_reject_underbudget_and_overparallel_cases():
    from src.design import plan,check_limits
    with pytest.raises(ValueError):check_limits(plan['scale2k'],12,bytes_used=2*10**9)
    with pytest.raises(ValueError):check_limits(plan['scale'],3,bytes_used=19_999_998_999)
    check_limits(plan['primary'],12,bytes_used=3*10**9)


def test_large_full_payload_stress_has_no_time_or_byte_rescaling():
    from src.design import plan
    from src.fabric import demands
    from src.study import ark_traffic
    extra=plan['largefull']
    s,=extra.specs
    assert s.hosts==1024 and s.n==1000 and s.scale==1 and s.choices==4
    sample=demands(s,extra.seeds[0])
    assert [f.size for f in sample]==[f.size for f in ark_traffic(extra.seeds[0],1)]
    assert max(f.size for f in sample)>4*1024**3
    assert {'ark_rand','rescap','rack+social','joint+social'}<=set(extra.policies)
