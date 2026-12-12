import pandas as pd
import pytest


def test_plan_is_independent_of_the_source_of_the_hypothesis():
    from src.evaluate import groups
    g=groups['fair']
    assert len(g.seeds)==10 and not set(g.seeds)&set(groups['primary'].seeds)
    assert [s.load for s in g.specs]==[.65,.9]
    assert all(s.choices==4 and s.n==1024 and s.scale==128 for s in g.specs)
    assert {'count','rescap','social','fair','rack+social','rack+fair','joint+social','joint+fair'}==set(g.policies)


def toy():
    return pd.DataFrame([dict(case=0,seed=s,baseline='social',new='fair',
            band=k,n=12 if k=='all' else 4,mean_base_us=100.,mean_new_us=90.,
            mean_slowdown_base=2.,mean_slowdown_new=2.2,p99_slowdown_base=5.,p99_slowdown_new=5.)
        for s in [171,172,173] for k in ['all','short','medium','long']])


def test_band_effects_distinguish_mean_and_relative_slowdown():
    from src.fair import summarize
    d=toy()
    a=summarize(d)
    assert len(a)==12 and {r['pairs'] for r in a}=={3}
    x={v['metric']:v for v in a if v['band']=='short'}
    assert x['mean_us']['gain_pct']==pytest.approx(10.)
    assert x['mean_slowdown']['gain_pct']==pytest.approx(-10.)
    assert x['p99_slowdown']['ties']==3
    with pytest.raises(ValueError):summarize(d.iloc[1:])
    with pytest.raises(ValueError):summarize(pd.concat([d,d.iloc[:1]]))
    d.loc[0,'n']+=1
    with pytest.raises(ValueError):summarize(d)
