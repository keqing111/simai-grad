"""Numerical reporting must use paired effects and keep both comparisons distinct."""
import pytest
import pandas as pd


def tiny():
    return pd.DataFrame([dict(case=0,seed=i,input_sha=str(i),n=3,bytes=1200,
               policy=k,mean_us=v,p95_us=1.5*v,p99_us=1.8*v)
             for i,(a,b) in enumerate([(300,270),(100,110),(200,130)])
             for k,v in [('ark_rand',a),('rescap',b),('rack+social',a),('joint+social',b),
                         ('count',b*.95),('joint+count',a*.8)]])


def test_primary_figure_and_uncertainty_keep_disadvantage(tmp_path):
    from src.document import Book
    from src.findings import main_effects
    b=Book(tmp_path)
    main_effects(b,tiny())
    text=b.compose()[0]
    assert '15.0%' in text and '2/3' in text and '97.5%' in text
    assert '−' in (tmp_path/'figures/main-ci.svg').read_text()
    with pytest.raises(ValueError):main_effects(Book(tmp_path),tiny().iloc[1:])


def test_ablations_compare_same_target_with_positive_as_improvement():
    from src.findings import frame_table
    table=frame_table(tiny(),['ark_rand','count','rescap'],'rescap',unit=1)
    assert '15.0%' in table and '−5.3%' in table and '170.0' in table and '200.0' in table


def test_band_summary_reports_losses_using_flow_counts():
    from src.findings import by_size
    d=pd.DataFrame([dict(seed=s,baseline='count',new='rescap',band=k,n=n,faster=f,hurt10=h,
                   mean_base_us=100,mean_new_us=120 if s==1 else 80,
                   p99_slowdown_new=3,p99_slowdown_base=4)
                     for k in ('short','medium','long','all') for s,n,f,h in [(1,10,5,1),(2,20,16,3)]])
    a=by_size(d,'count','rescap')
    assert len(a)==4
    q=a['short']
    assert q['faster']==pytest.approx(70.)
    assert q['hurt10']==pytest.approx(100*4/30)
    assert q['gain']==pytest.approx(0)
    assert q['slowdown']==pytest.approx(25.)


def test_scale_and_direction_written_in_words():
    from src.findings import change
    assert change(-2.07)=='延长 2.07%'
    assert change(4.112)=='缩短 4.11%'
    assert change(-.00001)=='变化不足 0.01%'
