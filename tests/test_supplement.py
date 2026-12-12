import pandas as pd
import pytest


def test_step_periods_are_not_random_seeds():
    from src.supplement import step_summary
    rows=[dict(seed=s,window=w,strict=1,own_saved_us=x,old_saved_us=y,
               total_saved_us=x+y,forecast_saved_us=3,receiver_changed=0,route_changed=1)
          for s,x,y in [(11,5,-2),(12,-4,3)] for w in range(4)]
    a=step_summary(pd.DataFrame(rows))
    assert a['pairs']==8 and a['seeds']==2 and a['seed_wins']==1
    assert a['own']==.5 and a['old']==.5 and a['overall']==1
    assert a['wins']==4
    with pytest.raises(ValueError):step_summary(pd.DataFrame(rows[:-1]))
    with pytest.raises(ValueError):step_summary(pd.DataFrame(rows+[rows[2]]))


def test_early_measures_are_explicitly_not_receiver_ground_truth(tmp_path):
    from src.supplement import probe_page
    from src.document import Book
    b=Book(tmp_path)
    df=pd.DataFrame([dict(case=i,policy=k,err_frac=.15,static_err_frac=.8,
                shared_capped_err_frac=.08,shared_no_progress_err_frac=.24,
                shared_count_err_frac=.5,bias=-.06,floor_hit=.02,below_sent_bound=.28,
                observations=10,shared=8,multiple=5)
                for i in range(8) for k in ('rescap','joint+social')])
    probe_page(b,df)
    text=b.compose()[0]
    assert '发送端' in text and '确认' in text and '8.0%' in text and '24.0%' in text
    assert '160' in text


def test_mixed_controls_compare_jct_and_not_compute(tmp_path):
    from src.supplement import mix_summary
    d=pd.DataFrame([dict(policy=k,case=1,seed=s,input_sha=str(s),n=1,bytes=420,
               train_jct_us=a,train_max_us=1.2*a,mean_us=t,p95_us=1.3*t)
             for s in [3,4] for k,t,a in [('rescap',100,1000),('joint+social',70,1050)]])
    r=mix_summary(d,('rescap','joint+social'))
    assert r['mean_us']==pytest.approx(30.)
    assert r['train_jct_us']==pytest.approx(-5.)
    assert r['train_max_us']==pytest.approx(-5.)
