import json
import pandas as pd
import pytest


def paper_rows():
    return pd.DataFrame([dict(seed=seed,qps=q,policy=p,n=1000,bytes=10**12,scale=1,
                              mean_us=1234.,p95_us=4233.,p99_us=6234.,input_sha=str(seed)+str(q))
                         for q in (1,25) for seed in (71,72) for p in ['ecmp','ark']])


def test_equal_workloads_and_ordered_seeds():
    from src.explorer import panels
    x=paper_rows()
    a=panels('paper',x.sample(frac=1,random_state=33))
    b=panels('paper',x)
    assert a==b and len(a)==2
    assert a[0]['seeds']==[71,72]
    assert a[0]['data']['ecmp'][0][:3]==[1234.,4233.,6234.]
    assert '25' in b[1]['name']
    for bad in (x.iloc[:-1],pd.concat([x,x.iloc[-2:]])):
        with pytest.raises(ValueError):panels('paper',bad)
    x.loc[1,'input_sha']='unexpected'
    with pytest.raises(ValueError):panels('paper',x)


def test_static_report_remains_self_contained(tmp_path):
    from src.explorer import render,panels
    a=panels('paper',paper_rows())
    a[0]['name']='x</script>y'
    path=tmp_path/'view.html'
    render(a,path)
    t=path.read_text()
    assert 'x</script>y' not in t
    assert 'src="http' not in t and 'href="http' not in t
    assert 'NaN' not in t
    assert t.count('<script')==2 and t.count('</script>')==2
    obj=json.loads(t.split('type="application/json">')[1].split('</script>')[0])
    assert obj==a
