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


def test_offline_intervals_recover_the_original_seed_draws(tmp_path):
    from src.explorer import render,panels,draws
    from src.evaluate import resampling
    import base64,numpy as np
    pack=draws([1,3,5,12,5])
    assert sorted(pack)==[3,5,12]
    for n,data in pack.items():
        raw=np.frombuffer(base64.b64decode(data),dtype=np.uint8)
        ids=np.stack((raw>>4,raw&15),axis=1).reshape(-1,n)
        np.testing.assert_array_equal(ids,resampling(n))
    with pytest.raises(ValueError):draws([18])
    render(panels('paper',paper_rows()),tmp_path/'view.html')
    page=(tmp_path/'view.html').read_text()
    assert 'id="interval"' in page and '__BOOTSTRAP__' not in page
    assert 'bwrhf:' in page and 'BWR' in page


def test_coexistence_only_offers_training_metrics_when_jobs_run():
    from src.explorer import panels
    rows=[]
    for j in (0,1):
        for s in (920,921):
            for name in ('count','rescap'):
                rows.append(dict(case=j,scale=128,jobs=j,visibility='blind',policy=name,seed=s,
                                input_sha=str(s),n=100,bytes=10240,mean_us=25,p95_us=40,p99_us=60,
                                train_jct_us=j*30,train_max_us=j*35))
    a,b=panels('mixed',pd.DataFrame(rows))
    assert len(a['data']['count'][0])==4
    assert b['data']['rescap'][0][4:]==[30,35]
    assert '训练' in b['note'] and '不可见' in b['name']


def test_equal_payload_explorer_compares_with_both_original_controls():
    from src.explorer import collect
    from src.cache_ties import FIRST,FREE,TIED
    views=collect(['cache_ties'])
    assert len(views)==4
    for view in views:
        data=view['data']
        assert set(data)=={FIRST,TIED,FREE}
        assert len(view['seeds'])==6 and '并列' in view['note']
        for a,b,c in zip(data[FIRST],data[TIED],data[FREE],strict=True):
            assert len(b)==4 and a[3]==b[3]<=c[3]


def test_interactive_ci_conforms_to_python_metric(tmp_path):
    import shutil,subprocess
    import numpy as np
    from src.explorer import render,panels
    from src.evaluate import contrast
    if not shutil.which('node'):pytest.skip('optional Node.js check')
    rows=paper_rows().query('qps==1').copy()
    rows['case']=0
    rows.loc[rows.policy=='ark','mean_us']=[1356.83,971.13]
    file=tmp_path/'display.html'
    render(panels('paper',rows),file)
    src=file.read_text()
    js=src[src.index('const packed='):src.index('const methods=')]
    args=[list(rows[rows.policy==name].sort_values('seed').mean_us) for name in ('ecmp','ark')]
    args=[list(map(float,v))for v in args]
    script=js+'\nconsole.log(JSON.stringify(interval(...'+json.dumps(args)+')))'
    got=json.loads(subprocess.check_output(['node','-'],input=script,text=True,timeout=20))
    ref=contrast(rows,'ecmp','ark')
    np.testing.assert_allclose(got,[ref['ci95_low'],ref['ci95_high']])
