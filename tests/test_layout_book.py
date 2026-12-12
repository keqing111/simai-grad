import pytest
from src.document import Book


def test_cover_titles_are_used(tmp_path):
    b=Book(tmp_path)
    b.page('AllReduce','降速上联与分片','实际测量','cover')
    md,page=b.compose()
    assert '降速上联与分片' in md and '<title>降速上联与分片</title>' in page


def test_story_graph_source():
    from src.layout_book import parity_diagram,rounds
    from xml.etree.ElementTree import fromstring
    assert fromstring(parity_diagram()).tag.endswith('svg')
    assert rounds(32)[0]==(0,1,2,4,8,16)
    with pytest.raises(ValueError):rounds(24)


def test_round_export_portable_and_rechecks_missing_records(tmp_path,monkeypatch):
    import pandas as pd
    import src.layout_book as pub
    t=pd.read_csv(pub.OUT/'portfolio_confirm.csv')
    monkeypatch.setattr(pub,'OUT',tmp_path)
    monkeypatch.setattr(pub,'BASE',tmp_path/'simulation-copy')
    with pytest.raises(FileNotFoundError):
        pub.checked_examples(t,False)
    data=[]
    for n in [24,32]:
        for m in ['best','auto']:
            info=t[(t['count']==n)&(t.seed==8302)&(t.mapping==m)&(t.rule==pub.FAST)].iloc[0]
            for i in range(14):
                data.append(dict(count=n,mapping=m,step=i,span_ns=1 if i else round(info.span_us*1000)-13,
                                 peak_mixed=0,qps=1 if i else info.qps-13,total=2**(21-min(i,13-i))*128))
    f=tmp_path/'portfolio_examples.csv'
    pd.DataFrame(data).to_csv(f,index=False)
    assert len(pub.checked_examples(t,True))==56
    for key in ('span_ns','step','qps','total','peak_mixed'):
        bad=pd.DataFrame(data)
        bad.loc[0,key]+=5
        bad.to_csv(f,index=False)
        with pytest.raises(ValueError):
            pub.checked_examples(t,False)
