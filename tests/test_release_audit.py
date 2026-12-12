"""Check both release experiments without requiring a simulator or private run tree."""
from types import SimpleNamespace

import pandas as pd
import pytest

from src import release


@pytest.fixture
def audit(monkeypatch):
    # Seed 2 sends the fallback onto spine 0. Both owners complete before
    # request 3, leaving a busy unreserved spine 0 and an idle spine 1.
    controls=['ecmp','ark']
    flows={}
    rows=[]
    decisions=[]
    for policy in [*controls,'ark_literal','ark_live']:
        live=policy=='ark_live'
        busy=1 if live else 2
        fallback=int(policy!='ecmp')
        flows[policy]=[dict(id=i,ready_ns=t,finish_ns=u,path=k,fallback=int(i==2)*fallback)
                       for i,(t,u,k) in enumerate([(0,4,0),(1,4,1),(2,10,0),(5,8,int(live))])]
        key=dict(case=0,seed=2,policy=policy,n=4)
        rows.append(dict(**key,hosts=4,scale=1,spines=2,qps=25,input_sha='a',bytes=1024,
                         mean_us=2.,p95_us=3.,collision=busy/4,fallback_count=fallback))
        decisions.append(dict(**key,busy=busy,all_busy=1,avoidable=busy-1,fallback=fallback,
                              assigned_busy=int(policy in ('ark','ark_literal')),unowned_release=0))
    frame=pd.DataFrame(rows)
    d=pd.DataFrame(decisions)
    diagnostics=d.iloc[:2][['seed','policy','n','busy','all_busy','avoidable']].rename(columns={
        'busy':'busy_chosen','all_busy':'unavoidable_fixed','avoidable':'avoidable_fixed'})
    groups={'release16':frame,'match16':frame.iloc[:2],'unscaled16':frame.iloc[:2],
            'releasefull':frame.iloc[2:]}
    tables={'release16':d,'releasefull':d.iloc[2:].copy(),'unscaled16':diagnostics}
    monkeypatch.setattr(release,'load',groups.__getitem__)
    monkeypatch.setattr(release.pd,'read_csv',lambda path:tables[path.stem].copy())
    monkeypatch.setattr(release,'releases',{'release16':SimpleNamespace(seeds=(2,))})
    monkeypatch.setattr(release,'sha',lambda path:'same')
    visited=[]
    def read(path):
        visited.append((path.parent.name,path.name))
        return flows[path.name.split('-')[-1]]
    monkeypatch.setattr(release,'read',read)
    return tables,visited


def test_release_audit_separates_reused_controls_from_new_simulations(audit):
    tables,visited=audit
    release.verify()
    assert not visited
    release.verify(raw=True)
    assert len(visited)==8
    assert ('unscaled16','v0-s2-ark') in visited
    assert ('releasefull','v0-s2-ark_literal') in visited
    tables['unscaled16'].loc[1,'busy_chosen']=3
    with pytest.raises(ValueError,match='incorrect assignment totals'):
        release.verify()


@pytest.mark.parametrize('tag',['release16','releasefull'])
def test_release_raw_recomputes_non_owner_releases(audit,tag):
    tables,_=audit
    t=tables[tag]
    # This is a valid count in isolation. Only the event log can disprove it.
    t.loc[t.policy=='ark_literal','unowned_release']=1
    release.verify()
    with pytest.raises(ValueError,match='release timeline mismatch'):
        release.verify(raw=True)


def test_release_page_takes_owner_counts_from_original_diagnostics(audit,monkeypatch):
    from src import findings
    from src.addenda import release_page
    from src.document import Book
    f=release.load('release16').copy()
    f['bytes']//=128
    f['scale']=128
    f.loc[f.policy=='ark_literal','mean_us']=2.5
    monkeypatch.setattr(findings,'study',lambda tag:pd.concat([f,f.assign(seed=3)]))
    book=Book()
    release_page(book)
    assert '有 1 次获得预留时路径仍有传输，其中 1 次有其他空闲脊可选' in book.pages[0][2]
    assert '缩放后为 **−25.00%**' in book.pages[0][2]
