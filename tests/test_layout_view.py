"""Read-only checks for the stand-alone AllReduce browser. No simulator required."""
import pandas as pd
import pytest

from src import layout_view as view
from src.layout_audit import keys
from src.portfolios import cases, topology, schedule


def test_preview_accepts_only_whole_paired_seeds():
    tasks = cases('confirm')
    first = pd.DataFrame(tasks[:53], columns=keys)
    subset = view.complete(first, preview=True)
    assert len(subset) == 52 and set(subset.seed) == {8301}
    with pytest.raises(ValueError):view.complete(first.iloc[:51], preview=True)
    with pytest.raises(ValueError):view.complete(first, preview=False)
    with pytest.raises(ValueError):view.complete(pd.concat([first, first.iloc[:1]]), preview=True)
    with pytest.raises(ValueError):view.complete(first.assign(rate=100), preview=True)
    assert len(view.complete(pd.DataFrame(tasks, columns=keys), preview=False)) == 624


def timeline(mapping):
    fab = topology(128,32,25,8302)
    flows,meta = schedule(fab,4194304,mapping,'fast_dense',{},seed=8302)
    rows = []
    for i,f in enumerate(flows):
        k = -1 if f.src//4==f.dst//4 else f.path
        rows.append(dict(id=i, src=f.src, dst=f.dst, job=f.job, step=f.step, bytes=f.size,
                         path=k, observed=k, packets=(f.size+8999)//9000,
                         ready_ns=f.step*1000000, launch_ns=f.step*1000000,
                         finish_ns=(f.step+1)*1000000-(f.src%2)))
    return fab,flows,rows,meta


def test_lane_matrix_counts_distinct_logical_senders_and_mirrors():
    for mapping,maximum in [('best',4),('auto',1)]:
        fab,flows,rows,meta=timeline(mapping)
        d=view.measure(fab,flows,rows,meta)
        assert d['t']==[1000000]*14 and sum(d['q'])==len(rows)
        assert all(x==2**32-1 for x in d['last'])
        assert len(d['p'])==5 and all(len(x)==128 for x in d['p'])
        assert max(view.mixed(fab,d['p'][0]))==maximum
        for edge in d['p']:
            for u,p in enumerate(edge):
                dest=view.RACKS.index(p)*4+u%4
                assert edge[dest]==view.RACKS[u//4]
        with pytest.raises(ValueError):view.measure(fab,flows,rows,{**meta,'conflicts':-1})
        rows[32]['finish_ns']+=1_000_000
        with pytest.raises(ValueError):view.measure(fab,flows,rows,meta)


def test_label_ties_and_per_seed_ratios():
    rows=[]
    for m,series in [('best',[10,20,40]),('auto',[10,24,20])]:
        for i,us in enumerate(series):
            rows.append(dict(mapping=m,rule='fast_dense',seed=i,span_us=us,
                             input_sha=str(us),topology_sha=str(i),bytes=32768,qps=100,bound_us=5))
    stats=view.comparison(pd.DataFrame(rows),'best','auto')
    assert stats['gain']==pytest.approx(10) and stats['wins']==stats['losses']==stats['ties']==1
    assert stats['changed']==2 and stats['n']==3


def test_template_escapes_embedded_text():
    html=view.document({'preview':True,'test':'</script><img src=x>'})
    assert '__LAYOUT_DATA__' not in html and '<img src=x>' not in html
    assert 'src="http' not in html
