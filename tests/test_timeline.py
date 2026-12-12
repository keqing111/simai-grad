import numpy as np
import pytest


def flow(t,d,spine):
    return dict(ready_ns=t,finish_ns=t+d,path=spine)


def test_occupancy_time_weighted_markers_share_bounds():
    from src.timeline import bins
    intervals=[flow(20,50,0),flow(55,45,0),flow(50,40,1)]
    a=bins(intervals,20,120,buckets=2,spines=2)
    assert a.shape==(2,2)
    np.testing.assert_allclose(a,[[1.3,.6],[.4,.4]])
    assert a.sum()*50==pytest.approx(135)
    b=bins(intervals,20,120,buckets=11,spines=2)
    np.testing.assert_allclose(b.sum(axis=1)*100/11,[95,40])
    for args in [(intervals,30,120),(intervals,20,99),([flow(0,50,4)],0,100)]:
        with pytest.raises(ValueError):bins(*args)


def test_paired_timelines_prevent_mixing_windows_and_seeds():
    from src.timeline import aligned
    a=[dict(**flow(10,20,3),id=1),dict(**flow(30,100,3),id=0)]
    b=[dict(**flow(30,30,1),id=0),dict(**flow(10,10,2),id=1)]
    x=aligned({'ecmp':a,'ark':b},count=6)
    assert len(x)==48
    assert set(r['duration_ns'] for r in x)=={120}
    assert set(r['origin_ns'] for r in x)=={10}
    assert sum(y['avg_active'] for y in x if y['policy']=='ecmp')==pytest.approx(6)
    b[1]['ready_ns']=13
    with pytest.raises(ValueError,match='unpaired'):aligned({'ecmp':a,'ark':b},count=6)


def test_heatmap_same_color_scale_and_labels():
    import xml.etree.ElementTree as et
    from src.graphics import heatmap
    left=np.array([[0.,.1,8.],[1.,1.,3.],[7.,2.,1.],[3.,1.,0.]])
    svg=et.fromstring(heatmap(left,left/2,10.0))
    labels=' '.join(svg.itertext())
    assert 'ECMP' in labels and 'ARK' in labels and '脊' in labels
    with pytest.raises(ValueError):heatmap(left[:3],left,1.)
    with pytest.raises(ValueError):heatmap(left,-left,1.)
