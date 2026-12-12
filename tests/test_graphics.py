import pytest
from xml.etree import ElementTree


def parse(svg):
    root=ElementTree.fromstring(svg)
    assert root.tag.endswith('svg') and root.get('viewBox').startswith('0 0 ')
    assert 'nan' not in svg.lower() and 'inf%' not in svg
    return ''.join(root.itertext())


def test_two_leg_example_and_axis_labels():
    from src.graphics import network,curves
    s=parse(network())
    assert '复用' in s and '上联' in s
    s=parse(curves([1,5,10],[('甲 & 乙',[1,2,3]),('丙',[3,1,0])],
                   '负载','平均 FCT（ms）'))
    assert '甲 & 乙' in s and '丙' in s and '负载' in s and '平均 FCT' in s
    with pytest.raises(ValueError):curves([1,5],[('bad',[1,2,3])],'a','b')


def test_interval_chart_includes_negative_and_zero():
    from src.graphics import intervals
    chart=parse(intervals([('改善',4.,-1.,7.),('回退',-1.,-5.,.5)]))
    assert '改善' in chart and '回退' in chart
    assert '4.0%' in chart and '1.0%' in chart and '0%' in chart
    with pytest.raises(ValueError):intervals([('x',1.,4.,-2.)])
