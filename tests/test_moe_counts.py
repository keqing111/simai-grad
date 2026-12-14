from dataclasses import replace

import pytest

from src.moe_counts import SEEDS,plan,certify
from src.moe_counts_audit import verify


@pytest.mark.parametrize('method,width,cross_rows,qps',[
    ('direct',256,120,16256),('direct8',128,120,16256),('doubling',256,15,896)])
def test_collective(method,width,cross_rows,qps):
    flows = plan(method,SEEDS[0])
    info = certify(flows,width)
    assert info['payload']==128*127*width
    assert info['cross']==128*cross_rows*width
    assert info['qps']==qps


def test_detect_invalid_exchange():
    flows = plan('doubling',SEEDS[0])
    for f in [replace(flows[0],path=(flows[0].path+1)%4),
              replace(flows[0],size=128),replace(flows[0],step=1)]:
        with pytest.raises(ValueError):
            certify([f,*flows[1:]])
    with pytest.raises(ValueError):
        certify(flows[:-1])
    with pytest.raises(ValueError):
        verify([],False)


def test_byte_only_ablation():
    flows = plan('direct',SEEDS[-1])
    reduced = plan('direct8',SEEDS[-1])
    assert all(replace(f,size=128)==g for f,g in zip(flows,reduced,strict=True))
