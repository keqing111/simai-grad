import csv
import json
from pathlib import Path
import importlib.util
import numpy as np
import pytest


def test_paper_load_and_seed_pairing():
    assert importlib.util.find_spec('src.study'), 'missing reproducible workload generator'
    from src.study import ark_traffic
    f = ark_traffic(7, 25, count=20000)
    assert all(0<=r.src<8 and 8<=r.dst<16 for r in f)
    tok = np.array([r.size/131072 for r in f])
    assert min(tok)>=1000 and max(tok)<=52428
    assert 12800<tok.mean()<13750
    assert 38e6<np.diff([r.start_ns for r in f]).mean()<42e6
    a=ark_traffic(7,25)
    b=ark_traffic(7,5)
    assert len(a)==1000
    assert all((r.src,r.dst,r.size)==(s.src,s.dst,s.size) and abs(r.start_ns*5-s.start_ns)<=3
               for r,s in zip(a,b))


def test_replay_metrics_recompute_and_refuse_stale_cache(tmp_path):
    assert importlib.util.find_spec('src.study'), 'missing auditable result collection'
    from src.study import execute, ark_traffic
    from src.lab import Fabric
    flows=ark_traffic(34,25,count=11,scale=512)
    a=execute(tmp_path/'A',Fabric(),flows,'ark',34)
    b=execute(tmp_path/'A',Fabric(),flows,'ark',34)
    assert a==b and a['n']==11 and a['bytes']==sum(f.size for f in flows)
    assert 0 < a['mean_us'] < a['p95_us'] <= a['max_us']
    with pytest.raises(ValueError):
        execute(tmp_path/'A',Fabric(),flows,'ecmp',34)
    with pytest.raises(ValueError):
        execute(tmp_path/'A',Fabric(),flows[:-1],'ark',34)
    with (tmp_path/'A/flows.csv').open('a') as fp:
        fp.write('invalid')
    with pytest.raises(ValueError):
        execute(tmp_path/'A',Fabric(),flows,'ark',34)
