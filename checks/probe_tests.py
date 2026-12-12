"""Run after python3 tools/build_probe.py. The ordinary build cannot read ACK state."""
import csv
import pytest
from src.lab import ROOT,Fabric,Flow,simulate
from src.fabric import demands,Spec


@pytest.mark.parametrize('policy',['rescap','joint+social','ecmp'])
def test_observer_never_changes_forwarding_or_completions(tmp_path,policy):
    obs=ROOT/'bin/SimAIObserver'
    assert obs.is_file()
    spec=Spec(load=.68,n=52,choices=4,scale=512,shape='burst',burst=8)
    flows=demands(spec,51)
    a=simulate(tmp_path/'a',spec.fabric(),flows,policy,audit=True,seed=51)
    b=simulate(tmp_path/'b',spec.fabric(),flows,policy,audit=True,seed=51,binary=obs)
    assert a==b
    for f in ('flows.csv','fct.txt','pfc.txt'):
        assert (tmp_path/'a'/f).read_bytes()==(tmp_path/'b'/f).read_bytes()
    assert not (tmp_path/'a/samples.csv').exists()
    with (tmp_path/'b/samples.csv').open() as f:rows=list(csv.DictReader(f))
    assert rows
    assert all(0<=int(r['ack'])<=int(r['sent'])<=int(r['bytes']) for r in rows)
    assert all(int(r['observer'])!=int(r['old']) for r in rows)
    assert any(int(r['ack'])>0 for r in rows)
    assert any(int(r['ack'])==0 for r in rows)


def test_observer_checks_estimated_progress_independently(tmp_path):
    obs=ROOT/'bin/SimAIObserver'
    assert obs.is_file()
    f=[Flow(0,0,4,1250000),Flow(40000,0,4,1250000)]
    simulate(tmp_path,Fabric(2,4,1),f,'social',audit=True,binary=obs)
    with (tmp_path/'samples.csv').open() as f:r,=list(csv.DictReader(f))
    assert float(r['left_estimate'])==pytest.approx(750000)
    assert r['sharing']=='15' and 300000<int(r['ack'])<500000
    from src.probe import summary
    m=summary(tmp_path)
    assert m['observations']==m['shared']==1
    assert 0<m['err_frac']<m['static_err_frac']
