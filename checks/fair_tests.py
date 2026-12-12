"""Optional slowdown-cost controller, compiled separately."""
import pytest
from src.lab import ROOT,Flow,Offer,Fabric,simulate
from src.fabric import Spec,demands
from src.diagnostics import replay

binary=ROOT/'bin/SimAIFair'


@pytest.mark.parametrize('mode',['count','rescap','social','joint+social','rack+social'])
def test_identical_control_scenes(mode,tmp_path):
    s=Spec(choices=4,scale=512,n=72,shape='burst',burst=4)
    f=demands(s,7)
    a=simulate(tmp_path/'a',s.fabric(),f,mode,seed=7,audit=True)
    b=simulate(tmp_path/'b',s.fabric(),f,mode,seed=7,audit=True,binary=binary)
    assert a==b
    for k in ('flows.csv','fct.txt','pfc.txt'):
        assert (tmp_path/'a'/k).read_bytes()==(tmp_path/'b'/k).read_bytes()


def test_relative_cost_uses_original_size_and_counts_a_flow_once(tmp_path):
    # Original 1.25 MB, still 750 kB estimated outstanding at t=40 us.
    # For the 125 kB arrival, the old flow's 10 us injury is weighted by 0.1.
    s=Fabric(2,4,1)
    f=[Flow(0,0,4,1250000),Flow(40000,0,4,125000)]
    a=simulate(tmp_path,s,f,'fair',audit=True,binary=binary)
    assert a[1]['estimate_ns']==20000 and a[1]['external_ns']==1000
    assert replay(tmp_path,a,s,'fair')['checked']==2


@pytest.mark.parametrize('p',['fair','joint+fair'])
def test_fairness_uses_only_scheduled_sizes_and_replays(tmp_path,p):
    s=Spec(choices=4,scale=512,n=110,shape='burst',burst=8)
    f=demands(s,17)
    small=simulate(tmp_path/'a',s.fabric(),f[:60],p,seed=7,audit=True,binary=binary)
    full=simulate(tmp_path/'b',s.fabric(),f,p,seed=7,audit=True,binary=binary)
    for a,b in zip(small,full):
        assert all(a[k]==b[k] for k in ('path','dst','port','estimate_ns','external_ns'))
    assert replay(tmp_path/'b',full,s.fabric(),p)['checked']==len(full)


def test_unequal_candidate_sizes_disallowed(tmp_path):
    a=Flow(0,0,8,100000,offers=(Offer(8,100000),Offer(9,50000)))
    with pytest.raises(RuntimeError,match='equal payload'):
        simulate(tmp_path,Fabric(4,4,1),[a],'joint+fair',binary=binary)
