"""The same flight history, two alternative readings of the ARK release event."""
import pytest
from src.lab import ROOT,Flow,Fabric,simulate
from src.fabric import Spec,demands
binary=ROOT/'bin/SimAIRelease'


@pytest.mark.parametrize('k',['ecmp','ark'])
def test_repeat_original_controller(tmp_path,k):
    s=Spec(hosts=16,n=96,choices=4,scale=512,qps=25.0)
    x=demands(s,931)
    for name,opts in [('normal',{}),('release',dict(binary=binary))]:
        simulate(tmp_path/name,s.fabric(),x,k,seed=1,audit=True,**opts)
    for f in ('flows.csv','fct.txt','pfc.txt'):
        assert (tmp_path/'normal'/f).read_bytes()==(tmp_path/'release'/f).read_bytes()


@pytest.mark.parametrize('owner_long,expected',[(True,[1,0,1]),(False,[0,0,1])])
def test_release_semantics_before_last_completion(tmp_path,owner_long,expected):
    short,long=24000,2500000
    a,b=(long,short) if owner_long else (short,long)
    x=[Flow(0,0,2,a),Flow(1000,1,3,b),Flow(60000,0,3,18000)]
    for mode,value in zip(('ark','ark_literal','ark_live'),expected):
        r=simulate(tmp_path/mode,Fabric(2,2,1),x,mode,audit=True,binary=binary)
        assert r[0 if owner_long else 1]['finish_ns']>60000
        assert r[1 if owner_long else 0]['finish_ns']<60000
        assert [f['fallback'] for f in r]==[0,1,value]


def test_guard_two_leaf_assumption(tmp_path):
    with pytest.raises(RuntimeError,match='two leaves'):
        simulate(tmp_path,Fabric(4,2,2),[Flow(0,0,4,128)],'ark_live',binary=binary)
