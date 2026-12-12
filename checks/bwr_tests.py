"""Optional paper comparison. Never overwrite the primary scheduling binary."""

import csv
import pytest
from src.lab import ROOT, Fabric, Flow, Offer, simulate
from src.fabric import Spec, demands

binary=ROOT/'bin/SimAIComparison'


@pytest.mark.parametrize('name',['rescap','joint+social','ecmp','ark_rand'])
def test_comparison_build_keeps_base_decisions(tmp_path,name):
    s=Spec(n=64,scale=512,choices=4,shape='burst',burst=4)
    inputs=demands(s,44)
    a=simulate(tmp_path/'a',s.fabric(),inputs,name,seed=44,audit=True)
    b=simulate(tmp_path/'b',s.fabric(),inputs,name,seed=44,audit=True,binary=binary)
    assert a==b
    for f in ('fct.txt','pfc.txt','flows.csv'):
        assert (tmp_path/'a'/f).read_bytes()==(tmp_path/'b'/f).read_bytes()


def test_uncapped_bwr_weights_and_flow_deduplication(tmp_path):
    fab=Fabric(2,4,1)
    flows=[Flow(0,0,4,1250000),Flow(40000,0,4,125000)]
    # At 100 Gbit/s the remaining incumbent is 750000 B and new size 125000.
    # Four equal shared links yield either 1 or 4 times the uncapped cost.
    for p,factor in [('bwrh',1),('bwrhf',4)]:
        rows=simulate(tmp_path/p,fab,flows,p,audit=True,binary=binary)
        assert [r['estimate_ns'] for r in rows]==[100000*factor,70000*factor]
        assert rows[1]['external_ns']==0


def test_independent_paper_example_and_nonuniform_recheck():
    from src.neighbors import weight
    # BWR §VI Fig 1. Convert 1,2,0.5 GB/s to 8,16,4 Gbit/s.
    r=weight(8*10**9,[(8,{0:10**10}),(16,{0:10**10,1:5*10**9}),(4,{1:5*10**9})])
    assert r['bwrh']==36e9
    assert r['bwrhf']==55.5e9
    with pytest.raises(ValueError):weight(100,[(100,{0:80}),(100,{0:79})])


@pytest.mark.parametrize('name',['bwrh','bwrhf','bwrh_ack','bwrhf_ack','social_ack'])
def test_receiver_alternatives_and_no_feedback_from_future(tmp_path,name):
    a=Flow(0,0,8,1250000)
    b=Flow(40000,4,8,90000,offers=(Offer(8,90000),Offer(12,90000)))
    c=Flow(40001,5,12,100)
    results=[simulate(tmp_path/f'{name}{k}',Fabric(4,4,1),f,'joint+'+name,audit=True,binary=binary)
             for k,f in enumerate([[a,b],[a,b,c]])]
    assert results[0][1]['dst']==results[1][1]['dst']==12
    keys=('path','port','estimate_ns','external_ns')
    assert all(results[0][1][key]==results[1][1][key] for key in keys)


def test_privileged_ack_bwr_matches_passive_probe(tmp_path):
    fab=Fabric(2,4,1)
    flows=[Flow(0,0,4,1250000),Flow(40000,0,4,125000)]
    simulate(tmp_path/'obs',fab,flows,'rescap',audit=True,binary=ROOT/'bin/SimAIObserver')
    with open(tmp_path/'obs/samples.csv') as t:r,=list(csv.DictReader(t))
    assert 0<int(r['ack'])<500000
    a=simulate(tmp_path/'b',fab,flows,'bwrh_ack',audit=True,binary=binary)
    assert a[1]['estimate_ns']==pytest.approx(8*(1375000-int(r['ack']))/100,abs=.5)
    assert a[1]['estimate_ns']>70000
    with pytest.raises(RuntimeError):
        simulate(tmp_path/'c',fab,flows,'rescap_ack',audit=True,binary=binary,extra=[1,0,0])


@pytest.mark.parametrize('name',['bwrh','bwrhf'])
def test_physical_mixed_rates_against_reference(tmp_path,name):
    from src.neighbors import weight
    # Old 0 shares only TX, old 1 only RX, both contend on the two trunks.
    fab=Fabric(2,4,1,slow_links=((1,0),),slow_hosts=(0,))
    flows=[Flow(0,0,5,500000),Flow(0,1,4,250000),Flow(0,0,4,200000)]
    data=simulate(tmp_path,fab,flows,name,audit=True,binary=binary)
    cost=weight(200000,[(50,{0:500000}),(100,{0:500000,1:250000}),
                        (50,{0:500000,1:250000}),(100,{1:250000})])
    assert data[-1]['estimate_ns']==cost[name]
