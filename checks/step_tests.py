"""Run after building the optional one-decision experiment."""
import pytest
from src.lab import ROOT,Fabric,Flow,Offer,simulate

driver=ROOT/'bin/SimAIStep'


def test_only_last_route_can_change_under_same_state(tmp_path):
    # Both trunks have one incumbent. The small one has lower remaining demand.
    fab=Fabric(2,4,2)
    flows=[Flow(0,0,4,1250000),Flow(1000,1,5,250000),Flow(2000,2,6,900000)]
    ref=simulate(tmp_path/'ref',fab,flows,'count',seed=75,audit=True)
    ctl=simulate(tmp_path/'ctl',fab,flows,'base-count',seed=75,audit=True,binary=driver)
    alt=simulate(tmp_path/'alt',fab,flows,'step-count',seed=75,audit=True,binary=driver)
    assert ref==ctl
    assert alt[2]['path']==alt[1]['path']!=alt[0]['path']
    for x,y in zip(ctl[:-1],alt[:-1]):
        assert (x['src'],x['dst'],x['path'],x['port'])==(y['src'],y['dst'],y['path'],y['port'])
    assert alt[2]['estimate_ns']==91000  # 900 kB + 237.5 kB, both trunks shared
    assert alt[2]['external_ns']==0


def test_last_receiver_changes_with_link_pressure(tmp_path):
    # Both racks have one active ingress, but only the second has a short flow.
    t=Fabric(6,4,1)
    f=[Flow(0,0,12,1900000),Flow(1,4,16,150000),
       Flow(2,8,13,1250000,offers=(Offer(13,1250000),Offer(17,1250000)))]
    a=simulate(tmp_path/'regular',t,f,'rack+social',seed=79,audit=True)
    b=simulate(tmp_path/'base',t,f,'base-rack+social',seed=79,audit=True,binary=driver)
    c=simulate(tmp_path/'swap',t,f,'step-rack+social',seed=79,audit=True,binary=driver)
    assert a==b
    assert b[-1]['dst']==13 and c[-1]['dst']==17
    assert [(x['port'],x['dst']) for x in b[:2]]==[(x['port'],x['dst']) for x in c[:2]]
    # The last change can affect earlier flows' completions, never their assignments.
    assert c[-1]['estimate_ns']+c[-1]['external_ns']<=b[-1]['estimate_ns']+b[-1]['external_ns']


def test_one_decision_driver_refuses_other_histories(tmp_path):
    with pytest.raises(RuntimeError):
        simulate(tmp_path,Fabric(2,4,1),[Flow(0,0,4,2000)],'step-ecmp',binary=driver)


@pytest.mark.parametrize('history',['count','rack+social'])
def test_four_window_preselection_and_identical_history(tmp_path,history):
    from src.step import choose,compare,histories
    from src.fabric import Spec,demands
    s=Spec(n=80,scale=1024,hosts=16,per_leaf=4,spines=2,choices=4)
    requests=demands(s,896)
    fab=s.fabric()
    original=simulate(tmp_path/'reference',fab,requests,history,seed=896,audit=True)
    choices=choose(tmp_path/'reference',original,history,histories[history],fab)
    assert len(choices)==4
    for j,c in enumerate(choices):
        assert 20*j+10<=c['id']<20*j+20
        n=c['id']+1
        a=simulate(tmp_path/f'a{j}',fab,requests[:n],'base-'+history,seed=896,audit=True,binary=driver)
        b=simulate(tmp_path/f'b{j}',fab,requests[:n],'step-'+history,seed=896,audit=True,binary=driver)
        compare(original[:n],a)
        compare(a,b)
        assert abs(b[-1]['estimate_ns']+b[-1]['external_ns']-c['step_forecast'])<=1.001
        if c['strict']:
            assert (a[-1]['dst'],a[-1]['path'])!=(b[-1]['dst'],b[-1]['path'])
