"""Separate SimAI variant with uncontrollable training QPs on the same fabric."""
from src.lab import ROOT,Flow,Fabric,simulate
from src.pilots import allreduce
import pytest

BIN=ROOT/'bin/SimAIMixed'


def test_visible_traffic_avoids_interference_without_reassigning_training(tmp_path):
    assert BIN.exists()
    # Only one QP is controlled. The two hosts in each pair are disjoint.
    t=Fabric(2,4,2)
    f=[Flow(0,0,4,1250000,job=0),Flow(10,1,5,1250000)]
    for seed in range(12):
        hidden=simulate(tmp_path/'b',t,f,'blind-rescap',seed=seed,binary=BIN,audit=True)
        visible=simulate(tmp_path/'v',t,f,'known-rescap',seed=seed,binary=BIN,audit=True)
        assert hidden[0]['port']==visible[0]['port']
        assert visible[0]['path']!=visible[1]['path']
        if hidden[0]['path']==hidden[1]['path']:
            assert visible[1]['finish_ns']<hidden[1]['finish_ns']
            break
    else:raise AssertionError('expected at least one uncontrolled collision')


def test_ecmp_is_identical_when_visibility_changes(tmp_path):
    assert BIN.exists()
    t=Fabric(2,4,2)
    f=[Flow(0,0,4,1048576),Flow(1000,1,5,980000)]+allreduce([2,3,6,7],2**18,'rab',iters=2,compute=10000)
    for name in ['blind-ecmp','known-ecmp']:
        simulate(tmp_path/name,t,f,name,binary=BIN,audit=True)
    simulate(tmp_path/'simple',t,f,'ecmp',audit=True)
    for name in ('blind-ecmp','known-ecmp'):
        assert (tmp_path/name/'fct.txt').read_bytes()==(tmp_path/'simple/fct.txt').read_bytes()


def test_training_and_kv_are_disjoint_endpoints_and_identical_kv_source(tmp_path):
    from src.mixed import shared_inputs,Mix,run_cell
    from dataclasses import replace
    s=Mix(n=64,scale=512,iters=2,train_bytes=65536,jobs=2)
    f=shared_inputs(s,22)
    g=shared_inputs(replace(s,jobs=0),22)
    assert f[:64]==g
    train={x.src for x in f[64:]}
    kv={x.src for x in g}|{o.dst for x in g for o in x.offers}
    assert len(train)==16 and not kv.intersection(train)
    assert all(x.job>=0 for x in f[64:])
    v=run_cell(tmp_path/'a',s,22,'known','joint+social')
    h=run_cell(tmp_path/'b',s,22,'blind','rack+social')
    assert v['n']==64 and v['training_flows']==192
    assert v['training_bytes']==2*2*8*65536*7//4
    assert 0<v['train_jct_us']<=v['train_max_us']
    assert v['training_ports']==h['training_ports'] and v['input_sha']==h['input_sha']


def test_partial_mixed_study_validates_unchanged_training_paths(tmp_path):
    from src.mixed import Mix,run_cell
    from src.extras import verify_mixed
    import pandas as pd
    offers=[Mix(n=25,scale=512,iters=2,train_bytes=65536,jobs=1)]
    rows=[]
    for i,mode in enumerate(['blind','known']):
        for k in ['ecmp','joint+social']:
            work=tmp_path/f'v{i}-s25-{k}'
            rows.append(dict(case=i,**run_cell(work,offers[0],25,mode,k)))
    m=pd.DataFrame(rows)
    assert verify_mixed(m,tmp_path,require_all=False)['trials']==4
    m.loc[2,'training_ports']='changed'
    with pytest.raises(ValueError):verify_mixed(m,tmp_path,require_all=False)
