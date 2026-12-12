import json
from pathlib import Path
import pytest


def fixture(path):
    from src.study import sha
    path.mkdir(parents=True)
    files=['traffic.txt','topo.txt','SimAI.conf','fct.txt','pfc.txt','flows.csv']
    for k in files:(path/k).write_text('fake '+k+'\n')
    obj=dict(hashes={f:sha(path/f) for f in files},summary=dict(n=3,bytes=17,elapsed_s=3.))
    (path/'manifest.json').write_text(json.dumps(obj))


def test_receipt_detects_network_and_input_changes_but_ignores_host_timing(tmp_path):
    from src.receipts import receipt,match
    from src.study import sha
    folder=tmp_path/'trial'
    fixture(folder)
    row=receipt(folder)
    assert row['qp_sha']==sha(folder/'fct.txt') and row['n']==3 and row['bytes']==17
    (folder/'schedule_ns.txt').write_text('123\n')
    match(row,receipt(folder))
    for k in ['traffic.txt','topo.txt','SimAI.conf','fct.txt','pfc.txt']:
        (folder/k).write_text('wrong')
        with pytest.raises(ValueError):receipt(folder)
        (folder/k).write_text('fake '+k+'\n')
    for key in ['qp_sha','input_sha','pfc_sha','bytes','n']:
        with pytest.raises(ValueError):match({**row,key:'x'},row)


def test_locations_only_follow_whitelisted_studies():
    from src.receipts import locations
    a=list(locations('primary'))
    assert len(a)==len(set(a))==336
    assert 'primary/v0-s3101-rescap' in a
    assert 'pilots/solo' in list(locations('solo'))
    assert 'paper/s20261212-r25-ark' in list(locations('paper'))
    assert 'step/v0-s3101-base-count' in list(locations('step'))
    assert len(list(locations('mixed')))==192
    with pytest.raises(ValueError):list(locations('../bad'))


def test_match_one_requires_same_name_and_counts():
    from src.receipts import select
    rows=[dict(trial='abc',n=25),dict(trial='xyz',n=3)]
    assert select(rows,'xyz')['n']==3
    with pytest.raises(ValueError):select(rows,'other')
    with pytest.raises(ValueError):select(rows*2,'xyz')
