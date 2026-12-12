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
    for k in ['traffic.txt','topo.txt','SimAI.conf','fct.txt','pfc.txt','flows.csv']:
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


@pytest.mark.parametrize('tag',['primary','pilot_collectives','pilot_stagger',
                                'pilot_topology','pilot_incast','pilot_ark','probe'])
@pytest.mark.parametrize('field',['n','bytes'])
def test_receipts_reject_shift_between_trials_at_fixed_total(tag,field):
    from src.receipts import read,checked
    rows=read(tag)[::-1]
    checked(tag,rows)
    rows[0][field]=str(int(rows[0][field])+1)
    rows[1][field]=str(int(rows[1][field])-1)
    with pytest.raises(ValueError,match=field):checked(tag,rows)


@pytest.mark.parametrize('tag',['primary','pilot_ark','probe'])
def test_paired_receipts_cannot_substitute_a_different_network_input(tag):
    from src.receipts import read,checked
    rows=read(tag)
    rows[-1]['input_sha']='f'*64
    with pytest.raises(ValueError,match='input_sha'):checked(tag,rows)


def test_paper_receipts_require_a_unique_table_row_for_each_rate_and_policy(tmp_path,monkeypatch):
    from src import receipts
    from src.study import write_csv
    from itertools import product
    monkeypatch.setattr(receipts,'ROOT',tmp_path)
    table=tmp_path/'results/paper.csv'
    data=[dict(seed=20261212,qps=q,policy=p,n=1000,bytes=5000)
          for q,p in product([1,5,10,15,20,25,30],['ecmp','ark'])]
    write_csv(table,data)
    write_csv(tmp_path/'results/audit/paper.csv',[dict(group='paper',requests=14000,network_bytes=70000)])
    rows=[dict(trial='paper/s20261212-r{qps}-{policy}'.format_map(r),n=1000,bytes=5000,
               input_sha='a'*64,qp_sha='b'*64,pfc_sha='c'*64) for r in data]
    receipts.checked('paper',rows)
    write_csv(table,data[:-1]+[data[0]])
    with pytest.raises(ValueError,match='paper'):receipts.checked('paper',rows)


def test_solo_receipt_uses_calibration_instead_of_shift_columns(tmp_path,monkeypatch):
    from src import receipts
    from src.study import write_csv
    monkeypatch.setattr(receipts,'ROOT',tmp_path)
    write_csv(tmp_path/'results/shift.csv',[dict(period_ns=341090,delay_ns=59691)])
    audit=tmp_path/'results/audit/pilots.csv'
    write_csv(audit,[dict(group='solo',requests=48,network_bytes=14680064)])
    row=dict(trial='pilots/solo',n=48,bytes=14680064,input_sha='a'*64,qp_sha='b'*64,pfc_sha='c'*64)
    receipts.checked('solo',[row])
    write_csv(audit,[dict(group='solo',requests=49,network_bytes=14680064)])
    with pytest.raises(ValueError,match='solo'):receipts.checked('solo',[dict(row,n=49)])


@pytest.mark.parametrize('field',['n','bytes','qp_sha'])
def test_mixed_receipts_include_training_flows_and_qp_log_per_run(tmp_path,monkeypatch,field):
    from src import receipts,mixed
    from src.study import write_csv
    monkeypatch.setattr(receipts,'ROOT',tmp_path)
    data=[]
    rows=[]
    for case,seed,policy in mixed.items():
        jobs=mixed.scenarios[case][0].jobs
        data.append(dict(case=case,seed=seed,policy=policy,n=2,bytes=32,qp_sha='b'*64,
                         training_flows=3*jobs,training_bytes=80*jobs))
        rows.append(dict(trial=f'mixed/v{case}-s{seed}-{policy}',n=2+3*jobs,bytes=32+80*jobs,
                         input_sha='a'*64,qp_sha='b'*64,pfc_sha='c'*64))
    write_csv(tmp_path/'results/mixed.csv',data[::-1])
    write_csv(tmp_path/'results/audit/mixed.csv',[dict(group='mixed',
              requests=sum(r['n'] for r in rows),network_bytes=sum(r['bytes'] for r in rows))])
    receipts.checked('mixed',rows)
    if field=='qp_sha':rows[-1][field]='d'*64
    else:rows[0][field],rows[-1][field]=rows[-1][field],rows[0][field]
    with pytest.raises(ValueError,match=field):receipts.checked('mixed',rows)
